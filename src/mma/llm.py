"""LLM access layer: structured outputs, usage/cost accounting, record/replay cache, and safe failure.

Modes (MMA_LLM_MODE):
  live   -> calls Gemini, records every answer in data/replay/llm_cache.json
  replay -> answers only from the cache (offline demo, no key needed; a cache miss = LLM failure)
  off    -> never calls an LLM; skills fall back to their deterministic rules (= the baseline)
A failure never crashes an investigation: the caller receives `None` and uses its fallback.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel

from mma.config import PRICING, SETTINGS, LLMConfig


@dataclass
class LLMResult:
    parsed: BaseModel | None
    usage: dict = field(default_factory=dict)  # input_tokens, output_tokens, cost_usd, latency_ms, cached
    error: str | None = None


class LLMClient:
    def __init__(self, cfg: LLMConfig = SETTINGS.llm, fake: Callable[[type[BaseModel], list], dict] | None = None):
        self.cfg = cfg
        self.mode = "fake" if fake else cfg.mode
        self.fake = fake
        self._lock = threading.Lock()
        self._cache: dict[str, Any] = {}
        if cfg.cache_path.exists():
            self._cache = json.loads(cfg.cache_path.read_text(encoding="utf-8"))
        self._chat = None

    # ---------- helpers ----------
    def _key(self, schema: type[BaseModel], messages: list[tuple[str, str]]) -> str:
        blob = json.dumps({"model": self.cfg.model, "schema": schema.__name__, "messages": messages}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:24]

    def _cost(self, tin: int, tout: int) -> float:
        pin, pout = PRICING.get(self.cfg.model, (0.0, 0.0))
        return (tin * pin + tout * pout) / 1e6

    def _get_chat(self):
        if self._chat is None:
            if not os.getenv("GOOGLE_API_KEY"):
                raise RuntimeError("GOOGLE_API_KEY missing (put it in .env) or use MMA_LLM_MODE=replay/off")
            from langchain_core.rate_limiters import InMemoryRateLimiter
            from langchain_google_genai import ChatGoogleGenerativeAI
            self._chat = ChatGoogleGenerativeAI(
                model=self.cfg.model, temperature=self.cfg.temperature, max_output_tokens=self.cfg.max_output_tokens,
                timeout=self.cfg.timeout_s, max_retries=self.cfg.max_retries,
                rate_limiter=InMemoryRateLimiter(requests_per_second=self.cfg.requests_per_second,
                                                 max_bucket_size=1))
        return self._chat

    # ---------- main entry point ----------
    def structured(self, schema: type[BaseModel], messages: list[tuple[str, str]]) -> LLMResult:
        t0 = time.perf_counter()
        key = self._key(schema, messages)
        try:
            if self.mode == "off":
                return LLMResult(None, {"calls": 0}, "llm disabled (mode=off)")
            if self.mode == "fake":
                data = self.fake(schema, messages)
                return LLMResult(schema.model_validate(data), {"calls": 1, "input_tokens": 0, "output_tokens": 0,
                                                                "cost_usd": 0.0, "latency_ms": 0.0, "cached": False})
            if self.mode == "replay" or key in self._cache:
                if key not in self._cache:
                    return LLMResult(None, {"calls": 0}, "replay cache miss")
                hit = self._cache[key]
                return LLMResult(schema.model_validate(hit["parsed"]), {**hit["usage"], "calls": 1, "cached": True,
                                                                        "latency_ms": 0.0})
            out = self._get_chat().with_structured_output(schema, include_raw=True).invoke(messages)
            meta = getattr(out["raw"], "usage_metadata", None) or {}
            tin, tout = int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0))
            usage = {"calls": 1, "input_tokens": tin, "output_tokens": tout, "cost_usd": self._cost(tin, tout),
                     "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "cached": False}
            if out.get("parsing_error") or out.get("parsed") is None:
                return LLMResult(None, usage, f"invalid structured output: {out.get('parsing_error')}")
            parsed = out["parsed"] if isinstance(out["parsed"], schema) else schema.model_validate(out["parsed"])
            with self._lock:
                self._cache[key] = {"parsed": parsed.model_dump(), "usage": usage}
                self.cfg.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cfg.cache_path.write_text(json.dumps(self._cache, indent=1), encoding="utf-8")
            return LLMResult(parsed, usage)
        except Exception as exc:  # network, quota (429), timeout, validation... -> caller falls back
            return LLMResult(None, {"calls": 1, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)},
                             f"{type(exc).__name__}: {str(exc)[:300]}")
