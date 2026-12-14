"""Central configuration. Every threshold lives here so it can be justified and tuned on the dev split only."""
from __future__ import annotations

import os

from dotenv import load_dotenv
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
load_dotenv(ROOT / ".env")  # GOOGLE_API_KEY, LANGSMITH_* (never committed)


@dataclass(frozen=True)
class DetectionConfig:
    estimation_window: int = 120      # trading days used to estimate betas and volatility
    min_observations: int = 60        # below this the regression is not trusted
    z_raw_threshold: float = 3.0      # |raw return| / robust vol
    z_abnormal_threshold: float = 3.0 # |abnormal return| / robust residual vol
    min_abs_return: float = 0.02      # ignore moves under 2 % even if z is high (low-vol names)


@dataclass(frozen=True)
class QualityConfig:
    primary_source: str = "vendor_a"
    reference_source: str = "vendor_b"
    max_cross_source_gap: float = 0.01   # 1 % divergence between vendors = suspicious
    stale_days: int = 3                  # identical close + zero volume for >= 3 days
    decimal_tolerance: float = 0.03      # price ratio within 3 % of 10^k (k != 0)
    split_tolerance: float = 0.03        # return within 3 % of 1/ratio - 1


# USD per 1M tokens (input, output), paid tier, from ai.google.dev/gemini-api/docs/pricing (checked 2026-12-03).
# The free tier costs 0; we still report the equivalent paid cost to discuss scalability.
PRICING = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.5-flash": (1.50, 9.00),
}


@dataclass(frozen=True)
class LLMConfig:
    # live = call Gemini and record answers | replay = recorded answers only | off = no LLM (rule fallbacks)
    mode: str = field(default_factory=lambda: os.getenv("MMA_LLM_MODE", "live"))
    model: str = field(default_factory=lambda: os.getenv("MMA_MODEL", "gemini-3.1-flash-lite"))
    temperature: float = 0.0
    max_output_tokens: int = 2048
    timeout_s: float = 45.0
    max_retries: int = 2
    requests_per_second: float = float(os.getenv("MMA_RPS", "0.2"))  # free tier is rate limited
    cache_path: Path = field(default_factory=lambda: DATA_DIR / "replay" / "llm_cache.json")


@dataclass(frozen=True)
class Limits:
    max_tool_calls: int = 12          # per investigation
    max_llm_calls: int = 4            # per investigation
    max_synthesis_attempts: int = 2   # first draft + 1 correction after a failed grounding check
    recursion_limit: int = 30         # LangGraph super-steps
    max_anomalies_per_day: int = 12   # the largest |P&L impact| first; the rest is listed, not investigated
    issuer_route_z: float = 2.0       # below this |z_abnormal| the issuer agent is skipped (cost control)


@dataclass(frozen=True)
class Settings:
    db_path: Path = field(default_factory=lambda: Path(os.getenv("MMA_DB_PATH", DATA_DIR / "snapshot.db")))
    portfolio_id: str = "PF1"
    market_close_utc: str = "16:30:00"   # 17:30 Paris (CET); DST ignored on purpose (fictional market)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    limits: Limits = field(default_factory=Limits)
    output_dir: Path = field(default_factory=lambda: ROOT / "outputs")


SETTINGS = Settings()
