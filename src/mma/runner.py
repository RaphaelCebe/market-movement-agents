"""Run investigations and the daily report; export traces as JSON (one file per investigation)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from langsmith import traceable

from mma.agents.graph import build_graph
from mma.config import SETTINGS
from mma.data import db
from mma.detection.anomaly import is_flagged, measure, scan_day
from mma.detection.market_data import MarketData
from mma.llm import LLMClient
from mma.tools.market_tools import build_tools


class Investigator:
    def __init__(self, settings=SETTINGS, llm: LLMClient | None = None, md: MarketData | None = None):
        self.settings = settings
        self.md = md or MarketData(db.connect(settings.db_path), settings)
        self.llm = llm or LLMClient(settings.llm)
        self.graph = build_graph(build_tools(self.md), self.llm, settings)

    @traceable(name="investigate", run_type="chain")
    def investigate(self, ticker: str, date: str) -> dict:
        t0 = time.perf_counter()
        anomaly = measure(self.md, ticker, date)
        flagged = is_flagged(self.md, anomaly)
        a = anomaly.model_dump(exclude={"quality"})
        state = self.graph.invoke({"date": date, "ticker": ticker, "anomaly": a},
                                  config={"recursion_limit": self.settings.limits.recursion_limit,
                                          "run_name": f"investigation {ticker} {date}",
                                          "tags": [ticker, date], "metadata": {"llm_mode": self.llm.mode}})
        draft = state.get("draft", {})
        usage = state.get("usage", {})
        degraded = sorted({e.tool for e in state.get("evidence", []) if e.kind == "error"})
        return {
            "date": date, "ticker": ticker, "name": a["name"], "sector": a["sector"], "flagged": flagged,
            "trigger": anomaly.trigger, "raw_return": a["raw_return"], "abnormal_return": a["abnormal_return"],
            "z_abnormal": a["z_abnormal"], "pnl_impact": a["pnl_impact"],
            "primary_cause": draft.get("primary_cause"), "secondary_cause": draft.get("secondary_cause"),
            "confidence": draft.get("confidence"), "summary": draft.get("summary"),
            "uncertainty": draft.get("uncertainty"), "cited_evidence": draft.get("cited_evidence", []),
            "decided_by": state.get("decided_by"), "grounding": state.get("grounding"),
            "degraded_sources": degraded, "needs_review": True, "review": {"status": "pending"},
            "evidence": [e.model_dump() for e in state.get("evidence", [])],
            "metrics": {"latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "tool_calls": state.get("tool_calls", 0), "llm_calls": usage.get("calls", 0),
                        "input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0),
                        "cost_usd": round(usage.get("cost_usd", 0.0), 6), "attempts": state.get("attempts", 0)},
            "errors": state.get("errors", []), "trace": state.get("trace", []),
        }

    def run_day(self, date: str, out_dir: Path | None = None) -> dict:
        anomalies = scan_day(self.md, date)
        cap = self.settings.limits.max_anomalies_per_day
        reports = [self.investigate(a.ticker, date) for a in anomalies[:cap]]
        day = {"date": date, "llm_mode": self.llm.mode, "model": self.settings.llm.model,
               "n_flagged": len(anomalies), "n_investigated": len(reports),
               "not_investigated": [a.ticker for a in anomalies[cap:]], "reports": reports,
               "totals": {k: sum(r["metrics"][k] for r in reports)
                          for k in ("latency_ms", "tool_calls", "llm_calls", "cost_usd")}}
        out = out_dir or self.settings.output_dir
        (out / "reports").mkdir(parents=True, exist_ok=True)
        (out / "traces" / date).mkdir(parents=True, exist_ok=True)
        for r in reports:
            (out / "traces" / date / f"{r['ticker']}.json").write_text(json.dumps(r, indent=1, default=str))
        (out / "reports" / f"{date}.json").write_text(json.dumps(day, indent=1, default=str))
        (out / "reports" / f"{date}.md").write_text(to_markdown(day), encoding="utf-8")
        return day


def to_markdown(day: dict) -> str:
    f = lambda x: "n/a" if x is None else f"{x * 100:+.1f}%"
    lines = [f"# Daily market movement report - {day['date']}", "",
             f"{day['n_flagged']} holdings flagged, {day['n_investigated']} investigated "
             f"(LLM mode: {day['llm_mode']}, model: {day['model']}).", ""]
    for r in day["reports"]:
        lines += [f"## {r['ticker']} - {r['name']} ({r['sector']}): {f(r['raw_return'])}",
                  f"**Cause:** {r['primary_cause']}"
                  + (f" (secondary: {r['secondary_cause']})" if r.get("secondary_cause") not in (None, "none") else "")
                  + f" | confidence: {r['confidence']} | decided by: {r['decided_by']} | review: {r['review']['status']}",
                  "", r["summary"] or "", "", f"*Uncertainty:* {r['uncertainty']}",
                  f"*Evidence cited:* {', '.join(r['cited_evidence']) or 'none'}"
                  + (f" | *Degraded sources:* {', '.join(r['degraded_sources'])}" if r["degraded_sources"] else ""), ""]
    if day["not_investigated"]:
        lines.append(f"Not investigated (daily cap): {', '.join(day['not_investigated'])}")
    return "\n".join(lines)
