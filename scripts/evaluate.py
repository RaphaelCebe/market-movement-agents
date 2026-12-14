"""Evaluation harness: run the multi-agent system on the annotated cases and compute metrics.

  python scripts/evaluate.py --mode off    --split test   # rule baseline (no LLM)
  python scripts/evaluate.py --mode live   --split test   # Gemini (records answers for replay)
  python scripts/evaluate.py --mode replay --split test   # Gemini answers replayed offline
Outputs (outputs/eval/): <mode>_<split>.jsonl (raw outputs + traces), <mode>_<split>_metrics.json
Use the dev split to tune prompts/thresholds, and report final numbers on the test split only.
"""
import argparse
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import replace

from mma.config import DATA_DIR, SETTINGS
from mma.llm import LLMClient
from mma.runner import Investigator

LABELS = ["market", "sector", "issuer", "data_quality", "unexplained"]


def macro_f1(pairs):
    f1s = []
    for lab in LABELS:
        tp = sum(1 for y, p in pairs if y == lab and p == lab)
        fp = sum(1 for y, p in pairs if y != lab and p == lab)
        fn = sum(1 for y, p in pairs if y == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def main(mode: str, split: str, limit: int | None):
    settings = replace(SETTINGS, llm=replace(SETTINGS.llm, mode=mode))
    inv = Investigator(settings, llm=LLMClient(settings.llm))
    cases = json.loads((DATA_DIR / "eval" / "cases.json").read_text())
    if split != "all":
        cases = [c for c in cases if c["split"] == split]
    cases = cases[:limit] if limit else cases
    out_dir = settings.output_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{mode}_{split}.jsonl"
    rows = []
    t0 = time.time()
    with raw_path.open("w", encoding="utf-8") as fh:
        for i, c in enumerate(cases, 1):
            r = inv.investigate(c["ticker"], c["date"])
            row = {"case": c, "prediction": r["primary_cause"], "correct": r["primary_cause"] == c["expected_label"],
                   "report": r}
            rows.append(row)
            fh.write(json.dumps(row, default=str) + "\n")
            print(f"[{i}/{len(cases)}] {c['case_id']:32} expected={c['expected_label']:12} "
                  f"got={r['primary_cause']:12} {'OK ' if row['correct'] else 'ERR'} ({r['decided_by']})")

    pairs = [(r["case"]["expected_label"], r["prediction"]) for r in rows]
    per_cat = defaultdict(list)
    for r in rows:
        per_cat[r["case"]["category"]].append(r["correct"])
    deg = [r for r in rows if r["case"]["expected_degraded"]]
    m = [r["report"]["metrics"] for r in rows]
    metrics = {
        "mode": mode, "model": settings.llm.model if mode != "off" else None, "split": split, "n_cases": len(rows),
        "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "macro_f1": macro_f1(pairs),
        "per_category_accuracy": {k: sum(v) / len(v) for k, v in sorted(per_cat.items())},
        "confusion": {f"{y}->{p}": n for (y, p), n in sorted(Counter(pairs).items())},
        "flagged_by_detection": sum(r["report"]["flagged"] for r in rows) / len(rows),
        "grounding_pass_rate": sum(bool(r["report"]["grounding"] and r["report"]["grounding"]["ok"]) for r in rows) / len(rows),
        "llm_draft_accepted_rate": sum(str(r["report"]["decided_by"]).startswith("llm") for r in rows) / len(rows),
        "degraded_reported_rate": (sum(bool(r["report"]["degraded_sources"]) for r in deg) / len(deg)) if deg else None,
        "first_draft_pass_rate": (lambda xs: sum(xs) / len(xs) if xs else None)(
            [next(t["ok"] for t in r["report"]["trace"] if t["node"] == "grounding_check")
             for r in rows if str(r["report"]["decided_by"]).startswith(("llm", "rules (LLM draft"))]),
        "rejection_reasons": dict(Counter(p.split(":")[0][:80] for r in rows for t in r["report"]["trace"]
                                          if t["node"] == "grounding_check" for p in t["problems"])),
        "llm_calls_from_cache": sum(1 for r in rows for t in r["report"]["trace"] if t["node"] == "llm" and t.get("cached")),
        "false_cause_rate": sum(1 for y, p in pairs if p != y and p != "unexplained") / len(rows),
        "latency_ms_median": statistics.median(x["latency_ms"] for x in m),
        "latency_ms_p95": sorted(x["latency_ms"] for x in m)[int(0.95 * (len(m) - 1))],
        "llm_calls_total": sum(x["llm_calls"] for x in m), "input_tokens_total": sum(x["input_tokens"] for x in m),
        "output_tokens_total": sum(x["output_tokens"] for x in m), "cost_usd_total": round(sum(x["cost_usd"] for x in m), 6),
        "wall_time_s": round(time.time() - t0, 1),
    }
    (out_dir / f"{mode}_{split}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["off", "live", "replay"], default=os.getenv("MMA_LLM_MODE", "off"))
    p.add_argument("--split", choices=["dev", "test", "all"], default="test")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    main(a.mode, a.split, a.limit)
