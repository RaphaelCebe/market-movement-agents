"""Evaluate the quantitative layer alone (no LLM): does it flag the annotated cases, and how many false alarms?"""
import argparse
import json
from collections import Counter

from mma.config import DATA_DIR, SETTINGS
from mma.data import db
from mma.detection.anomaly import scan_day
from mma.detection.market_data import MarketData


def main(split: str | None):
    md = MarketData(db.connect(SETTINGS.db_path))
    cases = json.loads((DATA_DIR / "eval" / "cases.json").read_text())
    events = json.loads((DATA_DIR / "eval" / "events.json").read_text())
    if split:
        cases = [c for c in cases if c["split"] == split]
    legit = {(d, t) for ev in events for d in ev["dates"] for t in ev["tickers"]}
    first = min(c["date"] for c in json.loads((DATA_DIR / "eval" / "cases.json").read_text()))
    days = [d for d in md.calendar if d >= first]

    flags = {}
    for d in days:
        for a in scan_day(md, d):
            flags[(d, a.ticker)] = a
    tp = [k for k in flags if k in legit or (k[0], "*") in legit]
    fp = [k for k in flags if k not in tp]
    hit = [c for c in cases if (c["date"], c["ticker"]) in flags]
    dq_ok = sum((flags[(c["date"], c["ticker"])].trigger != "price_move") == (c["expected_label"] == "data_quality")
                for c in hit)
    print(f"Days scanned: {len(days)} | flags: {len(flags)} | linked to an injected event: {len(tp)} | other: {len(fp)}")
    print(f"Case recall ({split or 'all'}): {len(hit)}/{len(cases)} = {len(hit)/len(cases):.1%}")
    print(f"Data-quality routing correct on detected cases: {dq_ok}/{len(hit)}")
    missed = [c for c in cases if (c["date"], c["ticker"]) not in flags]
    for c in missed:
        print("  MISSED", c["case_id"], c["date"], c["ticker"], c["expected_label"])
    print("Flag triggers:", Counter(a.trigger for a in flags.values()))
    for k in fp[:15]:
        a = flags[k]
        print(f"  OTHER {k} r={a.raw_return:+.3f} z_raw={a.z_raw:+.2f} z_abn={a.z_abnormal:+.2f} q={a.quality.status}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test"])
    main(p.parse_args().split)
