"""First live test: one investigation with Gemini. Needs GOOGLE_API_KEY in .env.
Usage: python scripts/smoke_gemini.py [TICKER] [DATE]   (default: the first annotated issuer case)"""
import json
import sys

from mma.config import DATA_DIR

from mma.runner import Investigator

if __name__ == "__main__":
    if len(sys.argv) == 3:
        ticker, date = sys.argv[1], sys.argv[2]
    else:
        c = next(c for c in json.loads((DATA_DIR / "eval" / "cases.json").read_text()) if c["category"] == "issuer")
        ticker, date = c["ticker"], c["date"]
    print(f"Investigating {ticker} on {date}")
    r = Investigator().investigate(ticker, date)
    print(json.dumps({k: r[k] for k in ("primary_cause", "secondary_cause", "confidence", "summary", "uncertainty",
                                        "cited_evidence", "decided_by", "grounding", "metrics", "errors")}, indent=2))
