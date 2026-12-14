"""CLI: list the holdings flagged on one day, with the quantitative decomposition (no LLM)."""
import argparse

from mma.config import SETTINGS
from mma.data import db
from mma.detection.anomaly import scan_day
from mma.detection.market_data import MarketData

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("date", help="YYYY-MM-DD")
    d = p.parse_args().date
    md = MarketData(db.connect(SETTINGS.db_path))
    for a in scan_day(md, d):
        fmt = lambda x: "   n/a" if x is None else f"{x:+.2%}"
        print(f"{a.ticker:5} {a.trigger:12} ret {fmt(a.raw_return)} | market {fmt(a.market_contribution)} "
              f"| sector {fmt(a.sector_contribution)} | abnormal {fmt(a.abnormal_return)} "
              f"(z={a.z_abnormal if a.z_abnormal is None else round(a.z_abnormal, 1)}) | quality {a.quality.status} "
              f"{[i.code for i in a.quality.issues]}")
