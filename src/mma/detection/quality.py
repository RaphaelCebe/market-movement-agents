"""Data-quality checks, run BEFORE any explanation: a wrong price must never be 'explained' by news."""
from __future__ import annotations

import math

import pandas as pd

from mma.data import db
from mma.detection.market_data import MarketData
from mma.detection.models import QualityIssue, QualityReport


def check(md: MarketData, ticker: str, date: str) -> QualityReport:
    q = md.settings.quality
    issues: list[QualityIssue] = []
    run, skipped = [], []
    prev = md.prev_day(date)
    p1 = md.primary.at[date, ticker]
    p0 = md.primary.at[prev, ticker] if prev else float("nan")

    run.append("missing_price")
    if pd.isna(p1):
        issues.append(QualityIssue(code="MISSING_PRICE", severity="critical",
                                   detail=f"No {q.primary_source} close for {ticker} on {date}."))
    if prev and pd.isna(p0):
        issues.append(QualityIssue(code="MISSING_PREVIOUS_CLOSE", severity="critical",
                                   detail=f"No {q.primary_source} close on {prev}: today's return is not computable."))

    run.append("duplicate_quotes")
    if md.duplicates.get((date, ticker)):
        issues.append(QualityIssue(code="DUPLICATE_CONFLICT", severity="critical",
                                   detail="Several different closes were received for the same day.",
                                   evidence={"quotes": str(md.all_quotes.get((date, ticker)))}))

    run.append("non_positive_price")
    if not pd.isna(p1) and p1 <= 0:
        issues.append(QualityIssue(code="NON_POSITIVE_PRICE", severity="critical", detail=f"Close = {p1}."))

    run.append("stale_price")
    vol = md.primary_volume[ticker]
    if not pd.isna(p1) and prev and vol.at[date] == 0 and p1 == p0:
        issues.append(QualityIssue(code="STALE_PRICE", severity="critical",
                                   detail="Unchanged close with zero volume: the feed is probably frozen."))
    hist = md.window(date, q.stale_days)
    if len(hist) == q.stale_days and (vol.loc[hist] == 0).all() and md.primary.loc[hist, ticker].nunique() == 1:
        issues.append(QualityIssue(code="STALE_HISTORY", severity="critical",
                                   detail=f"The previous {q.stale_days} closes were frozen: today's return "
                                          f"aggregates several days of real moves."))

    for label, d in (("today", date), ("previous", prev)):
        if d is None:
            continue
        name = f"cross_source_{label}"
        a, b = md.primary.at[d, ticker], md.reference.at[d, ticker]
        if pd.isna(b):
            skipped.append(name)
            continue
        run.append(name)
        if not pd.isna(a) and abs(a / b - 1) > q.max_cross_source_gap:
            issues.append(QualityIssue(
                code="CROSS_SOURCE_DIVERGENCE" if label == "today" else "PREVIOUS_CLOSE_DIVERGENCE",
                severity="critical",
                detail=f"{q.primary_source} and {q.reference_source} disagree on the {d} close.",
                evidence={"date": d, q.primary_source: float(a), q.reference_source: float(b),
                          "gap": round(float(a / b - 1), 4)}))

    run.append("decimal_shift")
    # Compare with the reference vendor when possible (a real move cannot fake a x10 gap), else with yesterday.
    ref = md.reference.at[date, ticker]
    base, base_name = (ref, q.reference_source) if not pd.isna(ref) else (p0, "previous close")
    if not (pd.isna(base) or pd.isna(p1)) and base > 0 and p1 > 0:
        ratio = p1 / base
        k = round(math.log10(ratio))
        if k != 0 and abs(ratio / 10 ** k - 1) <= q.decimal_tolerance:
            issues.append(QualityIssue(code="DECIMAL_SHIFT", severity="critical",
                                       detail=f"Close / {base_name} = {ratio:.4f}, a power of ten (10^{k}).",
                                       evidence={"ratio": round(float(ratio), 4)}))

    run.append("corporate_actions")
    for _, s in md.splits[(md.splits.ticker == ticker) & (md.splits.ex_date == date)].iterrows():
        if not (pd.isna(p0) or pd.isna(p1)) and abs((p1 / p0) * s.ratio - 1) <= q.split_tolerance:
            issues.append(QualityIssue(code="UNADJUSTED_CORPORATE_ACTION", severity="critical",
                                       detail=f"{s.ratio:g}:1 split on {date}; prices are not adjusted.",
                                       evidence={"ratio": float(s.ratio), "raw_return": round(float(p1 / p0 - 1), 4)}))
        else:
            issues.append(QualityIssue(code="CORPORATE_ACTION_DAY", severity="info",
                                       detail=f"{s.ratio:g}:1 split on {date} (prices look adjusted)."))

    if db.source_down(md.conn, date, q.reference_source):
        skipped.append("reference_source")

    critical = any(i.severity == "critical" for i in issues)
    status = "fail" if critical else ("degraded" if skipped else "pass")
    return QualityReport(ticker=ticker, date=date, status=status, issues=issues, checks_run=run, checks_skipped=skipped)
