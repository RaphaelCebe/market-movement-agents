"""Quantitative anomaly detection. No language model is involved here.

For each holding, on the window of the 120 previous days (clean data only):
    sector_excess = r_sector - beta_sm * r_market                (sector move not explained by the market)
    r_stock       = alpha + b_m * r_market + b_s * sector_excess + eps
On day t:
    expected   = alpha + b_m * r_m(t) + b_s * sector_excess(t)
    abnormal   = r(t) - expected
    z_abnormal = abnormal / robust_sigma(eps)       robust sigma = 1.4826 * MAD (insensitive to past shocks)
    z_raw      = (r(t) - median) / robust_sigma(r)
Flag if |r| >= 2 % and (|z_raw| >= 3 or |z_abnormal| >= 3), or if the data-quality check fails.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mma.data import db
from mma.detection import quality
from mma.detection.market_data import MarketData
from mma.detection.models import Anomaly


def _robust_sigma(x: np.ndarray) -> float:
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med))) or float(np.std(x)) or 1e-9


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    X1 = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ coef
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else 0.0
    return coef, resid, float(r2)


def measure(md: MarketData, ticker: str, date: str) -> Anomaly:
    """Compute all metrics for one holding on one day (whether or not it ends up flagged)."""
    cfg = md.settings.detection
    info = md.issuers.loc[ticker]
    qual = quality.check(md, ticker, date)
    degraded: list[str] = []
    sector_down = db.source_down(md.conn, date, "sector_index") is not None
    if sector_down:
        degraded.append("sector_index")

    r_t = md.raw_return(ticker, date)
    hist = md.clean_history(ticker, date, cfg.estimation_window)
    days = list(hist.index)
    rm = md.index_returns.loc[days, "MKT"]
    rs = md.index_returns.loc[days, info.index_code]
    frame = pd.DataFrame({"y": hist, "m": rm, "s": rs}).dropna()
    pos = md.positions.loc[ticker] if ticker in md.positions.index else None
    qty = int(pos.quantity) if pos is not None else 0

    out = dict(date=date, ticker=ticker, name=info["name"], sector=info.sector, trigger="price_move",
               raw_return=r_t, n_obs=len(frame), position_quantity=qty, degraded_inputs=degraded, quality=qual)
    if len(frame) < cfg.min_observations or r_t is None:
        return Anomaly(**out)

    beta_sm = float(np.polyfit(frame.m, frame.s, 1)[0])
    sec_ex = frame.s - beta_sm * frame.m
    rm_t = float(md.index_returns.at[date, "MKT"])
    if sector_down:
        coef, resid, r2 = _ols(frame.y.values, frame[["m"]].values)
        a, bm, bs = coef[0], coef[1], None
        expected = a + bm * rm_t
        rs_t, sec_contrib = None, None
    else:
        coef, resid, r2 = _ols(frame.y.values, np.column_stack([frame.m, sec_ex]))
        a, bm, bs = coef
        rs_t = float(md.index_returns.at[date, info.index_code])
        sec_contrib = float(bs * (rs_t - beta_sm * rm_t))
        expected = a + bm * rm_t + sec_contrib
    abnormal = r_t - expected
    prev = md.prev_day(date)
    prev_px = md.primary.at[prev, ticker]
    out.update(
        z_raw=float((r_t - np.median(frame.y)) / _robust_sigma(frame.y.values)),
        expected_return=float(expected), market_return=rm_t, sector_index_return=rs_t,
        market_contribution=float(bm * rm_t), sector_contribution=sec_contrib,
        abnormal_return=float(abnormal), z_abnormal=float(abnormal / _robust_sigma(resid)),
        beta_market=float(bm), beta_sector=None if bs is None else float(bs), r2=r2,
        pnl_impact=None if pd.isna(prev_px) else float(qty * prev_px * r_t),
    )
    return Anomaly(**out)


def is_flagged(md: MarketData, a: Anomaly) -> bool:
    cfg = md.settings.detection
    move = (a.raw_return is not None and abs(a.raw_return) >= cfg.min_abs_return and (
        (a.z_raw is not None and abs(a.z_raw) >= cfg.z_raw_threshold)
        or (a.z_abnormal is not None and abs(a.z_abnormal) >= cfg.z_abnormal_threshold)))
    bad = a.quality.status == "fail"
    if move and bad:
        a.trigger = "both"
    elif bad:
        a.trigger = "data_quality"
    return move or bad


def scan_day(md: MarketData, date: str) -> list[Anomaly]:
    """All holdings that need an investigation on `date`, largest |P&L impact| first."""
    found = [a for t in md.positions.index if is_flagged(md, a := measure(md, t, date))]
    return sorted(found, key=lambda a: -abs(a.pnl_impact or 0))
