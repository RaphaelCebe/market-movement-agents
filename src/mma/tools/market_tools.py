"""Data tools used by the agents. Each tool:
  * has a Pydantic input schema (validated before execution: bad ticker/date -> ToolInputError),
  * only returns data available at the market close of `date` (no look-ahead),
  * raises SourceUnavailable when the simulated source is down (replayable outages),
  * returns plain JSON-serialisable dicts, which become 'evidence' visible in the traces.
"""
from __future__ import annotations

import re
from datetime import datetime

import numpy as np
import pandas as pd
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, field_validator

from mma.data import db
from mma.detection import quality
from mma.detection.anomaly import measure
from mma.detection.market_data import MarketData


class SourceUnavailable(RuntimeError):
    """A data source is down. The agent must report it, never guess."""


# ---------- input schemas ----------
class DateInput(BaseModel):
    date: str = Field(description="Trading day, YYYY-MM-DD")

    @field_validator("date")
    @classmethod
    def _iso(cls, v: str) -> str:
        datetime.strptime(v, "%Y-%m-%d")
        return v


class TickerDateInput(DateInput):
    ticker: str = Field(description="Issuer ticker, 4 capital letters")

    @field_validator("ticker")
    @classmethod
    def _ticker(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Z]{4}", v):
            raise ValueError("ticker must be 4 capital letters")
        return v


class SectorDateInput(DateInput):
    sector: str = Field(description="Sector code, e.g. ENERGY")


# ---------- implementations ----------
class MarketTools:
    def __init__(self, md: MarketData):
        self.md = md
        self.close = md.settings.market_close_utc

    def _check_day(self, date: str, ticker: str | None = None):
        if date not in self.md._pos:
            raise ValueError(f"{date} is not a trading day of the snapshot")
        if ticker is not None and ticker not in self.md.issuers.index:
            raise ValueError(f"unknown ticker {ticker}")

    def _window(self, date: str) -> tuple[str, str]:
        prev = self.md.prev_day(date) or date
        return f"{prev}T{self.close}Z", f"{date}T{self.close}Z"

    def _news(self, date: str, where: str, params: tuple, lookback_days: int = 0) -> list[dict]:
        if (msg := db.source_down(self.md.conn, date, "newswire")):
            raise SourceUnavailable(f"newswire: {msg}")
        start, end = self._window(date)
        if lookback_days:
            i = self.md._pos[date]
            start = f"{self.md.calendar[max(0, i - lookback_days)]}T{self.close}Z"
        rows = self.md.conn.execute(
            f"SELECT id, published_at, scope, ticker, sector, headline, body FROM news "
            f"WHERE published_at > ? AND published_at <= ? AND {where} ORDER BY published_at",
            (start, end, *params)).fetchall()
        win_start = self._window(date)[0]
        return [dict(r) | {"news_id": f"N{r['id']}", "in_window": r["published_at"] > win_start} for r in rows]

    def attribution(self, ticker: str, date: str) -> dict:
        self._check_day(date, ticker)
        a = measure(self.md, ticker, date)
        keys = ["raw_return", "z_raw", "expected_return", "market_return", "market_contribution",
                "sector_index_return", "sector_contribution", "abnormal_return", "z_abnormal",
                "beta_market", "beta_sector", "r2", "n_obs", "position_quantity", "pnl_impact"]
        return {"ticker": ticker, "date": date, "as_of": f"{date}T{self.close}Z",
                **{k: getattr(a, k) for k in keys}, "degraded_inputs": a.degraded_inputs}

    def market_index(self, date: str) -> dict:
        self._check_day(date)
        r = self.md.index_returns["MKT"]
        hist = r.loc[self.md.window(date, 120)].dropna()
        sigma = 1.4826 * np.median(np.abs(hist - hist.median()))
        rets = pd.Series({t: self.md.raw_return(t, date) for t in self.md.issuers.index}).dropna()
        same = float((np.sign(rets) == np.sign(r.at[date])).mean())
        return {"index": "MKT", "date": date, "as_of": f"{date}T{self.close}Z",
                "market_return": float(r.at[date]), "market_z": float((r.at[date] - hist.median()) / sigma),
                "breadth_same_direction": same, "n_stocks": int(len(rets))}

    def macro_news(self, date: str) -> dict:
        self._check_day(date)
        return {"date": date, "window_utc": list(self._window(date)), "items": self._news(date, "scope='macro'", ())}

    def sector_index(self, sector: str, date: str) -> dict:
        self._check_day(date)
        if (msg := db.source_down(self.md.conn, date, "sector_index")):
            raise SourceUnavailable(f"sector_index: {msg}")
        code = self.md.issuers[self.md.issuers.sector == sector].index_code.iloc[0]
        days = self.md.window(date, 120)
        rs, rm = self.md.index_returns.loc[days, code], self.md.index_returns.loc[days, "MKT"]
        ok = rs.notna() & rm.notna()
        beta = float(np.polyfit(rm[ok], rs[ok], 1)[0])
        excess_hist = rs[ok] - beta * rm[ok]
        sigma = 1.4826 * np.median(np.abs(excess_hist - excess_hist.median()))
        r_s, r_m = float(self.md.index_returns.at[date, code]), float(self.md.index_returns.at[date, "MKT"])
        return {"sector": sector, "index": code, "date": date, "as_of": f"{date}T{self.close}Z",
                "sector_return": r_s, "sector_beta_to_market": beta, "sector_excess_return": r_s - beta * r_m,
                "sector_excess_z": (r_s - beta * r_m) / sigma}

    def peer_returns(self, ticker: str, date: str) -> dict:
        """Fallback when the sector index is down: same-sector peers, reference vendor prices."""
        self._check_day(date, ticker)
        sector = self.md.issuers.at[ticker, "sector"]
        peers = [t for t in self.md.issuers.index if t != ticker and self.md.issuers.at[t, "sector"] == sector]
        prev = self.md.prev_day(date)
        out = {}
        for t in peers:
            p0, p1 = self.md.reference.at[prev, t], self.md.reference.at[date, t]
            if not (pd.isna(p0) or pd.isna(p1)):
                out[t] = float(p1 / p0 - 1)
        r_m = float(self.md.index_returns.at[date, "MKT"])
        mean = float(np.mean(list(out.values()))) if out else None
        return {"ticker": ticker, "sector": sector, "date": date, "as_of": f"{date}T{self.close}Z",
                "peer_returns": out, "peer_mean_return": mean,
                "peer_mean_minus_market": None if mean is None else mean - r_m}

    def sector_news(self, sector: str, date: str) -> dict:
        self._check_day(date)
        return {"sector": sector, "date": date, "window_utc": list(self._window(date)),
                "items": self._news(date, "scope='sector' AND sector=?", (sector,))}

    def issuer_news(self, ticker: str, date: str) -> dict:
        """News in the investigation window (previous close -> close) plus older items of the last 7 days,
        explicitly marked in_window=False. Items published after the close are never returned."""
        self._check_day(date, ticker)
        return {"ticker": ticker, "date": date, "window_utc": list(self._window(date)),
                "items": self._news(date, "scope='issuer' AND ticker=?", (ticker,), lookback_days=7)}

    def price_quality(self, ticker: str, date: str) -> dict:
        self._check_day(date, ticker)
        return quality.check(self.md, ticker, date).model_dump()

    def vendor_quotes(self, ticker: str, date: str) -> dict:
        self._check_day(date, ticker)
        prev = self.md.prev_day(date)
        f = lambda x: None if pd.isna(x) else float(x)
        return {"ticker": ticker, "date": date, "previous_date": prev,
                "primary_close": f(self.md.primary.at[date, ticker]),
                "primary_previous_close": f(self.md.primary.at[prev, ticker]),
                "reference_close": f(self.md.reference.at[date, ticker]),
                "reference_previous_close": f(self.md.reference.at[prev, ticker]),
                "primary_volume": f(self.md.primary_volume.at[date, ticker])}


def build_tools(md: MarketData) -> dict[str, StructuredTool]:
    """Wrap the implementations as LangChain tools (schema-validated, traced in LangSmith)."""
    impl = MarketTools(md)
    spec = [
        ("attribution", TickerDateInput, "Market/sector/abnormal decomposition of a stock return."),
        ("market_index", DateInput, "Market index return, its z-score and market breadth."),
        ("macro_news", DateInput, "Macro news published between the previous close and the close."),
        ("sector_index", SectorDateInput, "Sector index return and its excess over the market."),
        ("peer_returns", TickerDateInput, "Returns of same-sector peers (fallback for the sector index)."),
        ("sector_news", SectorDateInput, "Sector news published between the previous close and the close."),
        ("issuer_news", TickerDateInput, "Issuer news (window + last 7 days, flagged in_window)."),
        ("price_quality", TickerDateInput, "Data-quality checks on the price of a stock."),
        ("vendor_quotes", TickerDateInput, "Closes from the primary and the reference vendor."),
    ]
    return {name: StructuredTool.from_function(getattr(impl, name), name=name, description=desc, args_schema=schema)
            for name, schema, desc in spec}
