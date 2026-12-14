"""In-memory view of the snapshot. Every accessor takes an `as_of` date and never returns later data
(protection against look-ahead bias)."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from mma.config import SETTINGS
from mma.data import db


class MarketData:
    def __init__(self, conn: sqlite3.Connection, settings=SETTINGS):
        self.conn = conn
        self.settings = settings
        q = settings.quality
        self.calendar: list[str] = db.trading_days(conn)
        self._pos = {d: i for i, d in enumerate(self.calendar)}

        prices = pd.read_sql("SELECT id, date, ticker, source, close, volume FROM prices ORDER BY id", conn)
        a = prices[prices.source == q.primary_source]
        b = prices[prices.source == q.reference_source]
        n_quotes = a.groupby(["date", "ticker"]).close.nunique()
        self.duplicates = {k: True for k, v in n_quotes.items() if v > 1}
        cal = pd.Index(self.calendar, name="date")
        first = a.groupby(["date", "ticker"]).first()
        self.primary = first.close.unstack().reindex(cal)
        self.primary_volume = first.volume.unstack().reindex(cal)
        self.reference = b.groupby(["date", "ticker"]).close.first().unstack().reindex(cal)
        self.all_quotes = a.groupby(["date", "ticker"]).close.apply(list).to_dict()

        lv = pd.read_sql("SELECT date, index_code, level FROM index_levels", conn)
        self.index_levels = lv.pivot(index="date", columns="index_code", values="level").reindex(cal)
        self.index_returns = self.index_levels.pct_change()

        ca = pd.read_sql("SELECT ticker, ex_date, action, ratio FROM corporate_actions", conn)
        self.splits = ca[ca.action == "split"]

        self.issuers = pd.read_sql(
            "SELECT i.ticker, i.name, i.sector, s.index_code FROM issuers i JOIN sectors s ON s.code=i.sector",
            conn).set_index("ticker")
        self.positions = pd.read_sql(
            "SELECT ticker, quantity, avg_cost FROM positions WHERE portfolio_id=?", conn,
            params=(settings.portfolio_id,)).set_index("ticker")

    # ---------- calendar ----------
    def prev_day(self, date: str) -> str | None:
        i = self._pos.get(date)
        return None if not i else self.calendar[i - 1]

    def window(self, date: str, n: int) -> list[str]:
        """The n trading days strictly before `date`."""
        i = self._pos[date]
        return self.calendar[max(0, i - n):i]

    # ---------- price histories ----------
    def clean_history(self, ticker: str, as_of: str, n: int) -> pd.Series:
        """Returns over the n days before `as_of`, using only prices confirmed by the reference vendor and
        adjusted for splits. Used to ESTIMATE the model, never to measure the day under investigation."""
        days = self.window(as_of, n + 1)
        a = self.primary.loc[days, ticker].astype(float)
        b = self.reference.loc[days, ticker].astype(float)
        ok = (a / b - 1).abs() <= self.settings.quality.max_cross_source_gap
        px = a.where(ok)
        for _, s in self.splits[self.splits.ticker == ticker].iterrows():
            px[px.index < s.ex_date] = px[px.index < s.ex_date] / s.ratio
        if (self.primary_volume.loc[days, ticker] == 0).any():
            px[self.primary_volume.loc[days, ticker] == 0] = np.nan  # stale quotes carry no information
        return px.pct_change(fill_method=None).iloc[1:]

    def raw_return(self, ticker: str, date: str) -> float | None:
        """Return as reported by the primary vendor (what the desk actually sees)."""
        prev = self.prev_day(date)
        if prev is None:
            return None
        p0, p1 = self.primary.at[prev, ticker], self.primary.at[date, ticker]
        if pd.isna(p0) or pd.isna(p1) or p0 <= 0:
            return None
        return float(p1 / p0 - 1)
