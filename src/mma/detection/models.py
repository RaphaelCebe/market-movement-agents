"""Typed outputs of the quantitative layer (validated with Pydantic, serialisable into traces)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["info", "warning", "critical"]


class QualityIssue(BaseModel):
    code: str
    severity: Severity
    detail: str
    evidence: dict[str, float | str | None] = Field(default_factory=dict)


class QualityReport(BaseModel):
    ticker: str
    date: str
    status: Literal["pass", "fail", "degraded"]
    issues: list[QualityIssue] = Field(default_factory=list)
    checks_run: list[str] = Field(default_factory=list)
    checks_skipped: list[str] = Field(default_factory=list)


class Anomaly(BaseModel):
    """One holding whose move (or data) needs an investigation on a given day."""
    date: str
    ticker: str
    name: str
    sector: str
    trigger: Literal["price_move", "data_quality", "both"]
    raw_return: float | None = None
    z_raw: float | None = None
    expected_return: float | None = None
    market_return: float | None = None
    sector_index_return: float | None = None
    market_contribution: float | None = None
    sector_contribution: float | None = None
    abnormal_return: float | None = None
    z_abnormal: float | None = None
    beta_market: float | None = None
    beta_sector: float | None = None
    r2: float | None = None
    n_obs: int = 0
    position_quantity: int = 0
    pnl_impact: float | None = None
    degraded_inputs: list[str] = Field(default_factory=list)
    quality: QualityReport
