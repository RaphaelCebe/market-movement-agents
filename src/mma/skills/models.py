from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Cause = Literal["market", "sector", "issuer", "data_quality", "unexplained"]


class Evidence(BaseModel):
    """One fact produced by a tool. Only evidence can be cited in the report."""
    id: str                                  # M1, S2, I1, Q1 ... (prefix = agent)
    agent: str
    tool: str
    as_of: str                               # timestamp of the underlying data
    kind: Literal["quantitative", "news", "quality", "error"]
    supports: Literal["market", "sector", "issuer", "data_quality", "none"] = "none"
    summary: str
    values: dict[str, float] = Field(default_factory=dict)


class NewsItemAssessment(BaseModel):
    news_id: str
    relevant: bool = Field(description="True only if the item can plausibly explain today's move of this stock")
    direction: Literal["positive", "negative", "neutral"]
    materiality: Literal["high", "medium", "low"]
    reason: str = Field(max_length=200)


class NewsAssessment(BaseModel):
    items: list[NewsItemAssessment]


class ExplanationDraft(BaseModel):
    primary_cause: Cause
    secondary_cause: Literal["market", "sector", "issuer", "none"] = "none"
    confidence: Literal["low", "medium", "high"]
    cited_evidence: list[str] = Field(description="ids of the evidence items supporting the conclusion")
    summary: str = Field(description="3-5 sentences for a portfolio manager; numbers only from evidence")
    uncertainty: str = Field(description="what is unknown or could not be checked")
