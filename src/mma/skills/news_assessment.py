"""Skill 2 - news assessment (LLM, with a keyword fallback).
Decides, for each news item, whether it can explain today's move. Items outside the window are never relevant."""
from __future__ import annotations

from mma.llm import LLMClient, LLMResult
from mma.skills.models import NewsAssessment, NewsItemAssessment

NAME = "news_assessment"
DESCRIPTION = "Judge whether timestamped news items can explain a stock move (relevance, direction, materiality)."

SYSTEM = """You are a sell-side equity analyst checking news against a stock move.
For EACH news item decide if it can plausibly explain the move of the stock on the given day.
Rules:
- An item with in_window=false was published before the previous close: it is already priced -> relevant=false.
- Routine items (conferences, results dates, office openings, appointments) are low materiality -> relevant=false.
- The news direction must be consistent with the sign of the move to be relevant.
Answer only with the requested structure, one entry per news_id."""

NEGATIVE = ("cut", "resign", "recall", "fine", "miss", "probe", "review", "slide", "plunge", "drop", "hit", "cap")
POSITIVE = ("takeover", "offer", "beat", "raise", "win", "contract", "rall", "jump", "surge", "high")


def fallback(items: list[dict], move: float) -> NewsAssessment:
    out = []
    for it in items:
        text = (it["headline"] + " " + it["body"]).lower()
        neg, pos = any(w in text for w in NEGATIVE), any(w in text for w in POSITIVE)
        direction = "negative" if neg and not pos else "positive" if pos and not neg else "neutral"
        consistent = (direction == "negative" and move < 0) or (direction == "positive" and move > 0)
        relevant = bool(it.get("in_window", True)) and consistent
        out.append(NewsItemAssessment(news_id=it["news_id"], relevant=relevant, direction=direction,
                                      materiality="high" if direction != "neutral" else "low",
                                      reason="keyword rule (fallback)"))
    return NewsAssessment(items=out)


def run(llm: LLMClient, ticker: str, name: str, date: str, move: float, items: list[dict]) -> tuple[NewsAssessment, LLMResult | None]:
    if not items:
        return NewsAssessment(items=[]), None
    lines = "\n".join(f"- news_id={i['news_id']} published_at={i['published_at']} in_window={i['in_window']} "
                      f"| {i['headline']} | {i['body']}" for i in items)
    human = f"Stock: {ticker} ({name}). Day: {date}. Move: {'down' if move < 0 else 'up'}.\nNews:\n{lines}"
    res = llm.structured(NewsAssessment, [("system", SYSTEM), ("human", human)])
    if res.parsed is None:
        return fallback(items, move), res
    known = {i["news_id"]: i for i in items}
    # guardrails: unknown ids dropped, out-of-window items forced to non-relevant
    clean = [a if known[a.news_id].get("in_window", True) else a.model_copy(update={"relevant": False})
             for a in res.parsed.items if a.news_id in known]
    return NewsAssessment(items=clean), res
