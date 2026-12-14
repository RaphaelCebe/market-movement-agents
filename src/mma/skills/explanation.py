"""Skill 3 - explanation synthesis (LLM) with a deterministic rule-based fallback.
The rule-based version is also the BASELINE of the evaluation (same tools, no LLM)."""
from __future__ import annotations

import json

from mma.llm import LLMClient, LLMResult
from mma.skills.attribution import Hypothesis
from mma.skills.models import Evidence, ExplanationDraft

NAME = "explanation_synthesis"
DESCRIPTION = "Compare market, sector, issuer and data-quality explanations and draft a cited daily comment."

SYSTEM = """You are a risk analyst writing the daily explanation of an unusual stock move for a portfolio manager.
You receive the quantitative decomposition and evidence items produced by tools. Compare the hypotheses:
market, sector, issuer (company-specific news), data_quality, or unexplained.
Hard rules:
1. Use ONLY numbers that appear in the evidence values. Write returns as percentages with one decimal (e.g. -8.2%).
   Do not compute new numbers (no sums, no differences, no rounding to integers).
   Write dates only in the YYYY-MM-DD format.
2. Cite the evidence ids you rely on in cited_evidence.
3. 'issuer' requires a relevant in-window issuer news item. Old news (in_window=false) or news published after the
   close can never explain the move.
4. If no hypothesis is supported, answer primary_cause='unexplained' and say what is missing. Never invent a cause.
5. If any evidence has kind='error' (a data source failed), name that source in 'uncertainty' and never use
   confidence='high'.
7. When you mention a news item, cite its id and describe it faithfully; do not attribute the move to news whose
   direction contradicts the move (e.g. good news on a down day).
6. secondary_cause is for a smaller but real contribution (e.g. market fell too but issuer news dominates)."""


def run(llm: LLMClient, anomaly: dict, hypotheses: list[Hypothesis], evidence: list[Evidence],
        feedback: list[str] | None = None) -> LLMResult:
    payload = {
        "stock": {k: anomaly.get(k) for k in ("ticker", "name", "sector", "date")},
        "hypotheses": [h.model_dump() for h in hypotheses],
        "evidence": [e.model_dump(exclude={"agent"}) for e in evidence],
    }
    human = json.dumps(payload, indent=1, default=str)
    if feedback:
        human += "\n\nYour previous draft was REJECTED by the grounding check:\n- " + "\n- ".join(feedback) + \
                 "\nFix these problems."
    return llm.structured(ExplanationDraft, [("system", SYSTEM), ("human", human)])


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def rules(anomaly: dict, hypotheses: list[Hypothesis], evidence: list[Evidence]) -> ExplanationDraft:
    """Deterministic decision used as fallback and as baseline."""
    by = {h.cause: h for h in hypotheses}
    quality = [e for e in evidence if e.supports == "data_quality"]
    errors = [e for e in evidence if e.kind == "error"]
    unc = ("Sources unavailable: " + ", ".join(e.tool for e in errors) + ". ") if errors else ""
    r = anomaly.get("raw_return")
    if quality:
        return ExplanationDraft(primary_cause="data_quality", confidence="high", cited_evidence=[e.id for e in quality],
                                summary=f"The reported move of {anomaly['ticker']} is not reliable: "
                                        f"{quality[0].summary} The price must be corrected before any explanation.",
                                uncertainty=unc + "The true move of the day is unknown until the price is fixed.")
    news = [e for e in evidence if e.kind == "news" and e.supports == "issuer"]
    mkt = [e for e in evidence if e.supports == "market"]
    sec = [e for e in evidence if e.supports == "sector"]
    if by.get("issuer") and by["issuer"].supported and news:
        second = "market" if by.get("market") and (by["market"].share_of_move or 0) >= 0.3 else "none"
        return ExplanationDraft(primary_cause="issuer", secondary_cause=second, confidence="high" if not errors else "medium",
                                cited_evidence=[e.id for e in news + mkt[:1]],
                                summary=f"{anomaly['ticker']} moved {_pct(r)} with an abnormal return of "
                                        f"{_pct(anomaly.get('abnormal_return'))}, explained by issuer news: "
                                        f"{news[0].summary}", uncertainty=unc or "None.")
    for cause, ev in (("sector", sec), ("market", mkt)):
        h = by.get(cause)
        if h and h.supported and ev:
            return ExplanationDraft(primary_cause=cause, confidence="medium" if errors else "high",
                                    cited_evidence=[e.id for e in ev],
                                    summary=f"{anomaly['ticker']} moved {_pct(r)}; {h.rationale}",
                                    uncertainty=unc or "None.")
    return ExplanationDraft(primary_cause="unexplained", confidence="low", cited_evidence=[],
                            summary=f"{anomaly['ticker']} moved {_pct(r)} and no market, sector or valid issuer "
                                    f"evidence explains it.",
                            uncertainty=unc + "Possible unreported news, flows or rumours; needs analyst follow-up.")
