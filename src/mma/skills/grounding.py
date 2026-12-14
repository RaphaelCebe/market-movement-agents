"""Skill 4 - grounding check (deterministic). Every number in the text must come from a tool result, every cited
evidence id must exist, and the conclusion must be backed by the right kind of evidence."""
from __future__ import annotations

import re

from pydantic import BaseModel

from mma.skills.models import Evidence, ExplanationDraft

NAME = "grounding_check"
DESCRIPTION = "Verify that numbers, citations and the conclusion of a draft are supported by tool evidence."

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(T[\d:]+Z)?")
_ID = re.compile(r"\b[MSIQ]\d+\b")
_NUM = re.compile(r"(?<![A-Za-z\d])[-+]?\d+(?:[.,]\d+)?")


class GroundingResult(BaseModel):
    ok: bool
    problems: list[str]
    unsupported_numbers: list[str] = []


def _allowed(evidence: list[Evidence]) -> list[float]:
    vals = []
    for e in evidence:
        for v in e.values.values():
            vals += [abs(v), abs(v * 100)]
        # numbers written inside a tool's own text output (e.g. "2:1 split", "previous 3 closes") are grounded too
        vals += [abs(float(x)) for x in _NUM.findall(_DATE.sub(" ", e.summary))]
        # dates written in words ("January 2, 2025") come from the evidence timestamps: year/month/day are grounded
        vals += [float(x) for x in re.findall(r"\d+", e.as_of)]
    return vals


def run(draft: ExplanationDraft, evidence: list[Evidence]) -> GroundingResult:
    problems, bad = [], []
    ids = {e.id: e for e in evidence}
    allowed = _allowed(evidence)
    for text in (draft.summary, draft.uncertainty):
        clean = _ID.sub(" ", _DATE.sub(" ", text))
        for tok in _NUM.findall(clean):
            n = abs(float(tok.replace(",", ".")))
            if not any(abs(n - c) <= 0.05 + 0.01 * c for c in allowed):
                bad.append(tok)
    if bad:
        problems.append(f"numbers not found in any tool result: {sorted(set(bad))}")
    unknown = [i for i in draft.cited_evidence if i not in ids]
    if unknown:
        problems.append(f"cited evidence does not exist: {unknown}")
    if not draft.cited_evidence and draft.primary_cause != "unexplained":
        problems.append("a cause other than 'unexplained' must cite evidence")
    cited = [ids[i] for i in draft.cited_evidence if i in ids]
    need = {"issuer": "issuer", "sector": "sector", "market": "market", "data_quality": "data_quality"}
    cause = draft.primary_cause
    if cause in need and not any(e.supports == need[cause] for e in cited):
        problems.append(f"'{cause}' is not supported by any cited evidence (supports='{need[cause]}' required)")
    if cause == "issuer" and not any(e.kind == "news" and e.supports == "issuer" for e in cited):
        problems.append("'issuer' requires a relevant in-window issuer news item")
    failed = [e for e in evidence if e.kind == "error"]
    if failed:
        if draft.confidence == "high":
            problems.append("a data source failed (" + ", ".join(e.tool for e in failed) + "): confidence cannot be 'high'")
        words = ("unavailable", "failed", "error", "outage", "down", "could not") + tuple(e.tool for e in failed)
        if not any(w in draft.uncertainty.lower() for w in words):
            problems.append("the uncertainty field must say which data source failed")
    return GroundingResult(ok=not problems, problems=problems, unsupported_numbers=sorted(set(bad)))
