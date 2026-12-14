"""End-to-end tests of the LangGraph workflow with a scripted fake LLM (no network, no key)."""
import json

import pytest

from mma.config import SETTINGS
from mma.llm import LLMClient
from mma.runner import Investigator
from mma.skills import news_assessment
from mma.skills.models import ExplanationDraft, NewsAssessment


def case(cases, category):
    return next(c for c in cases if c["category"] == category)


def make_fake(drafts, news_relevant=True):
    """News: keyword rule. Synthesis: returns the scripted drafts in order."""
    calls = {"synth": 0}

    def fake(schema, messages):
        human = messages[-1][1]
        if schema is NewsAssessment:
            ids = [l.split("news_id=")[1].split()[0] for l in human.splitlines() if "news_id=" in l]
            return {"items": [{"news_id": i, "relevant": news_relevant, "direction": "negative", "materiality": "high",
                               "reason": "fake"} for i in ids]}
        d = drafts[min(calls["synth"], len(drafts) - 1)]
        calls["synth"] += 1
        return d(json.loads(human.split("\n\nYour previous draft")[0]))
    return fake, calls


@pytest.fixture(scope="module")
def baseline(md):
    return Investigator(llm=LLMClient(SETTINGS.llm.__class__(mode="off")), md=md)


def test_baseline_routes_data_faults_without_llm(baseline, cases):
    c = case(cases, "dq_decimal_shift")
    r = baseline.investigate(c["ticker"], c["date"])
    assert r["primary_cause"] == "data_quality"
    assert r["metrics"]["llm_calls"] == 0
    assert [t["node"] for t in r["trace"] if t["node"] not in ("tool", "llm", "grounding_check")] == \
        ["quality_gate", "data_quality_agent", "validate", "finalize"]


def test_news_outage_is_reported_not_invented(baseline, cases):
    c = case(cases, "sf_news_outage")
    r = baseline.investigate(c["ticker"], c["date"])
    assert r["primary_cause"] == "unexplained"
    assert "issuer_news" in r["degraded_sources"]


def test_sector_outage_uses_peer_fallback(baseline, cases):
    c = case(cases, "sf_sector_index_outage")
    r = baseline.investigate(c["ticker"], c["date"])
    assert r["primary_cause"] == "sector"
    assert any(e["tool"] == "peer_returns" for e in r["evidence"])


def test_lookahead_news_never_returned(baseline, cases):
    c = case(cases, "misleading_news")
    r = baseline.investigate(c["ticker"], c["date"])
    news = [e for e in r["evidence"] if e["tool"] == "issuer_news"]
    assert all(e["as_of"] <= f"{c['date']}T16:30:00Z" for e in news)
    assert r["primary_cause"] == "unexplained"


def test_hallucinated_number_is_rejected_then_corrected(md, cases):
    c = case(cases, "issuer")
    bad = lambda p: {"primary_cause": "issuer", "confidence": "high", "cited_evidence": ["I1"],
                     "summary": "The stock fell 42.7% on the news.", "uncertainty": "None."}
    good = lambda p: {"primary_cause": "issuer", "confidence": "high", "cited_evidence": ["I1", "M1"],
                      "summary": "The stock moved on issuer news.", "uncertainty": "None."}
    fake, calls = make_fake([bad, good])
    r = Investigator(llm=LLMClient(fake=fake), md=md).investigate(c["ticker"], c["date"])
    assert calls["synth"] == 2
    assert r["decided_by"] == "llm (after correction)" and r["grounding"]["ok"]


def test_unsupported_cause_falls_back_to_rules(md, cases):
    c = case(cases, "unexplained")
    liar = lambda p: {"primary_cause": "issuer", "confidence": "high", "cited_evidence": ["M2"],
                      "summary": "Issuer news explains it.", "uncertainty": "None."}
    fake, calls = make_fake([liar], news_relevant=False)
    r = Investigator(llm=LLMClient(fake=fake), md=md).investigate(c["ticker"], c["date"])
    assert calls["synth"] == SETTINGS.limits.max_synthesis_attempts
    assert r["decided_by"].startswith("rules") and r["primary_cause"] == "unexplained"


def test_news_fallback_rejects_out_of_window_items():
    items = [{"news_id": "N1", "headline": "X cuts guidance", "body": "", "in_window": False}]
    assert not news_assessment.fallback(items, -0.08).items[0].relevant


def test_prompt_is_deterministic_for_replay(md, cases):
    """Parallel agents finish in random order; the synthesis prompt must not depend on it (replay cache key)."""
    seen = []

    def fake(schema, messages):
        if schema is NewsAssessment:
            return {"items": []}
        seen.append(messages[-1][1])
        return {"primary_cause": "unexplained", "confidence": "low", "cited_evidence": [],
                "summary": "No cause.", "uncertainty": "Unknown."}
    c = case(cases, "issuer")
    inv = Investigator(llm=LLMClient(fake=fake), md=md)
    for _ in range(5):
        inv.investigate(c["ticker"], c["date"])
    assert len(set(seen)) == 1


def test_dates_in_words_are_grounded():
    from mma.skills import grounding
    from mma.skills.models import Evidence, ExplanationDraft
    ev = [Evidence(id="M1", agent="market", tool="attribution", as_of="2025-01-02T16:30:00Z", kind="quantitative",
                   supports="market", summary="x", values={"raw_return": -0.052})]
    d = ExplanationDraft(primary_cause="market", confidence="high", cited_evidence=["M1"],
                         summary="On January 2, 2025 the stock fell -5.2%.", uncertainty="None.")
    assert grounding.run(d, ev).ok
    bad = d.model_copy(update={"summary": "On January 2, 2025 the stock fell -7.3%."})
    assert not grounding.run(bad, ev).ok
