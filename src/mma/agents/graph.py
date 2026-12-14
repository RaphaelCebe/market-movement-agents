"""LangGraph workflow: one investigation = one flagged holding on one day.

    START -> quality_gate --(price is wrong)--------------------------> data_quality_agent -> finalize
                         \\--(price is valid)--> market_agent ----\\
                                               sector_agent ------+--> synthesize -> validate --ok--> finalize -> END
                                               issuer_agent (*) --/        ^             |
                                                                          \\--- retry ----/ (max 2 drafts, then rules)
    (*) only if |z_abnormal| >= 2 or the abnormal return is unknown (cost control).
Agents run in parallel (same super-step) and write to a shared state; list fields are merged with reducers.
"""
from __future__ import annotations

import operator
import re
import time
from functools import wraps
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from mma.config import SETTINGS
from mma.llm import LLMClient
from mma.skills import attribution, explanation, grounding, news_assessment
from mma.skills.models import Evidence, ExplanationDraft
from mma.tools.market_tools import SourceUnavailable


def _merge_usage(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = out.get(k, 0) + v
    return out


class InvestigationState(TypedDict, total=False):
    date: str
    ticker: str
    anomaly: dict                                     # output of the detection layer
    route: str
    evidence: Annotated[list[Evidence], operator.add]
    peers: dict
    trace: Annotated[list[dict], operator.add]        # inspectable, exportable execution trace
    errors: Annotated[list[str], operator.add]
    tool_calls: Annotated[int, operator.add]
    usage: Annotated[dict, _merge_usage]              # LLM calls, tokens, cost, latency
    draft: dict
    decided_by: str
    attempts: int
    feedback: list[str]
    grounding: dict


class BudgetExceeded(RuntimeError):
    pass


_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _news_numbers(text: str) -> dict[str, float]:
    return {f"n{i}": float(x) for i, x in enumerate(_NUM.findall(text))}


def build_graph(tools: dict, llm: LLMClient, settings=SETTINGS):
    lim = settings.limits

    def traced(name: str):
        def deco(fn):
            @wraps(fn)
            def inner(state: InvestigationState) -> dict:
                t0 = time.perf_counter()
                try:
                    out = fn(state) or {}
                    status, err = "ok", None
                except BudgetExceeded as exc:
                    out, status, err = {"errors": [f"{name}: {exc}"]}, "budget_exceeded", str(exc)
                ev = out.get("evidence", [])
                out.setdefault("trace", []).insert(0, {
                    "node": name, "status": status, "error": err,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "evidence": [e.id for e in ev], "ts": time.time()})
                return out
            return inner
        return deco

    def call(state: InvestigationState, local: dict, name: str, **args) -> Any:
        """Run one tool with validation, budget, timing; failures are returned as data."""
        if state.get("tool_calls", 0) + local["n"] >= lim.max_tool_calls:
            raise BudgetExceeded(f"tool budget of {lim.max_tool_calls} calls reached")
        local["n"] += 1
        t0 = time.perf_counter()
        try:
            res, err = tools[name].invoke(args), None
        except SourceUnavailable as exc:
            res, err = None, f"SOURCE_UNAVAILABLE {exc}"
        except Exception as exc:  # validation error or bug: recorded, never fatal
            res, err = None, f"{type(exc).__name__}: {exc}"
        local["trace"].append({"node": "tool", "tool": name, "args": args, "error": err,
                               "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "result": res})
        return res, err

    def ctx():
        return {"n": 0, "trace": []}

    # ---------------- nodes ----------------
    @traced("quality_gate")
    def quality_gate(s):
        loc = ctx()
        q, err = call(s, loc, "price_quality", ticker=s["ticker"], date=s["date"])
        quotes, _ = call(s, loc, "vendor_quotes", ticker=s["ticker"], date=s["date"])
        ev = []
        if q and q["status"] == "fail":
            for k, issue in enumerate(i for i in q["issues"] if i["severity"] == "critical"):
                vals = {kk: float(v) for kk, v in issue["evidence"].items() if isinstance(v, (int, float))}
                ev.append(Evidence(id=f"Q{k+1}", agent="quality", tool="price_quality", as_of=s["date"],
                                   kind="quality", supports="data_quality", summary=f"{issue['code']}: {issue['detail']}",
                                   values=vals))
        if quotes:
            ev.append(Evidence(id=f"Q{len(ev)+1}", agent="quality", tool="vendor_quotes", as_of=s["date"],
                               kind="quantitative", summary="Closes from the primary and reference vendors.",
                               values={k: v for k, v in quotes.items() if isinstance(v, float)}))
        route = "data_quality" if (q is None or q["status"] == "fail") else "explain"
        return {"evidence": ev, "route": route, "tool_calls": loc["n"], "trace": loc["trace"],
                "errors": [err] if err else []}

    @traced("data_quality_agent")
    def data_quality_agent(s):
        # No LLM: a wrong price must be corrected, not explained (also saves cost).
        draft = explanation.rules(s["anomaly"], [], s.get("evidence", []))
        return {"draft": draft.model_dump(), "decided_by": "rules (data quality)"}

    @traced("market_agent")
    def market_agent(s):
        loc, ev, errs = ctx(), [], []
        attr, e1 = call(s, loc, "attribution", ticker=s["ticker"], date=s["date"])
        mkt, e2 = call(s, loc, "market_index", date=s["date"])
        news, e3 = call(s, loc, "macro_news", date=s["date"])
        if attr:
            share = attr["market_contribution"] / attr["raw_return"] if attr.get("market_contribution") is not None else 0
            vals = {k: float(v) for k, v in attr.items() if isinstance(v, (int, float)) and v is not None}
            vals["market_share_of_move"] = share
            r0 = attr.get("raw_return") or 0
            if r0 and attr.get("sector_contribution") is not None:
                vals["sector_share_of_move"] = attr["sector_contribution"] / r0
            if r0 and attr.get("abnormal_return") is not None:
                vals["abnormal_share_of_move"] = attr["abnormal_return"] / r0
            ev.append(Evidence(id="M1", agent="market", tool="attribution", as_of=attr["as_of"], kind="quantitative",
                               supports="market" if share >= 0.3 else "none",
                               summary="Factor decomposition of the stock return (market, sector, abnormal).", values=vals))
        if mkt:
            ev.append(Evidence(id="M2", agent="market", tool="market_index", as_of=mkt["as_of"], kind="quantitative",
                               supports="market" if abs(mkt["market_z"]) >= 3 else "none",
                               summary="Market index return, z-score and breadth.",
                               values={k: float(v) for k, v in mkt.items() if isinstance(v, (int, float))}))
        for k, it in enumerate((news or {}).get("items", [])):
            ev.append(Evidence(id=f"M{3+k}", agent="market", tool="macro_news", as_of=it["published_at"], kind="news",
                               supports="market", summary=f"{it['headline']} - {it['body']}",
                               values=_news_numbers(it["headline"] + " " + it["body"])))
        for name, e in (("macro_news", e3), ("market_index", e2), ("attribution", e1)):
            if e:
                errs.append(e)
                ev.append(Evidence(id=f"M{90+len(errs)}", agent="market", tool=name, as_of=s["date"], kind="error",
                                   summary=e))
        return {"evidence": ev, "tool_calls": loc["n"], "trace": loc["trace"], "errors": errs}

    @traced("sector_agent")
    def sector_agent(s):
        loc, ev, errs, peers = ctx(), [], [], {}
        sector = s["anomaly"]["sector"]
        idx, e1 = call(s, loc, "sector_index", sector=sector, date=s["date"])
        if idx:
            ev.append(Evidence(id="S1", agent="sector", tool="sector_index", as_of=idx["as_of"], kind="quantitative",
                               supports="sector" if abs(idx["sector_excess_z"]) >= 3 else "none",
                               summary=f"{sector} index return and excess over the market.",
                               values={k: float(v) for k, v in idx.items() if isinstance(v, (int, float))}))
        else:
            errs.append(e1)
            ev.append(Evidence(id="S9", agent="sector", tool="sector_index", as_of=s["date"], kind="error", summary=e1))
            peers, e2 = call(s, loc, "peer_returns", ticker=s["ticker"], date=s["date"])  # fallback
            if peers and peers.get("peer_mean_minus_market") is not None:
                r = s["anomaly"].get("raw_return") or 0
                share = peers["peer_mean_minus_market"] / r if r else 0
                vals = {f"peer_{t}": v for t, v in peers["peer_returns"].items()}
                vals |= {"peer_mean_return": peers["peer_mean_return"],
                         "peer_mean_minus_market": peers["peer_mean_minus_market"], "peer_share_of_move": share}
                ev.append(Evidence(id="S2", agent="sector", tool="peer_returns", as_of=peers["as_of"],
                                   kind="quantitative", supports="sector" if share >= 0.5 else "none",
                                   summary="Fallback: same-sector peer returns (reference vendor).", values=vals))
            elif e2:
                errs.append(e2)
        news, e3 = call(s, loc, "sector_news", sector=sector, date=s["date"])
        for k, it in enumerate((news or {}).get("items", [])):
            ev.append(Evidence(id=f"S{3+k}", agent="sector", tool="sector_news", as_of=it["published_at"], kind="news",
                               supports="sector", summary=f"{it['headline']} - {it['body']}",
                               values=_news_numbers(it["headline"] + " " + it["body"])))
        if e3:
            errs.append(e3)
            ev.append(Evidence(id="S8", agent="sector", tool="sector_news", as_of=s["date"], kind="error", summary=e3))
        return {"evidence": ev, "peers": peers or {}, "tool_calls": loc["n"], "trace": loc["trace"], "errors": errs}

    @traced("issuer_agent")
    def issuer_agent(s):
        loc, ev = ctx(), []
        a = s["anomaly"]
        news, err = call(s, loc, "issuer_news", ticker=s["ticker"], date=s["date"])
        if err:
            ev.append(Evidence(id="I9", agent="issuer", tool="issuer_news", as_of=s["date"], kind="error", summary=err))
            return {"evidence": ev, "tool_calls": loc["n"], "trace": loc["trace"], "errors": [err]}
        items = news["items"]
        assessment, res = news_assessment.run(llm, s["ticker"], a["name"], s["date"], a.get("raw_return") or 0, items)
        verdict = {x.news_id: x for x in assessment.items}
        for k, it in enumerate(items):
            v = verdict.get(it["news_id"])
            rel = bool(v and v.relevant and it["in_window"])
            tag = "" if it["in_window"] else " [published before the previous close: already priced]"
            ev.append(Evidence(id=f"I{k+1}", agent="issuer", tool="issuer_news", as_of=it["published_at"], kind="news",
                               supports="issuer" if rel else "none",
                               summary=f"{it['headline']} - {it['body']}{tag}"
                                       + (f" (assessment: {v.direction}, {v.materiality}; {v.reason})" if v else ""),
                               values=_news_numbers(it["headline"] + " " + it["body"])))
        out = {"evidence": ev, "tool_calls": loc["n"], "trace": loc["trace"]}
        if res is not None:
            out["usage"] = res.usage
            out["trace"].append({"node": "llm", "skill": news_assessment.NAME, "error": res.error, **res.usage})
            if res.error and llm.mode != "off":
                out["errors"] = [f"news_assessment: {res.error} -> keyword fallback"]
        return out

    @traced("synthesize")
    def synthesize(s):
        a = s["anomaly"]
        # parallel agents finish in a random order: sort so the prompt (and the replay cache key) is deterministic
        ev = sorted(s.get("evidence", []), key=lambda e: (e.id[0], int(e.id[1:])))
        hyps = attribution.run(next((e.values for e in ev if e.id == "M1"), a) | {
            "raw_return": a.get("raw_return")}, peers=s.get("peers"))
        attempts = s.get("attempts", 0) + 1
        llm_calls = s.get("usage", {}).get("calls", 0)
        if llm_calls >= lim.max_llm_calls:
            d = explanation.rules(a, hyps, ev)
            return {"draft": d.model_dump(), "decided_by": "rules (LLM budget reached)", "attempts": attempts}
        res = explanation.run(llm, a, hyps, ev, s.get("feedback"))
        out = {"usage": res.usage, "attempts": attempts,
               "trace": [{"node": "llm", "skill": explanation.NAME, "error": res.error, **res.usage}]}
        if res.parsed is None:
            d = explanation.rules(a, hyps, ev)
            who = "rules (baseline, LLM off)" if llm.mode == "off" else "rules (LLM failure)"
            out |= {"draft": d.model_dump(), "decided_by": who,
                    "errors": [] if llm.mode == "off" else [f"synthesis: {res.error}"]}
        else:
            out |= {"draft": res.parsed.model_dump(), "decided_by": "llm" if attempts == 1 else "llm (after correction)"}
        return out

    @traced("validate")
    def validate(s):
        g = grounding.run(ExplanationDraft(**s["draft"]), s.get("evidence", []))
        return {"grounding": g.model_dump(), "feedback": g.problems,
                "trace": [{"node": "grounding_check", "draft_by": s.get("decided_by"), "ok": g.ok,
                           "problems": g.problems}]}

    @traced("fallback_rules")
    def fallback_rules(s):
        a, ev = s["anomaly"], s.get("evidence", [])
        hyps = attribution.run(next((e.values for e in ev if e.id == "M1"), a), peers=s.get("peers"))
        d = explanation.rules(a, hyps, ev)
        g = grounding.run(d, ev)
        return {"draft": d.model_dump(), "decided_by": "rules (LLM draft rejected twice)", "grounding": g.model_dump()}

    @traced("finalize")
    def finalize(s):
        return {}

    # ---------------- routing ----------------
    def after_quality(s) -> list[str] | str:
        if s["route"] == "data_quality":
            return "data_quality_agent"
        z = s["anomaly"].get("z_abnormal")
        agents = ["market_agent", "sector_agent"]
        if z is None or abs(z) >= lim.issuer_route_z:
            agents.append("issuer_agent")
        return agents

    def after_validate(s) -> str:
        if s["grounding"]["ok"] or s.get("decided_by", "").startswith("rules"):
            return "finalize"
        return "synthesize" if s.get("attempts", 0) < lim.max_synthesis_attempts else "fallback_rules"

    g = StateGraph(InvestigationState)
    for name, fn in [("quality_gate", quality_gate), ("data_quality_agent", data_quality_agent),
                     ("market_agent", market_agent), ("sector_agent", sector_agent), ("issuer_agent", issuer_agent),
                     ("synthesize", synthesize), ("validate", validate), ("fallback_rules", fallback_rules),
                     ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "quality_gate")
    g.add_conditional_edges("quality_gate", after_quality,
                            ["data_quality_agent", "market_agent", "sector_agent", "issuer_agent"])
    g.add_edge("data_quality_agent", "validate")
    for agent in ("market_agent", "sector_agent", "issuer_agent"):
        g.add_edge(agent, "synthesize")
    g.add_edge("synthesize", "validate")
    g.add_conditional_edges("validate", after_validate, ["finalize", "synthesize", "fallback_rules"])
    g.add_edge("fallback_rules", "finalize")
    g.add_edge("finalize", END)
    return g.compile()
