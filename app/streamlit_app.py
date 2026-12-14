"""Streamlit demo: daily report, human review, execution trace, evaluation.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from mma.config import DATA_DIR, SETTINGS
from mma.data import db
from mma.detection.anomaly import scan_day
from mma.detection.market_data import MarketData
from mma.llm import LLMClient
from mma.runner import Investigator

st.set_page_config(page_title="Market Movement Investigation", page_icon="📉", layout="wide")

# ---------------------------------------------------------------- constants
DEMO_DATES = {
    "2026-01-22": "Market sell-off + issuer news",
    "2026-01-15": "News source outage",
    "2025-12-11": "Data fault (decimal shift)",
    "2026-03-05": "Keyword trap",
    "2025-09-25": "Subtle issuer news",
}
CAUSES = ["market", "sector", "issuer", "data_quality", "unexplained"]
CAUSE_STYLE = {  # label, colour
    "market": ("Market", "#6C8CFF"),
    "sector": ("Sector", "#A78BFA"),
    "issuer": ("Issuer", "#F5A524"),
    "data_quality": ("Data quality", "#F25F5C"),
    "unexplained": ("Unexplained", "#8B95A7"),
}
MODES = {"replay": "Replay (offline)", "live": "Live Gemini", "off": "Rules only"}
REVIEW_DIR = SETTINGS.output_dir / "reviews"

st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; max-width: 1400px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .hero {padding: 1.1rem 1.4rem; border-radius: 14px; margin-bottom: 1.2rem;
         background: linear-gradient(120deg, rgba(108,140,255,.18), rgba(167,139,250,.08) 60%, transparent);
         border: 1px solid rgba(255,255,255,.08);}
  .hero h1 {font-size: 1.7rem; margin: 0;}
  .hero p {margin: .25rem 0 0; opacity: .75;}
  .badge {display:inline-block; padding: .12rem .6rem; border-radius: 999px; font-size: .78rem;
          font-weight: 600; border: 1px solid currentColor; margin-right: .35rem; white-space: nowrap;}
  .card {border: 1px solid rgba(255,255,255,.09); border-radius: 14px; padding: 1rem 1.2rem .6rem;
         background: rgba(255,255,255,.025); margin-bottom: .4rem;}
  .card-head {display:flex; align-items:baseline; gap:.8rem; flex-wrap:wrap;}
  .ticker {font-size: 1.35rem; font-weight: 700;}
  .name {opacity:.65;}
  .ret-neg {color:#F25F5C; font-weight:700; font-size:1.2rem;}
  .ret-pos {color:#3DD68C; font-weight:700; font-size:1.2rem;}
  .muted {opacity:.65; font-size:.85rem;}
  .summary {font-size: 1.02rem; line-height: 1.55; margin:.6rem 0 .3rem;}
  div[data-testid="stMetric"] {border:1px solid rgba(255,255,255,.08); border-radius:12px; padding:.7rem 1rem;
                                background: rgba(255,255,255,.02);}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
@st.cache_resource
def market_data() -> MarketData:
    return MarketData(db.connect(SETTINGS.db_path))


@st.cache_resource
def investigator(mode: str) -> Investigator:
    s = replace(SETTINGS, llm=replace(SETTINGS.llm, mode=mode))
    return Investigator(s, llm=LLMClient(s.llm), md=market_data())


def pct(x):
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def badge(cause: str | None, suffix: str = "") -> str:
    label, color = CAUSE_STYLE.get(cause or "unexplained", (cause, "#8B95A7"))
    return f'<span class="badge" style="color:{color}">{escape(label)}{escape(suffix)}</span>'


def chip(text: str, color: str = "#8B95A7") -> str:
    return f'<span class="badge" style="color:{color}">{escape(text)}</span>'


def load_reviews(date: str) -> dict:
    p = REVIEW_DIR / f"{date}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_review(date: str, ticker: str, review: dict):
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    data = load_reviews(date)
    data[ticker] = review
    (REVIEW_DIR / f"{date}.json").write_text(json.dumps(data, indent=1))


def decomposition_chart(r: dict) -> alt.Chart:
    m1 = next((e["values"] for e in r["evidence"] if e["id"] == "M1"), {})
    parts = [("Market", m1.get("market_contribution")), ("Sector", m1.get("sector_contribution")),
             ("Abnormal", r.get("abnormal_return")), ("Total move", r.get("raw_return"))]
    df = pd.DataFrame([{"part": p, "value": v} for p, v in parts if v is not None])
    colors = alt.Scale(domain=["Market", "Sector", "Abnormal", "Total move"],
                       range=[CAUSE_STYLE["market"][1], CAUSE_STYLE["sector"][1], CAUSE_STYLE["issuer"][1], "#CBD5E1"])
    return (alt.Chart(df).mark_bar(cornerRadius=4, height=18)
            .encode(y=alt.Y("part:N", sort=None, title=None),
                    x=alt.X("value:Q", axis=alt.Axis(format="%", tickCount=6), title=None),
                    color=alt.Color("part:N", scale=colors, legend=None),
                    tooltip=[alt.Tooltip("part:N"), alt.Tooltip("value:Q", format="+.2%")])
            .properties(height=150))


def graph_path(trace: list[dict]) -> str:
    """Graphviz view of the LangGraph workflow, with the nodes actually executed highlighted."""
    ran = {t["node"] for t in trace}
    nodes = ["quality_gate", "data_quality_agent", "market_agent", "sector_agent", "issuer_agent",
             "synthesize", "validate", "fallback_rules", "finalize"]
    edges = [("quality_gate", "data_quality_agent"), ("quality_gate", "market_agent"),
             ("quality_gate", "sector_agent"), ("quality_gate", "issuer_agent"),
             ("market_agent", "synthesize"), ("sector_agent", "synthesize"), ("issuer_agent", "synthesize"),
             ("data_quality_agent", "validate"), ("synthesize", "validate"), ("validate", "synthesize"),
             ("validate", "fallback_rules"), ("validate", "finalize"), ("fallback_rules", "finalize")]
    lines = ['digraph G { rankdir=LR; bgcolor="transparent";',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#475569", '
             'fillcolor="#1E293B", fontcolor="#94A3B8"]; edge [color="#475569"];']
    for n in nodes:
        if n in ran:
            lines.append(f'{n} [fillcolor="#6C8CFF", fontcolor="white", color="#6C8CFF"];')
        else:
            lines.append(f"{n};")
    lines += [f"{a} -> {b};" for a, b in edges] + ["}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- sidebar
md = market_data()
with st.sidebar:
    st.markdown("### 📉 Market Movement\n**Investigation Agents**")
    st.caption("Fictional equity portfolio. Detection is quantitative; the LLM only explains, "
               "and every number it cites must come from a tool.")
    st.divider()
    pick = st.radio("Demo scenario", list(DEMO_DATES), format_func=lambda d: f"{DEMO_DATES[d]}  ·  {d}")
    with st.expander("Another trading day"):
        custom = st.text_input("Date (YYYY-MM-DD)", "", placeholder="2025-10-02")
    date = custom.strip() or pick
    st.divider()
    mode = st.segmented_control("LLM mode", list(MODES), format_func=MODES.get, default="live") or "live"
    st.caption({"replay": "Recorded Gemini answers, no key or network needed.",
                "live": "Calls Gemini (needs GOOGLE_API_KEY in .env) and records the answers.",
                "off": "Deterministic rules only: the baseline of the evaluation."}[mode])

if date not in md._pos:
    st.error(f"{date} is not a trading day of the snapshot.")
    st.stop()

st.markdown(f"""<div class="hero"><h1>Daily investigation · {date}</h1>
<p>Why did the portfolio move? Market, sector, issuer news, or bad data?</p></div>""", unsafe_allow_html=True)

tab_report, tab_trace, tab_eval = st.tabs(["🗂️  Daily report", "🧭  Execution trace", "📊  Evaluation"])

# ---------------------------------------------------------------- daily report
with tab_report:
    flagged = scan_day(md, date)
    mkt = float(md.index_returns.at[date, "MKT"])
    pnl = sum(a.pnl_impact or 0 for a in flagged)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Holdings in portfolio", len(md.positions))
    c2.metric("Flagged today", len(flagged))
    c3.metric("Market index", pct(mkt))
    c4.metric("P&L impact of flagged", f"{pnl:,.0f} €".replace(",", " "))

    st.markdown("#### Flagged by the quantitative layer")
    table = pd.DataFrame([{
        "Ticker": a.ticker, "Name": a.name, "Sector": a.sector.title(), "Return": a.raw_return,
        "Market part": a.market_contribution, "Sector part": a.sector_contribution, "Abnormal": a.abnormal_return,
        "z abnormal": a.z_abnormal, "Data check": {"pass": "✅ pass", "fail": "⚠️ fail", "degraded": "🟡 degraded"}[
            a.quality.status], "P&L impact (€)": a.pnl_impact} for a in flagged])
    pct_col = lambda label: st.column_config.NumberColumn(label, format="percent")
    st.dataframe(table, hide_index=True, use_container_width=True, column_config={
        "Return": pct_col("Return"), "Market part": pct_col("Market part"), "Sector part": pct_col("Sector part"),
        "Abnormal": pct_col("Abnormal"), "z abnormal": st.column_config.NumberColumn("z abnormal", format="%.1f"),
        "P&L impact (€)": st.column_config.NumberColumn("P&L impact (€)", format="%.0f")})

    key = f"day::{date}::{mode}"
    run = st.button(f"▶  Run the agents ({MODES[mode]})", type="primary", disabled=not flagged)
    if run:
        with st.status("Agents at work…", expanded=False) as status:
            st.session_state[key] = investigator(mode).run_day(date)
            status.update(label="Investigation complete", state="complete")
    day = st.session_state.get(key)

    if day:
        t = day["totals"]
        st.markdown("#### Investigation report")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Investigated", day["n_investigated"])
        k2.metric("LLM calls", t["llm_calls"])
        k3.metric("Cost (paid-tier equiv.)", f"${t['cost_usd']:.4f}")
        k4.metric("Total latency", f"{t['latency_ms'] / 1000:.1f} s")
        reviews = load_reviews(date)

        for r in day["reports"]:
            rv = reviews.get(r["ticker"], {"status": "pending"})
            review_chip = {"approved": chip("✓ Approved", "#3DD68C"), "corrected": chip("✎ Corrected", "#F5A524"),
                           "rejected": chip("✕ Rejected", "#F25F5C")}.get(rv["status"], chip("Pending review"))
            secondary = r.get("secondary_cause")
            ret_cls = "ret-neg" if (r["raw_return"] or 0) < 0 else "ret-pos"
            g = r["grounding"] or {}
            chips = [badge(r["primary_cause"]),
                     badge(secondary, " (secondary)") if secondary not in (None, "none") else "",
                     chip(f"confidence: {r['confidence']}"),
                     chip("grounding ✓", "#3DD68C") if g.get("ok") else chip("grounding ✕", "#F25F5C"),
                     *[chip(f"⚠ {s} down", "#F5A524") for s in r["degraded_sources"]], review_chip]
            # one single line of HTML: indented lines would be rendered as a Markdown code block
            html = (f'<div class="card"><div class="card-head"><span class="ticker">{escape(r["ticker"])}</span>'
                    f'<span class="name">{escape(r["name"])} · {escape(r["sector"].title())}</span>'
                    f'<span class="{ret_cls}">{pct(r["raw_return"])}</span></div>'
                    f'<div style="margin-top:.5rem">{"".join(chips)}</div>'
                    f'<div class="summary">{escape(r["summary"] or "")}</div>'
                    f'<div class="muted">Uncertainty: {escape(r["uncertainty"] or "")} · decided by '
                    f'{escape(r["decided_by"] or "")}</div></div>')
            st.markdown(html, unsafe_allow_html=True)
            t_chart, t_ev, t_rev = st.tabs(["Decomposition", f"Evidence ({len(r['evidence'])})", "Human review"])
            with t_chart:
                st.altair_chart(decomposition_chart(r), use_container_width=True)
            with t_ev:
                ev = pd.DataFrame([{"Cited": "★" if e["id"] in r["cited_evidence"] else "", "Id": e["id"],
                                    "Tool": e["tool"], "As of": e["as_of"], "Supports": e["supports"],
                                    "Content": e["summary"]} for e in r["evidence"]])
                st.dataframe(ev, hide_index=True, use_container_width=True,
                             column_config={"Content": st.column_config.TextColumn(width="large")})
            with t_rev:
                with st.form(f"review-{date}-{r['ticker']}", border=False):
                    a, b = st.columns(2)
                    status = a.segmented_control("Decision", ["approved", "corrected", "rejected"],
                                                 default=rv["status"] if rv["status"] != "pending" else "approved",
                                                 format_func=str.title)
                    cause = b.selectbox("Final cause", CAUSES, format_func=lambda c: CAUSE_STYLE[c][0],
                                        index=CAUSES.index(rv.get("cause", r["primary_cause"])))
                    note = st.text_area("Comment", rv.get("note", ""), height=80)
                    reviewer = st.text_input("Reviewer", rv.get("reviewer", ""))
                    if st.form_submit_button("Save review", type="primary"):
                        save_review(date, r["ticker"], {
                            "status": status or "approved", "cause": cause, "model_cause": r["primary_cause"],
                            "note": note, "reviewer": reviewer,
                            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
                        st.toast(f"Review saved for {r['ticker']}", icon="✅")
                        st.rerun()
            st.write("")
        if day["not_investigated"]:
            st.info("Not investigated (daily cap): " + ", ".join(day["not_investigated"]))
        st.download_button("⬇  Download the daily report (JSON)", json.dumps(day, indent=1, default=str),
                           file_name=f"report_{date}.json")
    elif flagged:
        st.info("Press **Run the agents** to investigate the flagged holdings.")
    else:
        st.success("Nothing unusual today: no holding was flagged.")

# ---------------------------------------------------------------- trace
with tab_trace:
    day = st.session_state.get(f"day::{date}::{mode}")
    if not day:
        st.info("Run the agents first (Daily report tab).")
    else:
        tk = st.selectbox("Investigation", [r["ticker"] for r in day["reports"]])
        r = next(x for x in day["reports"] if x["ticker"] == tk)
        m = r["metrics"]
        a, b, c, d, e = st.columns(5)
        a.metric("Tool calls", m["tool_calls"])
        b.metric("LLM calls", m["llm_calls"])
        c.metric("Tokens in / out", f"{m['input_tokens']} / {m['output_tokens']}")
        d.metric("Cost", f"${m['cost_usd']:.5f}")
        e.metric("Latency", f"{m['latency_ms'] / 1000:.1f} s")
        st.markdown("##### Path through the LangGraph workflow")
        st.graphviz_chart(graph_path(r["trace"]), use_container_width=True)
        st.markdown("##### Step by step")
        rows = []
        for t in r["trace"]:
            if t["node"] == "tool":
                kind, what = "🔧 tool", t["tool"]
            elif t["node"] == "llm":
                kind, what = "🤖 llm", t.get("skill", "")
            elif t["node"] == "grounding_check":
                kind, what = "🛡️ check", "grounding"
            else:
                kind, what = "◻ node", t["node"]
            status = "error" if t.get("error") else ("rejected" if t.get("ok") is False else "ok")
            rows.append({"Type": kind, "Step": what, "Status": status, "Latency (ms)": t.get("latency_ms"),
                         "Tokens": f"{t.get('input_tokens', '')}/{t.get('output_tokens', '')}" if t["node"] == "llm" else "",
                         "Details": t.get("error") or "; ".join(t.get("problems", []) or [])})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                     column_config={"Details": st.column_config.TextColumn(width="large")})
        st.download_button("⬇  Export this trace (JSON)", json.dumps(r, indent=1, default=str),
                           file_name=f"trace_{date}_{tk}.json")

# ---------------------------------------------------------------- evaluation
with tab_eval:
    files = sorted((SETTINGS.output_dir / "eval").glob("*_metrics.json"))
    ms = {f"{m['mode']}/{m['split']}": m for m in (json.loads(f.read_text()) for f in files)}
    split = st.segmented_control("Split", ["test", "dev"], default="test") or "test"
    base, llm = ms.get(f"off/{split}"), ms.get(f"live/{split}") or ms.get(f"replay/{split}")
    if not (base and llm):
        st.info(f"Run `python scripts/evaluate.py --mode off --split {split}` and "
                f"`--mode live --split {split}` to fill this tab.")
    else:
        st.markdown(f"#### Rule baseline vs Gemini · {split} split ({llm['n_cases']} cases)")
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{llm['accuracy']:.0%}", f"{(llm['accuracy'] - base['accuracy']) * 100:+.1f} pts vs rules")
        b.metric("Macro-F1", f"{llm['macro_f1']:.2f}", f"{llm['macro_f1'] - base['macro_f1']:+.2f}")
        c.metric("Wrong cause asserted", f"{llm['false_cause_rate']:.0%}",
                 f"{(llm['false_cause_rate'] - base['false_cause_rate']) * 100:+.1f} pts", delta_color="inverse")
        d.metric("Cost of the run", f"${llm['cost_usd_total']:.3f}", f"median {llm['latency_ms_median'] / 1000:.1f} s / case",
                 delta_color="off")
        cats = sorted(set(base["per_category_accuracy"]) | set(llm["per_category_accuracy"]))
        df = pd.DataFrame([{"scenario": c, "system": s, "accuracy": m["per_category_accuracy"].get(c)}
                           for c in cats for s, m in (("Rules", base), ("Gemini", llm))])
        chart = (alt.Chart(df).mark_bar(cornerRadius=3)
                 .encode(y=alt.Y("scenario:N", title=None), x=alt.X("accuracy:Q", axis=alt.Axis(format="%", tickCount=5),
                                                                     scale=alt.Scale(domain=[0, 1]), title=None),
                         yOffset="system:N",
                         color=alt.Color("system:N", scale=alt.Scale(domain=["Rules", "Gemini"],
                                                                     range=["#8B95A7", "#6C8CFF"]),
                                         legend=alt.Legend(orient="top", title=None)),
                         tooltip=["scenario", "system", alt.Tooltip("accuracy:Q", format=".0%")])
                 .properties(height=32 * len(cats)))
        st.markdown("##### Accuracy per scenario")
        st.altair_chart(chart, use_container_width=True)
        keys = ["accuracy", "macro_f1", "false_cause_rate", "grounding_pass_rate", "first_draft_pass_rate",
                "degraded_reported_rate", "latency_ms_median", "llm_calls_total", "cost_usd_total"]
        with st.expander("All metrics"):
            st.dataframe(pd.DataFrame({"Rules": {k: base.get(k) for k in keys},
                                       "Gemini": {k: llm.get(k) for k in keys}}), use_container_width=True)
        n_cases = len(json.loads((DATA_DIR / "eval" / "cases.json").read_text()))
        st.caption(f"{n_cases} annotated cases, stratified dev/test split. Prompts tuned on dev, results reported on test.")
