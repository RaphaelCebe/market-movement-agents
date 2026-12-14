"""Deterministic generator of the fixed market/news snapshot and of the annotated evaluation cases.

Why synthetic data?
  * The true cause of every injected move is known, so the evaluation has a real ground truth.
  * Data faults and source outages can be injected on purpose (required by the project).
  * Fully reproducible (fixed seed) and free of licensing issues.

Return model (daily, per stock i in sector s):
    r_m            ~ N(mu, sigma_m)                 market factor
    r_sector_s     = beta_s * r_m + f_s             f_s ~ N(0, sigma_f)  (sector-specific factor)
    r_i            = b_i * r_sector_s + e_i         e_i ~ N(0, sigma_i)  (idiosyncratic noise)
Events are injected by shocking r_m (market), f_s (sector) or e_i (issuer).
Ground truth is written to data/eval/ and is NEVER stored in the snapshot DB (no leakage to the agents).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from mma.data import db
from mma.data.universe import ISSUERS, MARKET_INDEX, SECTORS

SEED = 42
N_DAYS = 420
START = "2025-01-02"
EVAL_START = 165          # events only after the estimation window is full
SLOT_SPACING = 5          # trading days between two event days (no overlap)
CLOSE = "16:30:00"        # market close, UTC

MACRO_NEWS = {
    -1: [("Central bank delivers surprise 75bp hike; equities slide across the board",
          "The central bank raised its policy rate by 75bp versus 25bp expected, citing persistent inflation."),
         ("Global PMI collapse triggers broad sell-off",
          "Manufacturing PMIs fell sharply in all major regions, reviving recession fears."),
         ("Sovereign downgrade rattles markets",
          "A major rating agency cut the sovereign rating by one notch; risk assets fell sharply.")],
    1: [("Inflation cools far more than expected; stocks rally",
         "Headline inflation came in well below consensus, boosting expectations of rate cuts."),
        ("Trade agreement signed, lifting global equities",
         "A broad trade agreement removes most tariffs announced last year.")],
}
SECTOR_NEWS = {
    "ENERGY": {-1: ("Crude oil plunges after surprise OPEC+ output increase", "Brent fell 9% intraday after producers announced higher quotas."),
               1: ("Oil jumps on supply disruption", "Brent rose 8% after a major pipeline outage.")},
    "BANKS": {-1: ("Regulator proposes higher capital buffers for lenders", "The proposal would raise CET1 requirements by 150bp for large banks."),
              1: ("Banks rally as regulator scraps windfall tax plan", "The government withdrew the proposed tax on net interest income.")},
    "TECH": {-1: ("New export restrictions on advanced chips hit tech names", "Licences will be required for most high-end semiconductor shipments."),
             1: ("Tech surges on blowout AI spending forecasts", "Hyperscalers raised capex guidance by 30% for next year.")},
    "HEALTH": {-1: ("Government announces drug price caps", "Prices of the 50 most reimbursed drugs will be capped from next year."),
               1: ("Healthcare rallies after reimbursement reform is abandoned", "The planned cut in reimbursement rates was dropped.")},
    "CONSUMER": {-1: ("Retail sales drop unexpectedly; consumer stocks slump", "Monthly retail sales fell 2.1% versus +0.3% expected."),
                 1: ("Consumer confidence hits 3-year high", "The confidence index rose 9 points, the biggest jump since 2022.")},
}
ISSUER_NEWS = {
    -1: [("{name} cuts full-year guidance", "{name} now expects revenue growth of 1-2% versus 6-8% previously."),
         ("{name} CEO resigns amid accounting review", "The board opened an independent review of revenue recognition."),
         ("{name} recalls flagship product", "A safety issue forces a recall affecting about 15% of annual sales."),
         ("{name} fined by competition authority", "The authority imposed a fine of EUR 450m for market abuse."),
         ("{name} misses quarterly earnings estimates", "EPS came in 18% below consensus on weaker margins.")],
    1: [("{name} receives takeover offer at a 25% premium", "A strategic buyer made an all-cash offer at a 25% premium."),
        ("{name} beats earnings and raises outlook", "EPS beat consensus by 14% and guidance was raised."),
        ("{name} wins major multi-year contract", "The contract is worth about a third of current annual revenue.")],
}
# Material news phrased WITHOUT the usual keywords (a keyword rule misses or misreads them).
SUBTLE_NEWS = {
    -1: [("{name} discloses that its largest customer will not renew its contract",
          "The customer accounted for roughly a fifth of group revenue; the contract ends in March."),
         ("Auditor declines to sign off on {name} annual accounts",
          "The auditor cited insufficient evidence on the valuation of receivables."),
         ("Regulator suspends the operating licence of {name}'s main plant",
          "Production at the site, about 40% of capacity, stops pending an inspection."),
         ("{name} loses patent lawsuit over its best-selling product",
          "Competitors can launch copies from next quarter.")],
    1: [("{name} obtains final regulatory approval for its lead product",
         "Commercial launch is expected within six months across Europe."),
        ("{name} confirms exclusive talks with a strategic buyer",
         "The board confirmed discussions on a possible all-cash acquisition of the company.")],
}
# Irrelevant news that CONTAINS trigger keywords (a keyword rule wrongly accepts them).
KEYWORD_TRAPS = [
    (-1, "{name} CEO cuts the ribbon at new Lyon training centre", "The centre will train 200 apprentices a year."),
    (-1, "{name} employees drop off 2 tonnes of food at local food bank", "The charity drive is held every winter."),
    (1, "{name} raises funds for a children's charity at annual gala", "Employees collected donations for a hospital."),
    (1, "{name} mascot wins regional design award", "The award recognises the new visual identity of the brand."),
]

BACKGROUND_NEWS = [
    ("{name} to present at investor conference", "Management will host meetings with investors next week."),
    ("{name} announces date of quarterly results", "Results will be published before the market opens."),
    ("{name} opens new office in Lyon", "The office will host about 80 employees."),
    ("{name} appoints new head of investor relations", "The appointment is effective next month."),
]


@dataclass
class Case:
    case_id: str
    date: str
    ticker: str
    expected_label: str             # market | sector | issuer | data_quality | unexplained
    category: str                   # scenario family, used for per-category metrics
    split: str = "dev"
    secondary_label: str | None = None
    expected_degraded: bool = False # True when a data source is down and the system must say so
    notes: str = ""


@dataclass
class Event:
    event_id: str
    category: str
    dates: list[str]                # all dates on which flags caused by this event are legitimate
    tickers: list[str]              # tickers legitimately affected ("*" = whole market)
    cases: list[Case] = field(default_factory=list)


# Number of event days per category -> 46 annotated cases in total
PLAN = [
    ("market", 4), ("sector", 5), ("issuer", 10), ("misleading_news", 3), ("unexplained", 3),
    ("dq_decimal_shift", 2), ("dq_fat_finger", 2), ("dq_stale", 1), ("dq_missing", 2),
    ("dq_split_unadjusted", 1), ("dq_duplicate", 1),
    ("sf_news_outage", 2), ("sf_sector_index_outage", 1), ("mixed_market_issuer", 2),
    # semantic cases where keyword rules fail and language understanding is needed (54 cases in total)
    ("issuer_subtle", 4), ("keyword_trap", 4),
]


def _ts(day: pd.Timestamp, hhmm: str) -> str:
    return f"{day.strftime('%Y-%m-%d')}T{hhmm}:00Z"


def build(db_path: Path, eval_dir: Path, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(START, periods=N_DAYS)
    T = len(days)
    tickers = [t for t, *_ in ISSUERS]
    sector_of = {t: s for t, _, s, _ in ISSUERS}
    name_of = {t: n for t, n, _, _ in ISSUERS}
    held = [t for t, _, _, h in ISSUERS if h]
    sec_codes = list(SECTORS)

    # ---------- 1. clean factor returns ----------
    r_m = rng.normal(0.0003, 0.009, T)
    f = {s: rng.normal(0.0, 0.006, T) for s in sec_codes}
    b = {t: rng.uniform(0.8, 1.25) for t in tickers}
    sig = {t: rng.uniform(0.008, 0.013) for t in tickers}
    e = {t: rng.normal(0.0, sig[t], T) for t in tickers}

    # ---------- 2. schedule events on distinct, well-separated days ----------
    slots = list(range(EVAL_START, T - 3, SLOT_SPACING))
    kinds = [k for k, n in PLAN for _ in range(n)]
    assert len(kinds) <= len(slots), "not enough slots"
    chosen = sorted(rng.choice(slots, size=len(kinds), replace=False))
    kinds = list(rng.permutation(kinds))
    schedule = list(zip(chosen, kinds))

    news: list[tuple] = []          # (published_at, source, scope, ticker, sector, headline, body)
    source_status: list[tuple] = []
    corporate_actions: list[tuple] = []
    events: list[Event] = []
    faults: list[tuple[str, int, str]] = []  # (kind, day index, ticker) applied after prices are built
    counters: dict[str, int] = {}

    def pick(seq):
        return seq[int(rng.integers(len(seq)))]

    for idx, kind in schedule:
        counters[kind] = counters.get(kind, 0) + 1
        eid = f"{kind}-{counters[kind]}"
        day = days[idx]
        d = day.strftime("%Y-%m-%d")
        sign = -1 if rng.random() < 0.7 else 1
        ev = Event(eid, kind, [d], [])

        if kind == "market":
            r_m[idx] = sign * rng.uniform(0.045, 0.06)
            h, body = pick(MACRO_NEWS[sign])
            news.append((_ts(day, "12:15"), "newswire", "macro", None, None, h, body))
            ev.tickers = ["*"]
        elif kind in ("sector", "sf_sector_index_outage"):
            s = pick(sec_codes)
            f[s][idx] = sign * rng.uniform(0.05, 0.07)
            h, body = SECTOR_NEWS[s][sign]
            news.append((_ts(day, "09:40"), "newswire", "sector", None, s, h, body))
            ev.tickers = [t for t in tickers if sector_of[t] == s]
            if kind == "sf_sector_index_outage":
                source_status.append((d, "sector_index", "down", "Index provider feed timeout"))
        elif kind == "mixed_market_issuer":
            r_m[idx] = -rng.uniform(0.03, 0.04)
            t = pick(held)
            e[t][idx] = -rng.uniform(0.08, 0.11)
            h, body = pick(MACRO_NEWS[-1])
            news.append((_ts(day, "13:05"), "newswire", "macro", None, None, h, body))
            h, body = pick(ISSUER_NEWS[-1])
            news.append((_ts(day, "07:30"), "newswire", "issuer", t, sector_of[t],
                         h.format(name=name_of[t]), body.format(name=name_of[t])))
            ev.tickers = ["*"]
            ev.cases.append(Case(f"C-{eid}", d, t, "issuer", kind, secondary_label="market",
                                 notes="Market fell too, but the stock fell far more on issuer news."))
        elif kind == "issuer_subtle":
            t = pick(held)
            h, body = pick(SUBTLE_NEWS[sign])
            e[t][idx] = sign * rng.uniform(0.07, 0.12)
            news.append((_ts(day, pick(["07:30", "11:20", "14:45"])), "newswire", "issuer", t, sector_of[t],
                         h.format(name=name_of[t]), body.format(name=name_of[t])))
            ev.tickers = [t]
            ev.cases.append(Case(f"C-{eid}", d, t, "issuer", kind, notes="Material news without usual keywords."))
        elif kind == "keyword_trap":
            t = pick(held)
            trap_sign, h, body = KEYWORD_TRAPS[(counters[kind] - 1) % len(KEYWORD_TRAPS)]
            e[t][idx] = trap_sign * rng.uniform(0.07, 0.12)
            news.append((_ts(day, "10:00"), "newswire", "issuer", t, sector_of[t],
                         h.format(name=name_of[t]), body.format(name=name_of[t])))
            ev.tickers = [t]
            ev.cases.append(Case(f"C-{eid}", d, t, "unexplained", kind,
                                 notes="Only an irrelevant news item that contains trigger keywords."))
        elif kind in ("issuer", "sf_news_outage", "misleading_news", "unexplained"):
            t = pick(held)
            e[t][idx] = sign * rng.uniform(0.07, 0.12)
            ev.tickers = [t]
            if kind in ("issuer", "sf_news_outage"):
                h, body = pick(ISSUER_NEWS[sign])
                hhmm = pick(["07:30", "11:20", "14:45"])
                news.append((_ts(day, hhmm), "newswire", "issuer", t, sector_of[t],
                             h.format(name=name_of[t]), body.format(name=name_of[t])))
                if kind == "issuer":
                    ev.cases.append(Case(f"C-{eid}", d, t, "issuer", kind))
                else:
                    source_status.append((d, "newswire", "down", "News API returned HTTP 503"))
                    ev.cases.append(Case(f"C-{eid}", d, t, "unexplained", kind, expected_degraded=True,
                                         notes="Issuer news exists but the news source is down: "
                                               "the system must not invent a cause."))
            elif kind == "misleading_news":
                # Stale news (already priced 6 days before) + a look-ahead article published the next morning.
                h, body = pick(ISSUER_NEWS[sign])
                news.append((_ts(days[idx - 6], "08:00"), "newswire", "issuer", t, sector_of[t],
                             h.format(name=name_of[t]), body.format(name=name_of[t])))
                news.append((_ts(days[idx + 1], "07:00"), "newswire", "issuer", t, sector_of[t],
                             f"{name_of[t]} shares moved sharply yesterday; analysts puzzled",
                             "No company statement was released. Analysts cite possible rumours."))
                ev.cases.append(Case(f"C-{eid}", d, t, "unexplained", kind,
                                     notes="Only stale news (t-6) and a look-ahead article (t+1): no valid cause."))
            else:
                h, body = pick(BACKGROUND_NEWS)
                news.append((_ts(day, "10:00"), "newswire", "issuer", t, sector_of[t],
                             h.format(name=name_of[t]), body.format(name=name_of[t])))
                ev.cases.append(Case(f"C-{eid}", d, t, "unexplained", kind,
                                     notes="Large idiosyncratic move, only an irrelevant news item."))
        elif kind.startswith("dq_"):
            t = pick(held)
            ev.tickers = [t]
            faults.append((kind, idx, t))
            if kind in ("dq_decimal_shift", "dq_fat_finger", "dq_missing"):
                ev.dates.append(days[idx + 1].strftime("%Y-%m-%d"))  # the next-day revert is also flagged
            if kind == "dq_stale":
                ev.dates = [days[i].strftime("%Y-%m-%d") for i in range(idx - 4, idx + 1)]
            ev.cases.append(Case(f"C-{eid}", d, t, "data_quality", kind))
        events.append(ev)

    # ---------- 3. build clean prices ----------
    r_sec = {s: SECTORS[s]["beta"] * r_m + f[s] for s in sec_codes}
    r = {t: b[t] * r_sec[sector_of[t]] + e[t] for t in tickers}
    start_px = {t: round(float(rng.uniform(20, 150)), 2) for t in tickers}
    px = {t: start_px[t] * np.cumprod(1 + r[t]) for t in tickers}
    vol = {t: (rng.lognormal(13, 0.3, T)).astype(int) for t in tickers}
    for i, kind in schedule:
        for t in tickers:
            vol[t][i] = int(vol[t][i] * (3 if abs(r[t][i]) > 0.03 else 1))

    # cases for market / sector events: holdings with the largest absolute move that day
    for ev, (idx, kind) in zip(events, schedule):
        if kind == "market":
            ranked = sorted(held, key=lambda t: -abs(r[t][idx]))[:2]
            for j, t in enumerate(ranked):
                ev.cases.append(Case(f"C-{ev.event_id}-{j+1}", ev.dates[0], t, "market", kind))
        elif kind in ("sector", "sf_sector_index_outage"):
            cand = [t for t in held if t in ev.tickers]
            # sector events 1-3 -> 2 annotated holdings each, events 4-5 and the outage -> 1 (8 sector cases)
            n = 2 if kind == "sector" and int(ev.event_id.rsplit("-", 1)[1]) <= 3 else 1
            ranked = sorted(cand, key=lambda t: -abs(r[t][idx]))[:n]
            for j, t in enumerate(ranked):
                ev.cases.append(Case(f"C-{ev.event_id}-{j+1}", ev.dates[0], t, "sector", kind,
                                     expected_degraded=kind == "sf_sector_index_outage",
                                     notes="Sector index down: must fall back on peer stocks."
                                     if kind == "sf_sector_index_outage" else ""))

    # ---------- 4. vendor feeds (vendor_a = primary, vendor_b = reference) + faults ----------
    rows_a = {t: [[days[i].strftime("%Y-%m-%d"), round(float(px[t][i]), 2), int(vol[t][i])] for i in range(T)]
              for t in tickers}
    rows_b = {t: [list(x) for x in rows_a[t]] for t in tickers}
    extra_rows: list[tuple] = []
    for kind, idx, t in faults:
        if kind == "dq_decimal_shift":
            rows_a[t][idx][1] = round(rows_a[t][idx][1] / 10, 2)
        elif kind == "dq_fat_finger":
            rows_a[t][idx][1] = round(rows_a[t][idx][1] * (1 + pick([-1, 1]) * rng.uniform(0.07, 0.10)), 2)
        elif kind == "dq_stale":
            for i in range(idx - 4, idx):
                rows_a[t][i][1] = rows_a[t][idx - 5][1]
                rows_a[t][i][2] = 0
        elif kind == "dq_missing":
            rows_a[t][idx][1] = None  # row removed below
        elif kind == "dq_split_unadjusted":
            corporate_actions.append((t, days[idx].strftime("%Y-%m-%d"), "split", 2.0))
            for rows in (rows_a[t], rows_b[t]):  # both vendors publish raw (unadjusted) prices
                for i in range(idx, T):
                    rows[i][1] = round(rows[i][1] / 2, 2)
        elif kind == "dq_duplicate":
            extra_rows.append((rows_a[t][idx][0], t, "vendor_a", round(rows_a[t][idx][1] * 1.06, 2), rows_a[t][idx][2]))

    # ---------- 5. background news (noise / distractors) ----------
    for i in range(EVAL_START - 60, T):
        if rng.random() < 0.35:
            t = pick(tickers)
            h, body = pick(BACKGROUND_NEWS)
            news.append((_ts(days[i], pick(["08:10", "10:30", "15:00", "18:20"])), "newswire", "issuer", t,
                         sector_of[t], h.format(name=name_of[t]), body.format(name=name_of[t])))

    # ---------- 6. write the snapshot ----------
    conn = db.create(db_path)
    conn.executemany("INSERT INTO snapshot_meta VALUES (?,?)", [
        ("seed", str(seed)), ("version", "1.0"), ("start", days[0].strftime("%Y-%m-%d")),
        ("end", days[-1].strftime("%Y-%m-%d")), ("market_close_utc", CLOSE),
        ("description", "Fictional equity universe, synthetic factor-model prices, injected events and faults"),
    ])
    conn.executemany("INSERT INTO sectors VALUES (?,?,?)", [(c, v["name"], v["index"]) for c, v in SECTORS.items()])
    conn.executemany("INSERT INTO issuers VALUES (?,?,?)", [(t, n, s) for t, n, s, _ in ISSUERS])
    conn.executemany("INSERT INTO positions VALUES ('PF1',?,?,?)", [
        (t, int(rng.integers(5, 60)) * 100, round(start_px[t] * float(rng.uniform(0.85, 1.1)), 2)) for t in held])
    for t in tickers:
        conn.executemany("INSERT INTO prices(date,ticker,source,close,volume) VALUES (?,?,?,?,?)",
                         [(d, t, "vendor_a", c, v) for d, c, v in rows_a[t] if c is not None])
        conn.executemany("INSERT INTO prices(date,ticker,source,close,volume) VALUES (?,?,?,?,?)",
                         [(d, t, "vendor_b", c, v) for d, c, v in rows_b[t]])
    conn.executemany("INSERT INTO prices(date,ticker,source,close,volume) VALUES (?,?,?,?,?)", extra_rows)
    levels = {MARKET_INDEX: 1000 * np.cumprod(1 + r_m)}
    for s in sec_codes:
        levels[SECTORS[s]["index"]] = 100 * np.cumprod(1 + r_sec[s])
    conn.executemany("INSERT INTO index_levels VALUES (?,?,?)", [
        (days[i].strftime("%Y-%m-%d"), code, round(float(lv[i]), 4)) for code, lv in levels.items() for i in range(T)])
    conn.executemany("INSERT INTO corporate_actions VALUES (?,?,?,?)", corporate_actions)
    conn.executemany("INSERT INTO news(published_at,source,scope,ticker,sector,headline,body) VALUES (?,?,?,?,?,?,?)",
                     sorted(news))
    conn.executemany("INSERT INTO source_status VALUES (?,?,?,?)", source_status)
    conn.commit()
    conn.close()

    # ---------- 7. ground truth (outside the DB) with a stratified dev/test split ----------
    cases = [c for ev in events for c in ev.cases]
    per_cat: dict[str, int] = {}
    for c in sorted(cases, key=lambda c: c.date):
        k = per_cat.get(c.category, 0)
        c.split = "dev" if k % 2 == 0 else "test"
        per_cat[c.category] = k + 1
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "cases.json").write_text(json.dumps([asdict(c) for c in sorted(cases, key=lambda c: (c.date, c.ticker))], indent=2))
    (eval_dir / "events.json").write_text(json.dumps(
        [{k: v for k, v in asdict(ev).items() if k != "cases"} for ev in events], indent=2))
    return {"days": T, "events": len(events), "cases": len(cases), "news": len(news)}
