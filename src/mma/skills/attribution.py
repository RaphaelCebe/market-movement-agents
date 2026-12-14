"""Skill 1 - quantitative attribution (deterministic, no LLM).
Turns tool outputs into scored hypotheses: which share of the move do the market, the sector and the issuer explain?"""
from __future__ import annotations

from pydantic import BaseModel


class Hypothesis(BaseModel):
    cause: str
    share_of_move: float | None   # contribution / total return (None when not computable)
    supported: bool
    rationale: str


NAME = "quantitative_attribution"
DESCRIPTION = "Split a stock return into market, sector and abnormal parts and score each hypothesis."


def run(attr: dict, peers: dict | None = None, z_threshold: float = 3.0, share_threshold: float = 0.5) -> list[Hypothesis]:
    r = attr.get("raw_return")
    if r is None or abs(r) < 1e-9 or attr.get("expected_return") is None:
        return [Hypothesis(cause="unexplained", share_of_move=None, supported=True,
                           rationale="Return or factor model not available.")]
    out = []
    m = attr["market_contribution"] / r
    out.append(Hypothesis(cause="market", share_of_move=m, supported=m >= share_threshold,
                          rationale=f"Market factor explains {m:.0%} of the move."))
    if attr.get("sector_contribution") is not None:
        s = attr["sector_contribution"] / r
        out.append(Hypothesis(cause="sector", share_of_move=s, supported=s >= share_threshold or
                              (s >= 0.3 and s > m), rationale=f"Sector factor explains {s:.0%} of the move."))
    elif peers and peers.get("peer_mean_minus_market") is not None:
        # sector index down: peers moving the same way beyond the market point to a sector effect
        s = peers["peer_mean_minus_market"] / r
        out.append(Hypothesis(cause="sector", share_of_move=s, supported=s >= share_threshold,
                              rationale=f"Sector index unavailable; peers' excess return covers {s:.0%} of the move."))
    z = attr.get("z_abnormal") or 0.0
    a = attr["abnormal_return"] / r
    out.append(Hypothesis(cause="issuer", share_of_move=a, supported=abs(z) >= z_threshold,
                          rationale=f"Abnormal return is {a:.0%} of the move (z={z:.1f})."))
    return out
