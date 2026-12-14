from mma.detection.anomaly import is_flagged, measure


def test_issuer_shock_is_abnormal_and_market_shock_is_not(md, cases):
    for c in cases:
        if c["category"] in ("issuer", "market"):
            a = measure(md, c["ticker"], c["date"])
            assert is_flagged(md, a)
            if c["category"] == "issuer":
                assert abs(a.z_abnormal) >= 3
            else:  # explained by the market factor: most of the move is the market contribution
                assert abs(a.market_contribution) > abs(a.abnormal_return)


def test_decomposition_adds_up(md, cases):
    c = next(c for c in cases if c["category"] == "sector")
    a = measure(md, c["ticker"], c["date"])
    alpha = a.expected_return - a.market_contribution - a.sector_contribution
    assert abs(alpha) < 0.005
    assert abs(a.expected_return + a.abnormal_return - a.raw_return) < 1e-12


def test_no_look_ahead_in_estimation_window(md):
    d = md.calendar[200]
    hist = md.clean_history("HELN", d, 120)
    assert hist.index.max() < d
