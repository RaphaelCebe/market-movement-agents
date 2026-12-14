import pytest

from mma.detection import quality

EXPECTED_CODE = {
    "dq_decimal_shift": "DECIMAL_SHIFT",
    "dq_fat_finger": "CROSS_SOURCE_DIVERGENCE",
    "dq_stale": "STALE_HISTORY",
    "dq_missing": "MISSING_PRICE",
    "dq_split_unadjusted": "UNADJUSTED_CORPORATE_ACTION",
    "dq_duplicate": "DUPLICATE_CONFLICT",
}


def test_each_injected_fault_is_caught(md, cases):
    for c in cases:
        if c["category"] in EXPECTED_CODE:
            rep = quality.check(md, c["ticker"], c["date"])
            assert rep.status == "fail", c
            assert EXPECTED_CODE[c["category"]] in {i.code for i in rep.issues}, c


def test_genuine_moves_pass_quality(md, cases):
    for c in cases:
        if c["expected_label"] in ("market", "sector", "issuer"):
            assert quality.check(md, c["ticker"], c["date"]).status != "fail", c
