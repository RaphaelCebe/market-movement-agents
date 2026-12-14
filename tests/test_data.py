import json

from mma.data.generate import build


def test_generator_is_deterministic(tmp_path, cases):
    build(tmp_path / "s.db", tmp_path / "eval")
    assert json.loads((tmp_path / "eval" / "cases.json").read_text()) == cases


def test_enough_annotated_cases_in_both_splits(cases):
    assert len(cases) >= 30
    for split in ("dev", "test"):
        labels = {c["expected_label"] for c in cases if c["split"] == split}
        assert labels == {"market", "sector", "issuer", "data_quality", "unexplained"}


def test_ground_truth_not_in_snapshot(md):
    tables = {r[0] for r in md.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert not {"cases", "events", "labels"} & tables
