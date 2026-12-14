"""Smoke test of the Streamlit app with Streamlit's own test runner (rule baseline, no network)."""
from streamlit.testing.v1 import AppTest


def test_app_runs_a_day():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=60)
    at.run()
    assert not at.exception
    at.sidebar.segmented_control[0].set_value("off").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("Investigation report" in m.value for m in at.markdown)
