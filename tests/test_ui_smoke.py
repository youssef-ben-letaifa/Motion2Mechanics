"""Headless Streamlit UI smoke tests."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_all_tabs_without_exception() -> None:
    app_path = Path(__file__).resolve().parents[1] / "motion2mechanics" / "ui" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 1

    at.sidebar.radio[0].set_value("Track B: Mocap-to-Biomechanics (AddBiomechanics)").run()
    assert not at.exception

    at.sidebar.radio[0].set_value("Saved Evaluation Results").run()
    assert not at.exception
