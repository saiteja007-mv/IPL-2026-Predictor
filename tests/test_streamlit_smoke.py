"""The Streamlit app still imports and renders (auth page) after the ipl_core extraction."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "streamlit_app.py")


def test_streamlit_app_runs_without_exception():
    at = AppTest.from_file(APP).run(timeout=120)
    assert not at.exception
