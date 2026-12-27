from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=30).run()


def test_longer_absence_means_higher_risk(app):
    assert not app.exception
    before = float(app.metric[0].value.strip("%"))
    app.slider[0].set_value(40).run()
    assert float(app.metric[0].value.strip("%")) > before


def test_impossible_history_shows_warning(app):
    app.slider[0].set_value(60).run()
    assert not app.exception
    assert "don't fit together" in app.warning[0].value


def test_sample_data_ranks_customers(app):
    app.toggle[0].set_value(True).run()
    assert not app.exception
    risk = app.dataframe[0].value["inactivity_probability"]
    assert len(risk) > 0 and risk.is_monotonic_decreasing
