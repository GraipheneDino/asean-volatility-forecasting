"""The Streamlit app: runs for every market in both languages, and ships no returns."""

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
DATA = ROOT / "app" / "data"
MARKETS = ["jkse", "sti", "klci", "set", "psei", "vnindex"]


def test_app_data_has_no_returns():
    # Daily returns would let anyone rebuild the price series: only rounded
    # volatilities and VaR may be published.
    for k in MARKETS:
        df = pd.read_csv(DATA / f"{k}.csv", index_col="date")
        assert list(df.columns) == ["realised", "lgbm", "gjr_t", "ewma", "var95", "var99"]
        assert (df[["lgbm", "gjr_t", "ewma"]] > 0).all().all()


def test_app_runs_for_every_market_in_both_languages():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    for lang, code, label in [("English", "en", "Risk level"), ("Bahasa Indonesia", "id", "Tingkat risiko")]:
        at.radio(key="lang").set_value(lang).run()
        for k in MARKETS:
            at.selectbox(key=f"market_{code}").set_value(k).run()
            assert not at.exception, (lang, k)
            assert [m.label for m in at.metric][1] == label
    at.radio(key="span_id").set_value("all").run()
    assert not at.exception


def test_choices_survive_a_language_switch():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(APP), default_timeout=60).run()
    at.selectbox(key="market_en").set_value("sti").run()
    at.radio(key="span_en").set_value("1y").run()
    at.radio(key="lang").set_value("Bahasa Indonesia").run()
    assert at.selectbox(key="market_id").value == "sti"
    assert at.radio(key="span_id").value == "1y"
    assert "Singapura" in at.subheader[0].value
