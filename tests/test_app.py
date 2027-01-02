import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from demand.model import Money
from demand.run import run

APP = str(Path(__file__).parents[1] / "app.py")


def test_without_a_forecast_the_app_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "demand.run" in AppTest.from_file(APP, default_timeout=30).run().info[0].value


def test_the_app_shows_a_day(hourly, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report, _, shown = run(hourly.rename(columns=str), Money())
    (tmp_path / "data").mkdir()
    (tmp_path / "reports").mkdir()
    shown.to_parquet(tmp_path / "data" / "forecast.parquet")
    (tmp_path / "reports" / "results.json").write_text(json.dumps(report), encoding="utf-8")
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and len(app.metric) == 4
    first = app.metric[1].value
    app.selectbox[0].set_value(app.selectbox[0].options[-1]).run()
    assert not app.exception and app.metric[1].value != first
