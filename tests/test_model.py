"""The range, the stock decision and the scores."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demand.model import Money, pinball, whole_units
from demand.run import HIGH, LOW, MIDDLE, TEST_FROM, markdown, run, rupees, saving, score_forecast, score_stock

MONEY = Money(price=40, cost=10)


@pytest.fixture(scope="module")
def result(hourly):
    return run(hourly, MONEY)


def test_the_stock_rule_is_really_the_cheapest():
    """Tries every possible stock for a known chance of demand. The best one covers 75 % of the cases."""
    demand = np.random.default_rng(0).poisson(6, 20_000)
    losses = [MONEY.loss(demand, np.full(len(demand), stock)).mean() for stock in range(20)]
    assert int(np.argmin(losses)) == np.quantile(demand, MONEY.share, method="inverted_cdf")
    assert MONEY.share == 0.75


def test_a_missing_unit_costs_more_than_one_too_many():
    assert MONEY.loss(np.array([5, 5, 5]), np.array([3, 5, 7])).tolist() == [60, 0, 20]


def test_half_units_are_rounded_up():
    assert whole_units(np.array([0.49, 0.5, 1.5, 2.4])).tolist() == [0, 1, 2, 2]


def test_scores_by_hand():
    demand, stock = np.array([4, 0, 2]), np.array([3, 2, 2])
    assert score_stock(demand, stock, 1, MONEY) == {"loss_per_day": 50, "served": 5 / 6, "thrown_away": 2 / 7}
    assert score_forecast(demand, stock) == {"mean_error": 1, "share_of_demand": 0.5}
    assert pinball(np.array([10, 10]), np.array([8, 12]), 0.75) == 1.0


def test_the_saving_is_counted_per_day():
    hours = pd.date_range("2026-11-20", periods=14 * 24, freq="h")
    test = pd.DataFrame({"hour": hours, "demand": np.ones(len(hours))})
    extra = np.where(hours.normalize() == "2026-11-26", 3.0, 2.0)  # one unit too many per hour, two on Thanksgiving
    found = saving(test, np.ones(len(hours)), extra, MONEY)
    assert found["per_day"] == pytest.approx(24 * 10 * 15 / 14) and found["per_day_without_thanksgiving"] == pytest.approx(240)
    assert found["low"] == pytest.approx(240) and found["high"] == pytest.approx(240 * 8 / 7)


def test_the_range_is_in_order_and_holds_what_it_promises(result):
    report, _, shown = result
    assert (shown["low"] <= shown["middle"]).all() and (shown["middle"] <= shown["high"]).all() and (shown["low"] >= 0).all()
    assert report["range"]["all"]["inside"] > 0.75 and report["range"]["all"]["above"] < 0.2
    assert sum(row["share_of_demand"] for name, row in report["range"].items() if name != "all") == pytest.approx(1)


def test_the_model_beats_last_week_on_the_invented_trips(result):
    """The invented demand is a fixed rhythm plus chance. Last week alone repeats the chance, a model shouldn't."""
    report, _, _ = result
    errors = {name: row["mean_error"] for name, row in report["forecasts"].items()}
    assert errors["XGBoost, middle of the range"] < errors["Same hour last week"]
    losses = {name: row["loss_per_day"] for name, row in report["stocks"].items()}
    assert losses["XGBoost, chosen by cost"] < losses["Same as last week"]


def test_only_the_last_three_months_are_tested(result):
    report, _, shown = result
    assert shown["hour"].min() == TEST_FROM and report["days"] == 91 and list(report["months"]) == ["2026-09", "2026-10", "2026-11"]


def test_the_report_can_be_printed(result):
    text = markdown(json.loads(json.dumps(result[0])))
    assert text.count("| XGBoost") == 3 and "Same hour last week" in text and "95 % interval" in text


def test_the_output_survives_an_old_windows_encoding(hourly, tmp_path):
    hourly.rename(columns=str).iloc[:, :1].to_parquet(tmp_path / "hourly.parquet")
    command = [sys.executable, "-m", "demand.run", "--hourly", tmp_path / "hourly.parquet", "--report", tmp_path / "r.json"]
    old_windows = os.environ | {"PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    done = subprocess.run([*command, "--forecast", tmp_path / "f.parquet"], capture_output=True, env=old_windows)
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-800:]
    assert "₹" in done.stdout.decode("utf-8")


def test_the_model_only_gets_known_columns(result, hourly):
    _, model, _ = result
    names = model.model.feature_names
    assert not {"demand", "hour"} & set(names) and not [name for name in names if name.startswith("rule_")]
    assert {LOW, MIDDLE, MONEY.share, HIGH} == set(model.quantiles)


def test_an_area_that_opened_late_can_be_forecast(hourly):
    from demand.model import RangeModel
    from demand.table import features

    later = hourly.copy()
    later.loc[later.index < pd.Timestamp("2026-08-01"), later.columns[0]] = 0
    table = features(later)
    train, test = table[table["hour"] < "2026-09-01"], table[table["hour"] >= "2026-10-01"]
    assert later.columns[0] not in set(train["area"]) and later.columns[0] in set(test["area"])
    assert RangeModel((0.5,)).fit(train, 5).forecast(test)[0.5].notna().all()


def test_the_readme_shows_the_saved_results():
    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    report = json.loads((root / "reports" / "results.json").read_text(encoding="utf-8"))
    rows = [line for line in markdown(report).splitlines() if line.startswith("|")]
    assert len(rows) == 23 and not [row for row in rows if row not in readme]
    for rule in ("High value of the last 8 weeks", "Mix of 8 weeks and similar days"):
        row = report["saving"][rule]
        assert f"{rupees(row['per_day'])} a day" in readme and f"{rupees(row['low'])} to {rupees(row['high'])}" in readme
        assert rupees(row["per_day_without_thanksgiving"]) in readme
