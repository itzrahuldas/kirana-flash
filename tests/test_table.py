"""Counting, hours without demand, and what was known at midnight."""

import numpy as np
import pandas as pd
import pytest

from demand.data import count, find_files
from demand.table import features, known_quantile, not_normal


def trips(*rows):
    return pd.DataFrame([(f"id{n}", pd.Timestamp(time), lat, -74.04) for n, (time, lat) in enumerate(rows)],
                        columns=["ride_id", "started_at", "start_lat", "start_lng"])  # fmt: skip


def series(values, start="2025-06-02"):
    """One area whose demand in each hour is given."""
    return pd.DataFrame({"a": values}, index=pd.date_range(start, periods=len(values), freq="h", name="hour")).astype("int32")


def test_trips_are_counted_per_hour_and_area_and_empty_hours_are_zero():
    table = count(trips(("2025-06-01 10:05", 40.72), ("2025-06-01 10:59", 40.72), ("2025-06-01 12:00", 40.75)), "2025-06", "2025-06")
    assert table.shape == (30 * 24, 2) and table.to_numpy().sum() == 3
    busy = table.loc[:, table.loc["2025-06-01 10:00"] > 0].iloc[:, 0]
    assert busy["2025-06-01 10:00"] == 2 and busy["2025-06-01 11:00"] == 0


def test_double_trips_and_trips_of_other_months_are_left_out():
    rows = trips(("2025-06-01 10:05", 40.72), ("2025-05-31 23:59", 40.72))
    assert count(pd.concat([rows, rows]), "2025-06", "2025-06").to_numpy().sum() == 1


def test_most_rows_of_a_quiet_area_are_zero(hourly):
    quiet = hourly[hourly.sum().idxmin()]
    assert (quiet == 0).mean() > 0.6 and len(quiet) == 730 * 24


def test_columns_mean_what_their_names_say():
    number = np.arange(24 * 7 * 12)  # the demand is the number of the hour, so every column can be checked by hand
    table = features(series(number)).set_index("hour")
    row = table.loc["2025-08-15 09:00"]
    now = row["demand"]
    assert (row["yesterday"], row["two_days_ago"], row["last_week"], row["two_weeks_ago"]) == (now - 24, now - 48, now - 168, now - 336)
    assert row["mean_4_weeks"] == now - 168 * 2.5 and row["mean_8_weeks"] == now - 168 * 4.5 and row["mean_7_days"] == now - 24 * 4
    assert row["high_8_weeks"] == np.quantile([now - 168 * week for week in range(1, 9)], 0.75)
    midnight = now - 9
    assert row["total_yesterday"] == sum(range(int(midnight) - 24, int(midnight)))
    assert row["all_areas_yesterday"] == row["total_yesterday"] and row["all_areas_last_week"] == row["last_week"]
    assert row["trend"] == (row["total_7_days"] / 7 + 1) / (row["total_28_days"] / 28 + 1)
    assert (row["hour_of_day"], row["weekday"], row["holiday"]) == (9, 4, 0)


def test_similar_days_are_of_the_same_kind():
    """The demand is 100 at weekends and the number of the week on working days."""
    hours = pd.date_range("2025-06-02", periods=24 * 7 * 12, freq="h")
    values = np.where(hours.day_of_week >= 5, 100, np.arange(len(hours)) // 168)
    table = features(series(values)).set_index("hour")
    assert table.loc["2025-08-16 12:00", "rule_median_similar_days"] == 100  # a Saturday
    assert table.loc["2025-08-15 12:00", "rule_median_similar_days"] == 8  # a Friday after 6, 5 x 7, 5 x 8, 5 x 9 and 4 x 10


def test_the_fast_quantile_is_the_usual_one():
    values = np.random.default_rng(3).poisson(3, (9, 400)).astype(float)
    values[np.random.default_rng(4).random(values.shape) < 0.3] = np.nan
    values[:, 0] = np.nan
    fast = known_quantile(values, 0.75)
    assert np.isnan(fast[0]) and np.allclose(fast[1:], np.nanquantile(values[:, 1:], 0.75, axis=0), equal_nan=True)


def test_all_hours_of_a_day_know_the_same_past():
    """Everything is planned at midnight, so 23:00 may not know more than 00:00."""
    table = features(series(np.arange(24 * 7 * 12))).set_index("hour").loc["2025-08-15"]
    assert table["total_yesterday"].nunique() == table["total_28_days"].nunique() == 1


@pytest.mark.parametrize("day", ["2026-03-20", "2026-10-07"])
def test_the_future_changes_nothing(hourly, day):
    """The most important test here: whatever happens on a day or after it, its forecast may not know."""
    start = pd.Timestamp(day)
    changed = hourly.copy()
    later = changed.index >= start
    changed.loc[later] = changed.loc[later].to_numpy()[::-1] + 5
    real, other = (features(table) for table in (hourly, changed))
    real, other = (table[table["hour"] < start + pd.Timedelta(days=1)] for table in (real, other))
    that_day = real["hour"] >= start
    pd.testing.assert_frame_equal(real.drop(columns="demand"), other.drop(columns="demand"))
    assert that_day.any() and not (real["demand"] == other["demand"])[that_day].all()


def test_a_closed_system_is_not_the_same_as_no_demand():
    values = np.ones(24 * 7 * 12, dtype=int)
    values[1000:1030] = 0  # 30 hours without any trip
    values[1200:1205] = 0  # five quiet hours are normal
    table = series(values)
    assert not_normal(table).to_numpy().nonzero()[0].tolist() == list(range(1000, 1030))
    known = features(table).set_index("hour")
    after = known.loc[table.index[1000 + 168 * 3]]
    assert after["mean_4_weeks"] == 1  # the closed week is left out, it doesn't pull the mean down


def test_hours_of_the_clock_change_are_left_out():
    table = series(np.ones(24 * 3, dtype=int), start="2026-03-07")
    assert table.index[not_normal(table)].tolist() == [pd.Timestamp("2026-03-08 02:00")]
    table = series(np.ones(24 * 3, dtype=int), start="2026-10-31")
    assert table.index[not_normal(table)].tolist() == [pd.Timestamp("2026-11-01 01:00")]


def test_a_new_area_starts_after_eight_weeks():
    values = np.zeros(24 * 7 * 12, dtype=int)
    values[30:] = 1
    both = pd.DataFrame({"old": np.ones_like(values), "new": values}, index=pd.date_range("2025-06-02", periods=len(values), freq="h", name="hour"))
    first = features(both).groupby("area", observed=True)["hour"].min()
    assert first["old"] == pd.Timestamp("2025-07-28") and first["new"] == pd.Timestamp("2025-07-29")


def test_a_missing_month_is_named(monkeypatch):
    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def read(self):
            return b"<Contents><Key>JC-202601-citibike-tripdata.zip</Key><ETag>x</ETag><Size>12</Size></Contents>"

    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Answer())
    assert find_files(["2026-01"]) == {"2026-01": ("JC-202601-citibike-tripdata.zip", 12)}
    with pytest.raises(SystemExit, match="2026-02"):
        find_files(["2026-01", "2026-02"])
