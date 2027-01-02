"""One row per area and hour: what was known at midnight before that day, and what then happened."""

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

DAY, WEEK = 24, 168  # hours
WEEKS_BACK = 8
SIMILAR_DAYS_BACK = 28
CLOSED_HOURS = 12  # so many hours without a trip anywhere mean that the whole system was closed, for example in a blizzard
ZONE = "America/New_York"


def not_normal(hourly: pd.DataFrame) -> pd.Series:
    """Hours that say nothing about demand: the system was closed, or the clock was changed."""
    quiet = hourly.sum(axis=1) == 0
    length = quiet.groupby((quiet != quiet.shift()).cumsum()).transform("size")
    closed = quiet & (length >= CLOSED_HOURS)
    changed = hourly.index.tz_localize(ZONE, ambiguous="NaT", nonexistent="NaT").isna()
    return closed | changed


def features(hourly: pd.DataFrame, share: float = 0.75) -> pd.DataFrame:
    """Everything is at least 24 hours old, because the whole day is planned at midnight.

    An area starts to count 8 weeks after its first trip. Before that, there is no history to learn from.
    `share` is the quantile that the simple rules use. Columns that start with "rule_" are only for comparing
    with the model, which doesn't see them.
    """
    known = hourly.astype(float).mask(not_normal(hourly), axis=0)
    weeks = np.stack([known.shift(WEEK * number).to_numpy() for number in range(1, WEEKS_BACK + 1)])
    days = np.stack([known.shift(DAY * number).to_numpy() for number in range(1, 8)])
    per_day = known.resample("D").sum()

    def until_yesterday(total: pd.DataFrame) -> np.ndarray:
        return total.shift(1).reindex(known.index, method="ffill").to_numpy()

    opened = (hourly > 0).idxmax().dt.normalize() + pd.Timedelta(weeks=WEEKS_BACK)
    ready = np.stack([known.index >= opened[area] for area in known.columns], axis=1)
    similar = similar_days(known)
    columns = {
        "yesterday": days[0],
        "two_days_ago": days[1],
        "last_week": weeks[0],
        "two_weeks_ago": weeks[1],
        "mean_4_weeks": quiet_mean(weeks[:4]),
        "mean_8_weeks": quiet_mean(weeks),
        "high_8_weeks": known_quantile(weeks, share),
        "mean_7_days": quiet_mean(days),
        "total_yesterday": until_yesterday(per_day),
        "total_7_days": until_yesterday(per_day.rolling(7).sum()),
        "total_28_days": until_yesterday(per_day.rolling(28).sum()),
        "all_areas_last_week": np.repeat(np.nansum(weeks[0], axis=1)[:, None], known.shape[1], axis=1),
        "all_areas_yesterday": np.repeat(until_yesterday(per_day.sum(axis=1).to_frame()), known.shape[1], axis=1),
        "rule_median_8_weeks": known_quantile(weeks, 0.5),
        "rule_median_similar_days": known_quantile(similar, 0.5),
        "rule_high_similar_days": known_quantile(similar, share),
    }
    table = pd.DataFrame({name: values.ravel() for name, values in columns.items()})
    table.insert(0, "hour", np.repeat(known.index.to_numpy(), known.shape[1]))
    table.insert(1, "area", pd.Categorical(np.tile(known.columns, len(known)), categories=known.columns))
    table["trend"] = (table["total_7_days"] / 7 + 1) / (table["total_28_days"] / 28 + 1)
    holidays = USFederalHolidayCalendar().holidays(known.index.min(), known.index.max() + pd.Timedelta(days=1))
    table["hour_of_day"] = table["hour"].dt.hour
    table["weekday"] = table["hour"].dt.day_of_week
    table["day_of_year"] = table["hour"].dt.day_of_year
    table["holiday"] = table["hour"].dt.normalize().isin(holidays).astype(int)
    table["demand"] = known.to_numpy().ravel()
    return table[ready.ravel() & table["demand"].notna().to_numpy()].reset_index(drop=True)


def similar_days(known: pd.DataFrame) -> np.ndarray:
    """The same hour on each of the last 28 days, but only on working days for a working day, or weekends for a weekend."""
    weekend = known.index.day_of_week.to_numpy() >= 5
    days = []
    for number in range(1, SIMILAR_DAYS_BACK + 1):
        same_kind = weekend == np.roll(weekend, DAY * number)
        days.append(np.where(same_kind[:, None], known.shift(DAY * number).to_numpy(), np.nan))
    return np.stack(days)


def known_quantile(values: np.ndarray, share: float) -> np.ndarray:
    """Like numpy's nanquantile, but fast. Missing where everything is missing."""
    ordered = np.sort(values, axis=0)  # missing values go to the end
    place = (np.maximum((~np.isnan(values)).sum(axis=0), 1) - 1) * share
    low, high = np.floor(place).astype(int), np.ceil(place).astype(int)
    below, above = (np.take_along_axis(ordered, index[None], axis=0)[0] for index in (low, high))
    return below + (above - below) * (place - low)


def quiet_mean(values: np.ndarray) -> np.ndarray:
    """Mean without the missing hours, and missing where everything is missing."""
    count = (~np.isnan(values)).sum(axis=0)
    return np.where(count > 0, np.nansum(values, axis=0) / np.maximum(count, 1), np.nan)
