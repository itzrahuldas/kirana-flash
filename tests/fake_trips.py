"""Write small invented trip files in Citi Bike's format, to try the program without the real ones.

    python -m tests.fake_trips data/fake

The trips are invented. Numbers that come out of them say nothing about real demand.
"""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from demand.data import FIRST, LAST, months

STATIONS = {"busy": (40.7200, -74.0450, 6.0), "normal": (40.7350, -74.0300, 1.5), "quiet": (40.7100, -74.0700, 0.25)}


def write(folder: Path, first: str = FIRST, last: str = LAST, seed: int = 1) -> None:
    """Three stations with a daily and a weekly rhythm. The hours are drawn at random around it."""
    chance = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for month in months(first, last):
        period = pd.Period(month, freq="M")
        hours = pd.date_range(period.start_time, period.end_time.floor("h"), freq="h")
        rhythm = np.where(hours.hour < 6, 0.1, np.where(hours.hour.isin([8, 17, 18]), 2.5, 1.0)) * np.where(hours.day_of_week < 5, 1.0, 0.6)
        tables = []
        for lat, lng, size in STATIONS.values():
            starts = hours.repeat(chance.poisson(size * rhythm))
            tables.append(pd.DataFrame({"started_at": starts + pd.to_timedelta(chance.integers(0, 3600, len(starts)), unit="s"),
                                        "start_lat": lat, "start_lng": lng}))  # fmt: skip
        trips = pd.concat(tables, ignore_index=True)
        trips.insert(0, "ride_id", [f"{month}-{number}" for number in range(len(trips))])
        trips["member_casual"] = "member"
        with zipfile.ZipFile(folder / f"{month}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"JC-{month.replace('-', '')}-citibike-tripdata.csv", trips.to_csv(index=False))
            archive.writestr(f"__MACOSX/._JC-{month}.csv", "not a table")


if __name__ == "__main__":
    write(Path(sys.argv[1] if len(sys.argv) > 1 else "data/fake"))
