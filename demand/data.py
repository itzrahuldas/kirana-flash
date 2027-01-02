"""Get the trips and count them per area and hour.

    python -m demand.data

The trips come from the public storage of Citi Bike, only the files for Jersey City (72 MB for two years).
Citi Bike's license allows analyses, but not passing on the raw data, so the folder data is never committed.
"""

import argparse
import re
import urllib.request
import zipfile
from pathlib import Path

import h3
import pandas as pd

STORAGE = "https://s3.amazonaws.com/tripdata"
FIRST, LAST = "2024-12", "2026-11"
RESOLUTION = 8  # hexagons of about 0.7 square kilometres, roughly what a small store can serve
COLUMNS = ["ride_id", "started_at", "start_lat", "start_lng"]


def months(first: str, last: str) -> list[str]:
    return [str(month) for month in pd.period_range(first, last, freq="M")]


def find_files(wanted: list[str]) -> dict[str, tuple[str, int]]:
    """Name and size of the file of each month. The names don't follow one pattern, so they are looked up."""
    with urllib.request.urlopen(f"{STORAGE}?list-type=2&prefix=JC-", timeout=60) as answer:
        listing = answer.read().decode()
    found = re.findall(r"<Key>(JC-(\d{4})(\d\d)-[^<]*\.zip)</Key>.*?<Size>(\d+)</Size>", listing)
    files = {f"{year}-{month}": (name, int(size)) for name, year, month, size in found}
    if missing := [month for month in wanted if month not in files]:
        raise SystemExit(f"There is no file for {', '.join(missing)}")
    return {month: files[month] for month in wanted}


def download(folder: Path, wanted: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for month, (name, size) in find_files(wanted).items():
        target = folder / f"{month}.zip"
        if target.exists() and target.stat().st_size == size:
            continue
        unfinished = target.with_suffix(".part")
        urllib.request.urlretrieve(f"{STORAGE}/{name}", unfinished)
        if unfinished.stat().st_size != size:
            raise SystemExit(f"{name} is not complete. Please start again.")
        unfinished.replace(target)
        print(f"{month}: {size / 1e6:.1f} MB")


def read_trips(path: Path) -> pd.DataFrame:
    """All trips of one file. Some files hold a second copy of their table in a folder for Mac computers."""
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.endswith(".csv") and not name.startswith("__MACOSX")]
        tables = [pd.read_csv(archive.open(name), usecols=COLUMNS, parse_dates=["started_at"]) for name in names]
    return pd.concat(tables, ignore_index=True)


def count(trips: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    """Trips that started in each hour (rows) and area (columns). Hours without a trip get a 0."""
    trips = trips.drop_duplicates("ride_id").dropna(subset=["start_lat", "start_lng"])
    places = trips[["start_lat", "start_lng"]].round(4)
    cells = {place: h3.latlng_to_cell(*place, RESOLUTION) for place in places.drop_duplicates().itertuples(index=False, name=None)}
    area = pd.Series([cells[place] for place in places.itertuples(index=False, name=None)], index=trips.index, name="area")
    hours = pd.date_range(f"{first}-01", pd.Period(last, freq="M").end_time.floor("h"), freq="h", name="hour")
    table = trips.groupby([trips["started_at"].dt.floor("h").rename("hour"), area]).size().unstack(fill_value=0)
    return table.reindex(hours, fill_value=0).astype("int32").sort_index(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/hourly.parquet"))
    parser.add_argument("--offline", action="store_true", help="use the files that are there, download nothing")
    options = parser.parse_args()
    wanted = months(FIRST, LAST)
    if not options.offline:
        download(options.raw, wanted)
    trips = pd.concat([read_trips(options.raw / f"{month}.zip") for month in wanted], ignore_index=True)
    hourly = count(trips, FIRST, LAST)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(options.out)
    print(f"{int(hourly.to_numpy().sum()):,} trips in {hourly.shape[1]} areas and {len(hourly):,} hours")
    opened = (hourly > 0).cummax()  # before its first trip, an area had no station
    print(f"{(hourly == 0)[opened].sum().sum() / opened.sum().sum():.0%} of all hours in an area have no trip")


if __name__ == "__main__":
    main()
