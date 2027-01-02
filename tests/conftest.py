import pandas as pd
import pytest
from fake_trips import write

from demand.data import FIRST, LAST, count, months, read_trips


@pytest.fixture(scope="session")
def raw(tmp_path_factory):
    folder = tmp_path_factory.mktemp("raw")
    write(folder)
    return folder


@pytest.fixture(scope="session")
def hourly(raw):
    return count(pd.concat([read_trips(raw / f"{month}.zip") for month in months(FIRST, LAST)], ignore_index=True), FIRST, LAST)
