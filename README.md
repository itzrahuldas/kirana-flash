# Kirana-Flash

[![CI](https://github.com/itzrahuldas/kirana-flash/actions/workflows/ci.yml/badge.svg)](https://github.com/itzrahuldas/kirana-flash/actions/workflows/ci.yml)

How many units should a small store prepare for each hour of tomorrow? This project forecasts a range for every hour and area, and turns it into a quantity.

**The demand is real, but it isn't from a store.** Bike trips in Jersey City and Hoboken stand in for orders: one trip that starts in an area counts as one unit sold there. I found no public data with hourly orders of a store. Bike trips have a similar shape: rush hours, quiet nights, big differences between neighbourhoods.

![The forecast for one area and one day](assets/forecast.png)

## Results

September to November 2026: 91 days, 38 areas, 45 % of the hours without any demand. Every night at midnight, the whole next day is planned.

| Forecast | Mean error per hour | Error as a share of the demand |
|---|---:|---:|
| Always zero | 3.65 | 100% |
| Same hour yesterday | 2.06 | 56% |
| Same hour last week | 1.91 | 52% |
| Mean of the last 4 weeks | 1.62 | 44% |
| Median of the last 8 weeks | 1.56 | 43% |
| Mix of 8 weeks and similar days | 1.50 | 41% |
| XGBoost, middle of the range | 1.43 | 39% |

| Stock for each hour | Lost per day | Demand served | Thrown away |
|---|---:|---:|---:|
| Same as last week | ₹33,476 | 76% | 27% |
| Last week plus 10 % | ₹32,319 | 82% | 34% |
| High value of the last 8 weeks | ₹24,519 | 89% | 32% |
| Mix of 8 weeks and similar days | ₹23,508 | 91% | 32% |
| XGBoost, middle of the range | ₹28,746 | 76% | 16% |
| XGBoost, chosen by cost | ₹22,883 | 89% | 29% |

What I take from this:

- **The model clearly beats "same hour last week".** Its error is 25 % smaller, and the stock based on it loses 32 % less money.
- **Against the best simple rule, its lead is not certain.** That rule mixes a high value of the last 8 weeks (same weekday and hour) with a high value of similar days in the last 4 weeks (same hour, working days or weekends). The model saves ₹625 a day against it, about 3 %, but the 95 % interval goes from -₹325 to ₹2,036. In October the rule was better.
- **Against one of its halves, the last 8 weeks alone,** the model saves ₹1,637 a day (₹695 to ₹3,085).
- **Much of this comes from Thanksgiving.** Without 26 to 28 November, the model saves ₹103 a day against the mixed rule and ₹1,099 against the 8 weeks. Three days are too few to say that it handles holidays well.
- **The range earns the money, not the better single number.** Stocking the middle of the range serves only 76 % of the demand and loses more than the two better simple rules. A missing unit costs three times as much as one too many, so it pays to prepare more than the middle.

So for a real store I would start with the mixed rule, which fits into a spreadsheet, and use a model only when it proves itself over a longer time.

**Does the range keep its promise?** 80 % of the demand should be inside it, and 10 % above. In quiet hours it holds more than that, because demand comes in whole units. In busy hours, where most of the demand is, the range is a little too narrow:

| Usual units per hour | Share of the demand | Inside the range | Above it |
|---|---:|---:|---:|
| all | 100% | 90% | 7% |
| less than 1 | 4% | 96% | 4% |
| 1 to 10 | 38% | 88% | 9% |
| 10 or more | 58% | 76% | 13% |

`python -m demand.run` prints these numbers and saves all of them in [`reports/results.json`](reports/results.json).

## From a range to a quantity

The story: a store prepares fresh snacks for every hour, and what isn't sold within the hour is thrown away. The prices are invented, because bikes have none:

- A unit sells for ₹40 and costs ₹10.
- One unit too few loses ₹30. One unit too many loses ₹10.

Then the best quantity covers the demand in 30 / (30 + 10) = 75 % of all cases. This is the newsvendor rule. So the model also forecasts the value that the demand stays below in 75 % of the cases, and that is the stock. "Lost per day" compares with a store that knows the demand in advance. Other prices need another value: change the class `Money` in `demand/model.py`.

## What the model knows

Everything is from before midnight, for each area:

- the demand at the same hour yesterday, two days ago, one week ago and two weeks ago
- the mean at the same hour over the last 7 days, and at the same weekday and hour over the last 4 and 8 weeks, plus the high value of those 8 weeks
- the total of yesterday, of the last 7 and of the last 28 days, and the trend between them
- the total of all areas yesterday, and at the same hour last week
- the hour, the weekday, the day of the year, US holidays and the area itself

It doesn't know the weather. A forecast of tomorrow's rain would probably help a lot.

## How it was tested

| Months | Used for |
|---|---|
| End of January 2025 to June 2026 | training |
| July and August 2026 | choosing the settings and the number of trees, then added to the training |
| September to November 2026 | the test |

- **Hours without demand count.** 44 % of all hours in an area have no trip. They are in the table with a 0, for training and for the test. An area counts from 8 weeks after its first trip.
- **Nothing from the future.** A test changes everything from a day on and checks that no known fact of that day changes.
- **Closed is not the same as no demand.** In January and February 2026 there were 19 and 35 hours without a single trip anywhere. Those hours, and the hours when the clock changes, are left out.

## Run it

You need Python 3.11 or newer.

```
git clone https://github.com/itzrahuldas/kirana-flash.git
cd kirana-flash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux use `source .venv/bin/activate`.

```
python -m demand.data
python -m demand.run
streamlit run app.py
```

The first command downloads 24 files with trips (72 MB) from Citi Bike's public storage and counts them. The second trains and tests, in about 2 minutes. The app shows every day of the test.

**Without the download,** this runs everything except the app on invented trips. The numbers mean nothing then:

```
python -m tests.fake_trips data/fake
python -m demand.data --offline --raw data/fake --out data/fake_hourly.parquet
python -m demand.run --hourly data/fake_hourly.parquet --report data/fake_results.json --forecast data/fake_forecast.parquet
```

**Tests:**

```
pip install -r requirements-dev.txt
pytest
ruff check .
```

## What is in the repo

- `demand/data.py`: gets the trips and counts them per hour and area (H3 hexagons of about 0.7 km²)
- `demand/table.py`: what was known at midnight
- `demand/model.py`: the range, the prices and the stock rule
- `demand/run.py`: training, test and report
- `app.py`: the app
- `tests/`: tests, and the invented trips

## Limits

- Bike trips are not orders. The method carries over to a store, the numbers don't.
- A trip needs a free bike. If a station was empty, the wish to ride isn't in the data. A store has the same problem with sold-out goods.
- Every hour stands alone. Goods that keep longer than an hour need another rule.
- Three months of one autumn are the test. Winter or summer could look different. The intervals come from drawing the 13 weeks of the test again and again, so they don't show what another training would change.
- I added the mixed rule after I had seen the test months. The model stayed as it was.

The trips are from the [Citi Bike system data](https://citibikenyc.com/system-data), under the [NYCBS Data Use Policy](https://citibikenyc.com/data-sharing-policy). It doesn't allow passing on the raw data, so the repo doesn't hold it. This project is not connected with Citi Bike or Lyft.
