"""Train on the past, test on the three newest months.

    python -m demand.run

The end of January 2025 to June 2026 trains the model, July and August 2026 decide how many trees it gets. Then the model
learns from all months until August and forecasts September to November 2026, always for the next day.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from demand.model import Money, RangeModel, pinball, whole_units
from demand.table import features

CHECK_FROM, TEST_FROM = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-09-01")
LOW, MIDDLE, HIGH = 0.1, 0.5, 0.9
THANKSGIVING = pd.to_datetime(["2026-11-26", "2026-11-27", "2026-11-28"])  # the days with the largest differences
SIZES = {"less than 1": (0, 1), "1 to 10": (1, 10), "10 or more": (10, np.inf)}  # usual units per hour


def fit(table: pd.DataFrame, money: Money) -> RangeModel:
    quantiles = (LOW, MIDDLE, money.share, HIGH)
    hour = table["hour"]
    trial = RangeModel(quantiles).fit(table[hour < CHECK_FROM], 150, table[(hour >= CHECK_FROM) & (hour < TEST_FROM)])
    model = RangeModel(quantiles).fit(table[hour < TEST_FROM], trial.rounds)
    model.rounds = trial.rounds
    return model


def forecasts(test: pd.DataFrame, ranges: pd.DataFrame) -> dict[str, np.ndarray]:
    """One number per hour, from simple rules and from the model."""
    return {
        "Always zero": np.zeros(len(test)),
        "Same hour yesterday": test["yesterday"].fillna(0).to_numpy(),
        "Same hour last week": test["last_week"].fillna(0).to_numpy(),
        "Mean of the last 4 weeks": test["mean_4_weeks"].fillna(0).to_numpy(),
        "Median of the last 8 weeks": test["rule_median_8_weeks"].fillna(0).to_numpy(),
        "Mix of 8 weeks and similar days": mix(test, "rule_median_8_weeks", "rule_median_similar_days"),
        "XGBoost, middle of the range": ranges[MIDDLE].to_numpy(),
    }


def mix(test: pd.DataFrame, *columns: str) -> np.ndarray:
    """The average of the same weekday and hour in 8 weeks and of the same hour on similar days in 4 weeks."""
    return test[list(columns)].mean(axis=1).fillna(0).to_numpy()


def stocks(test: pd.DataFrame, ranges: pd.DataFrame, money: Money) -> dict[str, np.ndarray]:
    """How many units to prepare for each hour, always whole units."""
    last_week = test["last_week"].fillna(0)
    return {
        "Same as last week": whole_units(last_week),
        "Last week plus 10 %": np.ceil(last_week * 1.1 - 1e-9).to_numpy(),
        "High value of the last 8 weeks": whole_units(test["high_8_weeks"].fillna(0)),
        "Mix of 8 weeks and similar days": whole_units(mix(test, "high_8_weeks", "rule_high_similar_days")),
        "XGBoost, middle of the range": whole_units(ranges[MIDDLE]),
        "XGBoost, chosen by cost": whole_units(ranges[money.share]),
    }


def score_forecast(demand: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    error = np.abs(demand - forecast)
    return {"mean_error": float(error.mean()), "share_of_demand": float(error.sum() / demand.sum())}


def score_stock(demand: np.ndarray, stock: np.ndarray, days: int, money: Money) -> dict[str, float]:
    return {
        "loss_per_day": float(money.loss(demand, stock).sum() / days),
        "served": float(np.minimum(demand, stock).sum() / demand.sum()),
        "thrown_away": float(np.maximum(stock - demand, 0).sum() / max(stock.sum(), 1)),
    }


def saving(test: pd.DataFrame, better: np.ndarray, other: np.ndarray, money: Money, rounds: int = 2000) -> dict[str, float]:
    """Rupees saved per day, with a 95 % interval from drawing whole weeks again and again.

    Weeks and not days, because a good day is often followed by another good one.
    """
    demand, day = test["demand"].to_numpy(), test["hour"].dt.normalize()
    daily = pd.Series(money.loss(demand, other) - money.loss(demand, better)).groupby(day.to_numpy()).sum()
    weeks = daily.groupby(np.arange(len(daily)) // 7).agg(["sum", "size"]).to_numpy()
    drawn = weeks[np.random.default_rng(7).integers(0, len(weeks), (rounds, len(weeks)))].sum(axis=1)
    low, high = np.quantile(drawn[:, 0] / drawn[:, 1], (0.025, 0.975))
    return {
        "per_day": float(daily.mean()),
        "low": float(low),
        "high": float(high),
        "per_day_without_thanksgiving": float(daily[~daily.index.isin(THANKSGIVING)].mean()),
    }


def coverage(test: pd.DataFrame, ranges: pd.DataFrame) -> dict[str, dict[str, float]]:
    """How often the demand was inside the range, in whole units, for quiet and busy hours."""
    demand, usual = test["demand"].to_numpy(), test["mean_8_weeks"].fillna(0).to_numpy()
    low, high = whole_units(ranges[LOW]), whole_units(ranges[HIGH])
    found = {}
    for name, (least, most) in {"all": (0, np.inf), **SIZES}.items():
        part = (usual >= least) & (usual < most)
        if part.any():
            found[name] = {
                "share_of_demand": float(demand[part].sum() / demand.sum()),
                "inside": float(((demand >= low) & (demand <= high))[part].mean()),
                "above": float((demand > high)[part].mean()),
            }
    return found


def evaluate(test: pd.DataFrame, ranges: pd.DataFrame, money: Money) -> dict:
    demand, days = test["demand"].to_numpy(), test["hour"].dt.normalize().nunique()
    plans = stocks(test, ranges, money)
    chosen = plans["XGBoost, chosen by cost"]
    return {
        "days": int(days),
        "areas": int(test["area"].nunique()),
        "hours_without_demand": float((demand == 0).mean()),
        "units_per_day": float(demand.sum() / days),
        "forecasts": {name: score_forecast(demand, values) for name, values in forecasts(test, ranges).items()},
        "range": coverage(test, ranges),
        "pinball": {str(q): pinball(demand, ranges[q].to_numpy(), q) for q in ranges},
        "pinball_high_8_weeks": pinball(demand, test["high_8_weeks"].fillna(0).to_numpy(), money.share),
        "stocks": {name: score_stock(demand, stock, days, money) for name, stock in plans.items()},
        "saving": {name: saving(test, chosen, stock, money) for name, stock in plans.items() if stock is not chosen},
    }


def rupees(value: float) -> str:
    return f"{'-' if value < 0 else ''}₹{abs(value):,.0f}"


def markdown(report: dict) -> str:
    lines = [
        f"{report['days']} days, {report['areas']} areas, {report['hours_without_demand']:.0%} of the hours without any demand",
        "", "| Forecast | Mean error per hour | Error as a share of the demand |", "|---|---:|---:|",
    ]  # fmt: skip
    lines += [f"| {name} | {row['mean_error']:.2f} | {row['share_of_demand']:.0%} |" for name, row in report["forecasts"].items()]
    lines += ["", "| Stock for each hour | Lost per day | Demand served | Thrown away |", "|---|---:|---:|---:|"]
    lines += [f"| {name} | ₹{row['loss_per_day']:,.0f} | {row['served']:.0%} | {row['thrown_away']:.0%} |" for name, row in report["stocks"].items()]
    lines += ["", "| Usual units per hour | Share of the demand | Inside the range | Above it |", "|---|---:|---:|---:|"]
    lines += [f"| {name} | {row['share_of_demand']:.0%} | {row['inside']:.0%} | {row['above']:.0%} |" for name, row in report["range"].items()]
    lines.append("")
    lines += [f"Saved per day against '{name}': {rupees(row['per_day'])} (95 % interval {rupees(row['low'])} to {rupees(row['high'])}), "
              f"without Thanksgiving {rupees(row['per_day_without_thanksgiving'])}"
              for name, row in report["saving"].items()]  # fmt: skip
    return "\n".join(lines)


def run(hourly: pd.DataFrame, money: Money) -> tuple[dict, RangeModel, pd.DataFrame]:
    table = features(hourly, money.share)
    model = fit(table, money)
    test = table[table["hour"] >= TEST_FROM].reset_index(drop=True)
    ranges = model.forecast(test)
    report = {"money": asdict(money), "share": money.share, "trees": model.rounds, **evaluate(test, ranges, money)}
    months = test["hour"].dt.strftime("%Y-%m")
    report["months"] = {}
    for month in sorted(months.unique()):
        part = (months == month).to_numpy()
        scores = evaluate(test[part].reset_index(drop=True), ranges[part].reset_index(drop=True), money)
        report["months"][month] = {name: row["loss_per_day"] for name, row in scores["stocks"].items()}
    shown = test[["hour", "area", "demand"]].assign(
        low=ranges[LOW], middle=ranges[MIDDLE], high=ranges[HIGH], stock=stocks(test, ranges, money)["XGBoost, chosen by cost"]
    )
    return report, model, shown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hourly", type=Path, default=Path("data/hourly.parquet"))
    parser.add_argument("--report", type=Path, default=Path("reports/results.json"))
    parser.add_argument("--forecast", type=Path, default=Path("data/forecast.parquet"))
    options = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows can't write the rupee sign into a file or a pipe otherwise
    report, _, shown = run(pd.read_parquet(options.hourly), Money())
    for path in (options.report, options.forecast):
        path.parent.mkdir(parents=True, exist_ok=True)
    options.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    shown.to_parquet(options.forecast)
    print(markdown(report))


if __name__ == "__main__":
    main()
