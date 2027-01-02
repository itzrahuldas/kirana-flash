"""Forecast a range for every hour, and turn it into a quantity to stock."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

NOT_FEATURES = ("hour", "demand")
SEED = 7


@dataclass(frozen=True)
class Money:
    """What one unit earns and costs. These numbers are invented, because the data is about bikes, not about snacks."""

    price: float = 40  # rupees
    cost: float = 10  # rupees, lost when the unit isn't sold within its hour

    @property
    def share(self) -> float:
        """The best stock covers the demand in this share of all cases (the newsvendor rule).

        One unit too few loses price - cost, one unit too many loses the cost.
        """
        return (self.price - self.cost) / self.price

    def loss(self, demand: np.ndarray, stock: np.ndarray) -> np.ndarray:
        """Rupees lost against a store that knows the demand in advance."""
        return (self.price - self.cost) * np.maximum(demand - stock, 0) + self.cost * np.maximum(stock - demand, 0)


class RangeModel:
    """XGBoost with one forecast per quantile, for example 0.1 (rarely less) and 0.9 (rarely more).

    It learns how far the demand is from the usual level of the area at this hour. So a busy and a quiet area can
    share what they learn. The weights make sure that every error still counts in whole units.
    """

    def __init__(self, quantiles: tuple[float, ...]):
        self.quantiles = tuple(sorted(set(quantiles)))

    def fit(self, train: pd.DataFrame, rounds: int, check: pd.DataFrame | None = None) -> "RangeModel":
        settings = {
            "objective": "reg:quantileerror", "quantile_alpha": list(self.quantiles), "tree_method": "hist",
            "max_depth": 7, "learning_rate": 0.2, "max_bin": 64, "min_child_weight": 30, "subsample": 0.8,
            "colsample_bytree": 0.8, "seed": SEED,
        }  # fmt: skip
        data = self._matrix(train)
        if check is None:
            self.model = xgb.train(settings, data, rounds)
        else:
            watch = [(self._matrix(check), "check")]
            self.model = xgb.train(settings, data, rounds, evals=watch, early_stopping_rounds=10, verbose_eval=False)
            self.rounds = self.model.best_iteration + 1
        return self

    @staticmethod
    def _level(table: pd.DataFrame) -> np.ndarray:
        return table["mean_8_weeks"].fillna(table["mean_7_days"]).fillna(0).to_numpy() + 1

    def _matrix(self, table: pd.DataFrame) -> xgb.DMatrix:
        hidden = [name for name in table if name in NOT_FEATURES or name.startswith("rule_")]
        columns, level = table.drop(columns=hidden), self._level(table)
        if "demand" not in table:
            return xgb.DMatrix(columns, enable_categorical=True)
        return xgb.DMatrix(columns, label=table["demand"] / level, weight=level, enable_categorical=True)

    def forecast(self, table: pd.DataFrame) -> pd.DataFrame:
        """One column per quantile. Sorting makes sure that a higher quantile is never below a lower one."""
        values = self.model.predict(self._matrix(table)).reshape(len(table), -1) * self._level(table)[:, None]
        values = np.sort(np.maximum(values, 0), axis=1)
        return pd.DataFrame(values, columns=self.quantiles, index=table.index)


def whole_units(values: np.ndarray | pd.Series) -> np.ndarray:
    return np.floor(np.asarray(values, dtype=float) + 0.5)


def pinball(demand: np.ndarray, forecast: np.ndarray, quantile: float) -> float:
    """The usual score for one quantile. Smaller is better."""
    gap = demand - forecast
    return float(np.mean(np.maximum(quantile * gap, (quantile - 1) * gap)))
