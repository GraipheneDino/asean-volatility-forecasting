"""LightGBM: gradient-boosted decision trees for the 5-day variance.

How gradient boosting works, briefly
------------------------------------
A decision tree splits the data with yes/no questions ("is last week's
volatility above x?") and predicts a number in each leaf. One small tree is
a weak model. Boosting adds trees one at a time, each fitted to what the
trees so far got wrong, and each scaled down by a learning rate so no single
tree dominates. Hundreds of small trees together can capture curves and
interactions (e.g. "high VIX matters more when the market is already
turbulent") that a linear model like HAR cannot.

Choices made here (all fixed in EVALUATION_DESIGN.md before testing)
---------------------------------------------------------------------
* One model **pooled** across the six markets, with the market as a
  categorical input: six times more crises to learn from than any single
  market has, which matters because crises are rare.
* **Gamma objective with a log link**: the Gamma deviance equals 2 x QLIKE,
  so the trees are trained on exactly the loss they are judged by, and
  predictions are always positive.
* **Refitted every 1 January** on all earlier data (expanding window), with
  training rows **purged** if their 5-day target reaches into the new year.
* Hyperparameters picked once, from 8 combinations, by pooled QLIKE on the
  2005-2009 validation years; then never changed.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .features import CROSS, OWN

FEATURES = OWN + CROSS + ["market"]
PERCENT_SQ = 1e4
MIN_HIST = 750  # an origin is only scored once its market has ~3 years of history

FIXED = dict(
    objective="gamma",
    learning_rate=0.03,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=0,
    n_jobs=4,
    deterministic=True,
    force_row_wise=True,
    verbose=-1,
)

GRID = [
    dict(num_leaves=nl, n_estimators=ne, min_child_samples=mc)
    for nl, ne, mc in itertools.product([7, 15], [200, 500], [50, 200])
]


def _fit(train: pd.DataFrame, params: dict) -> LGBMRegressor:
    model = LGBMRegressor(**FIXED, **params)
    model.fit(train[FEATURES], train["y"] * PERCENT_SQ, categorical_feature=["market"])
    return model


def walk_forward(panel: pd.DataFrame, params: dict, years: list[int]) -> tuple[pd.Series, LGBMRegressor]:
    """Yearly-refitted forecasts for origins in `years`.

    Returns the forecasts (h-day variance, log-return^2 units) indexed by
    (market, date), and the last fitted model (for feature importance).
    """
    preds, model = [], None
    for year in years:
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        train = panel[(panel["target_end"] < start) & panel["y"].notna() & panel["rk_m"].notna()]
        test = panel[(panel["date"] >= start) & (panel["date"] < end)]
        if test.empty:
            continue
        model = _fit(train, params)
        p = pd.Series(model.predict(test[FEATURES]) / PERCENT_SQ,
                      index=pd.MultiIndex.from_frame(test[["market", "date"]]))
        preds.append(p)
    return pd.concat(preds).rename("lgbm"), model


def pooled_qlike(panel: pd.DataFrame, forecasts: pd.Series, start: str, end: str) -> float:
    """Mean QLIKE over all markets' origins in [start, end] with >= MIN_HIST history."""
    rows = panel.set_index(["market", "date"])
    rows = rows[(rows.index.get_level_values("date") >= start)
                & (rows.index.get_level_values("date") <= end)
                & (rows["n_hist"] >= MIN_HIST) & rows["y"].notna()]
    f = forecasts.reindex(rows.index) * PERCENT_SQ
    y = rows["y"] * PERCENT_SQ
    ok = f.notna()
    return float(np.mean(y[ok] / f[ok] + np.log(f[ok])))


def validation_search(panel: pd.DataFrame, years=range(2005, 2010)) -> tuple[pd.DataFrame, dict]:
    """Try every combination in GRID on the validation years; return the table and the winner."""
    rows = []
    for params in GRID:
        fc, _ = walk_forward(panel, params, list(years))
        q = pooled_qlike(panel, fc, f"{min(years)}-01-01", f"{max(years)}-12-31")
        rows.append({**params, "validation_QLIKE": q})
    table = pd.DataFrame(rows).sort_values("validation_QLIKE").reset_index(drop=True)
    best = {k: int(table.loc[0, k]) for k in ["num_leaves", "n_estimators", "min_child_samples"]}
    return table, best


def feature_importance(model: LGBMRegressor) -> pd.Series:
    """Share of the total loss reduction ("gain") contributed by each feature."""
    gain = pd.Series(model.booster_.feature_importance("gain"), index=model.booster_.feature_name())
    return (gain / gain.sum()).sort_values(ascending=False)
