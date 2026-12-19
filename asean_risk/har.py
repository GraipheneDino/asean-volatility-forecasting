"""HAR: the Heterogeneous AutoRegressive model of Corsi (2009).

Idea: traders work on different horizons (days, weeks, months), so tomorrow's
volatility depends on recent volatility measured over each of them:

    ln E[RV_{t,5}] = b0 + b_d * ln RK_d + b_w * ln RK_w + b_m * ln RK_m

where RK_d, RK_w, RK_m are the average daily range-based variance
(Garman-Klass with the overnight term) over the last 1, 5 and 22 trading
days. Three slopes and an intercept: a very simple model that is often hard
to beat. Corsi used intraday data; here the daily range stands in for it.

Why a Gamma GLM with a log link instead of ordinary least squares?
--------------------------------------------------------------------
* The log link keeps every forecast positive (a variance can't be negative).
* The Gamma deviance 2 [ y/mu - ln(y/mu) - 1 ] is exactly 2 x QLIKE. So the
  model is fitted with the same loss it is judged by.
* It predicts E[RV] directly. Fitting OLS on ln RV and taking exp() would
  predict the median, which is too low for a skewed variable like RV.

Refitted monthly on an expanding window, with purged training rows (see
walkforward.py).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
# Import only the GLM parts: `statsmodels.api` also loads a compiled module that this
# computer's Windows Application Control policy blocks.
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.tools.tools import add_constant

from .features import HAR
from .walkforward import refit_schedule, trainable

MIN_OBS = 750
PERCENT_SQ = 1e4


def walk_forward(features: pd.DataFrame, target: pd.Series, first_origin: str,
                 horizon: int = 5, min_obs: int = MIN_OBS) -> pd.Series:
    """Monthly-refitted HAR forecasts of the h-day variance, indexed by origin date."""
    X_all = add_constant(features[HAR], has_constant="add")
    pieces, start = [], None
    for block in refit_schedule(features.index, first_origin, "MS"):
        if int(features.index.searchsorted(block[0])) < min_obs:
            continue
        ok = trainable(features.index, horizon, block[0]) & X_all.notna().all(axis=1) & target.notna()
        y = target[ok] * PERCENT_SQ
        family = families.Gamma(families.links.Log())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = GLM(y, X_all[ok], family=family).fit(start_params=start, maxiter=100)
        start = fit.params.to_numpy()
        pieces.append(fit.predict(X_all.loc[block]) / PERCENT_SQ)
    return pd.concat(pieces).rename("har") if pieces else pd.Series(dtype=float, name="har")


def full_sample_coefficients(features: pd.DataFrame, target: pd.Series) -> pd.Series:
    """One fit on all data, for the paper's coefficient table."""
    X = add_constant(features[HAR], has_constant="add")
    ok = X.notna().all(axis=1) & target.notna()
    family = families.Gamma(families.links.Log())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GLM(target[ok] * PERCENT_SQ, X[ok], family=family).fit().params
