"""Baseline volatility forecasts: historical (rolling window) and EWMA.

Every later model (GARCH, LightGBM, LSTM) has to beat these to be worth its
complexity.

Timing rule used everywhere in this project
-------------------------------------------
A forecast stored at date t uses returns up to and including day t only, and
predicts the variance of the NEXT day's return, r_{t+1}. Nothing after day t
is ever used, so there is no look-ahead. tests/test_baselines.py checks this
by changing future returns and confirming the forecasts do not move.

Why "variance = average of squared returns" with no mean subtracted
-------------------------------------------------------------------
Variance is E[(r - mu)^2]. For daily index returns mu is tiny (about 0.03% a
day) next to the typical move (about 1%), and estimating mu adds noise, so
the standard choice (RiskMetrics, and most volatility research) is to treat
mu as 0. Then the variance is simply E[r^2].

Variances here are daily, in squared log-return units. to_annual_vol() turns
them into the familiar "annual volatility in %" for charts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _check(returns: pd.Series) -> None:
    if returns.isna().any():
        raise ValueError(
            "returns contain NaN. Use one market's series from load_market(), "
            "or call .dropna() on a column of load_returns()."
        )


def historical_variance(returns: pd.Series, window: int = 21) -> pd.Series:
    """Rolling-window forecast: the average of the last `window` squared returns.

        sigma^2_{t+1|t} = (1/n) * sum_{i=0}^{n-1} r_{t-i}^2,   n = window

    Every day in the window gets the same weight 1/n, and a day drops out
    completely after n days. Common windows: 21 (a month), 63 (a quarter),
    252 (a year). The first window-1 values are NaN.
    """
    _check(returns)
    return (returns**2).rolling(window, min_periods=window).mean().rename(f"hist_{window}")


def ewma_variance(returns: pd.Series, lam: float = 0.94, init_window: int = 21) -> pd.Series:
    """Exponentially weighted moving average (RiskMetrics, 1996).

        sigma^2_{t+1|t} = lam * sigma^2_{t|t-1} + (1 - lam) * r_t^2

    Unrolled, the weight on the return k days ago is (1 - lam) * lam^k, so
    weights fade smoothly instead of falling off a cliff as in the rolling
    window. lam = 0.94 is RiskMetrics' value for daily data; a return's weight
    halves about every 11 days (0.94^11 is about 0.5).

    The recursion needs a starting value: we use the average of the first
    `init_window` squared returns. Its influence shrinks by lam each day
    (0.94^100 is about 0.002), so drop the first ~100 values before evaluating;
    compare_models() does that automatically by using only dates where every
    model has a forecast.
    """
    _check(returns)
    if not 0 < lam < 1:
        raise ValueError("lam must be between 0 and 1")
    r = returns.to_numpy(dtype=float)
    out = np.full(len(r), np.nan)
    if len(r) >= init_window:
        var = np.mean(r[:init_window] ** 2)  # forecast made at the end of day init_window-1
        out[init_window - 1] = var
        for t in range(init_window, len(r)):
            var = lam * var + (1 - lam) * r[t] ** 2
            out[t] = var
    return pd.Series(out, index=returns.index, name=f"ewma_{lam}")


def to_annual_vol(daily_variance: pd.Series | float) -> pd.Series | float:
    """Daily variance -> annualised volatility in percent: 100 * sqrt(252 * var).

    Uses the square-root-of-time rule, which assumes returns are uncorrelated
    from day to day: then variances add up, so 252 days have 252 times the
    variance, and the standard deviation grows with sqrt(252).
    """
    return 100 * np.sqrt(TRADING_DAYS * daily_variance)
