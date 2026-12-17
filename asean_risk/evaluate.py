"""Score volatility forecasts against what actually happened.

The target
----------
True volatility can't be observed, so we compare forecasts with a proxy:
the realised variance over the next h trading days,

    RV_{t,h} = r_{t+1}^2 + r_{t+2}^2 + ... + r_{t+h}^2

stored at date t, the same date as the forecast it is compared with. A single
squared return is a very noisy proxy (one calm day in a turbulent week gives
nearly 0), so h = 5 (a trading week) is the default.
Later, range-based estimators (Parkinson, Garman-Klass) can give a less noisy
proxy.

A one-day variance forecast becomes an h-day forecast by multiplying by h.
For historical and EWMA models that is the right answer: they predict the
same variance for every future day. GARCH will not: it pulls the forecast
back towards the long-run average as the horizon grows ("mean reversion").

The loss functions
------------------
MSE   = mean( (RV - F)^2 )
        Familiar, but dominated by a few crisis days: squaring a big
        variance miss makes it huge.

QLIKE = mean( RV / F + ln F )
        Penalises under-forecasting risk more than over-forecasting it,
        and is far less dominated by the extreme days. It is the loss you get
        from the Gaussian likelihood.

Patton (2011) showed these two are "robust": with a noisy but unbiased proxy
like RV, they still rank models the same way the true volatility would. Many
other losses (e.g. mean absolute error on volatility) do not have this
property, which is why the volatility literature reports these two. QLIKE is
often written RV/F - ln(RV/F) - 1, which is always >= 0; that differs from
the form above only by terms that don't depend on the forecast, so the model
ranking is identical, and the form above also works on days where RV = 0.

Lower is better for both. All variances are reported in %^2 (returns
multiplied by 100), so the numbers are readable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PERCENT_SQ = 100.0**2  # daily variance in log-return^2 -> %^2


def realized_variance(returns: pd.Series, horizon: int = 5) -> pd.Series:
    """Sum of the next `horizon` squared returns, stored at the forecast date t.

    The last `horizon` dates are NaN: their future hasn't happened yet.
    """
    # rolling(h).sum() at date t+h is r_{t+1}^2 + ... + r_{t+h}^2; shift(-h) moves it back to t.
    return (returns**2).rolling(horizon).sum().shift(-horizon).rename(f"rv_{horizon}d")


def mse(forecast: pd.Series, realized: pd.Series) -> float:
    return float(np.mean((realized - forecast) ** 2))


def qlike(forecast: pd.Series, realized: pd.Series) -> float:
    if (forecast <= 0).any():
        raise ValueError("QLIKE needs strictly positive forecasts")
    return float(np.mean(realized / forecast + np.log(forecast)))


def compare_models(
    returns: pd.Series,
    forecasts: dict[str, pd.Series],
    horizon: int = 5,
    start: str | None = None,
) -> pd.DataFrame:
    """Score one-day-ahead variance forecasts at an h-day horizon.

    Every model is scored on exactly the same dates: those where all models
    have a forecast and the target is known. Otherwise a model with a long
    warm-up (e.g. a 252-day window) would skip the volatile early years and
    look better than it is.

    `start` limits scoring to dates on or after it (forecasts may still use
    earlier data).

    Columns:
      MSE, QLIKE  losses, lower is better
      bias_%      mean forecast / mean realised - 1: a positive value means
                  the model over-predicts risk on average
    """
    table = pd.DataFrame({name: f * horizon for name, f in forecasts.items()})
    table["realized"] = realized_variance(returns, horizon)
    table = table.dropna() * PERCENT_SQ
    if start:
        table = table.loc[start:]
    if table.empty:
        raise ValueError("no dates where every model and the target are available")

    realized = table.pop("realized")
    rows = {
        name: {
            "MSE": mse(table[name], realized),
            "QLIKE": qlike(table[name], realized),
            "bias_%": 100 * (table[name].mean() / realized.mean() - 1),
        }
        for name in table.columns
    }
    out = pd.DataFrame(rows).T
    out.attrs.update(n=len(table), first=table.index[0], last=table.index[-1], horizon=horizon)
    return out
