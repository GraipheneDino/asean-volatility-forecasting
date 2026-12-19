"""Score volatility forecasts against what actually happened.

The target
----------
True volatility can't be observed, so we compare forecasts with a proxy:
the realised variance over the next h trading days,

    RV_{t,h} = r_{t+1}^2 + r_{t+2}^2 + ... + r_{t+h}^2

stored at date t, the same date as the forecast it is compared with. A single
squared return is a very noisy proxy (one calm day in a turbulent week gives
nearly 0), so h = 5 (a trading week) is the default.

Range-based estimators (Parkinson, Garman-Klass) would be less noisy, but on
these markets they miss the overnight gap and capture only 45-80% of the
close-to-close variance: a biased proxy, so they are not used as the target
(see range_vol.py and EVALUATION_DESIGN.md).

Multi-day forecasts
-------------------
Functions here take h-day variance forecasts. For historical and EWMA models
the h-day forecast is h times the 1-day forecast: they predict the same
variance for every future day. GARCH does not: it pulls the forecast back
towards the long-run average as the horizon grows ("mean reversion"), so its
h-day forecast is computed by its own formula (garch.py).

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
Because of that free constant, only *differences* in QLIKE between models
mean something; that is how results are reported.

Is a difference real? The Diebold-Mariano test
-----------------------------------------------
Model A beats model B on average over thousands of days, but the gap could be
luck. Diebold and Mariano (1995) test whether the mean loss difference
d_t = L_A,t - L_B,t is zero:

    DM = mean(d) / sqrt( Var_hat(mean(d)) )   ~ N(0, 1) when there is no difference

The variance of mean(d) must allow for d_t being correlated over time:
5-day targets overlap (the windows for t and t+1 share 4 days) and volatility
clusters. The Newey-West estimator does this by adding weighted
autocovariances of d up to a lag L.

Lower is better for both losses. All variances are reported in %^2 (returns
multiplied by 100), so the numbers are readable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PERCENT_SQ = 100.0**2  # daily variance in log-return^2 -> %^2


def realized_variance(returns: pd.Series, horizon: int = 5) -> pd.Series:
    """Sum of the next `horizon` squared returns, stored at the forecast date t.

    The last `horizon` dates are NaN: their future hasn't happened yet.
    """
    # rolling(h).sum() at date t+h is r_{t+1}^2 + ... + r_{t+h}^2; shift(-h) moves it back to t.
    return (returns**2).rolling(horizon).sum().shift(-horizon).rename(f"rv_{horizon}d")


def qlike_losses(forecast: pd.Series, realized: pd.Series) -> pd.Series:
    """QLIKE loss on each date: RV/F + ln F."""
    if (forecast <= 0).any():
        raise ValueError("QLIKE needs strictly positive forecasts")
    return realized / forecast + np.log(forecast)


def mse(forecast: pd.Series, realized: pd.Series) -> float:
    return float(np.mean((realized - forecast) ** 2))


def qlike(forecast: pd.Series, realized: pd.Series) -> float:
    return float(np.mean(qlike_losses(forecast, realized)))


def newey_west_lag(n: int, horizon: int) -> int:
    """Lag for the Newey-West variance: at least h-1 (overlapping targets),
    and at least the common rule of thumb floor(4 (n/100)^(2/9))."""
    return max(horizon - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, horizon: int = 1) -> tuple[float, float]:
    """Diebold-Mariano test of equal average loss. Returns (statistic, two-sided p-value).

    A negative statistic means model A has the lower loss (is better).
    Uses the Newey-West (Bartlett kernel) variance with lag newey_west_lag().
    """
    d = (loss_a - loss_b).dropna().to_numpy(dtype=float)
    n = len(d)
    if n < 10:
        raise ValueError("too few dates for a Diebold-Mariano test")
    dbar = d.mean()
    u = d - dbar
    lag = newey_west_lag(n, horizon)
    long_run_var = u @ u / n
    for k in range(1, lag + 1):
        long_run_var += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    if long_run_var <= 0:  # identical forecasts: no difference to test
        return 0.0, 1.0
    stat = dbar / np.sqrt(long_run_var / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def score(
    forecasts: pd.DataFrame,
    realized: pd.Series,
    horizon: int,
    benchmark: str | None = None,
) -> pd.DataFrame:
    """Score h-day variance forecasts (one column per model) against realised variance.

    Every model is scored on exactly the same dates: those where all models
    have a forecast and the target is known.

    Columns:
      QLIKE, MSE   losses (variances in %^2), lower is better
      bias_%       mean forecast / mean realised - 1; positive = over-predicts risk
    and, if a benchmark column is named:
      dQLIKE       QLIKE minus the benchmark's; negative = better than the benchmark
      MSE_ratio    MSE / benchmark MSE; below 1 = better
      DM_stat, DM_p   Diebold-Mariano test on the QLIKE losses against the benchmark
    """
    table = forecasts.join(realized.rename("__realized"), how="inner").dropna() * PERCENT_SQ
    if table.empty:
        raise ValueError("no dates where every model and the target are available")
    rv = table.pop("__realized")

    losses = {name: qlike_losses(table[name], rv) for name in table.columns}
    rows = {}
    for name in table.columns:
        row = {
            "QLIKE": float(losses[name].mean()),
            "MSE": mse(table[name], rv),
            "bias_%": 100 * (table[name].mean() / rv.mean() - 1),
        }
        if benchmark:
            row["dQLIKE"] = row["QLIKE"] - float(losses[benchmark].mean())
            row["MSE_ratio"] = row["MSE"] / mse(table[benchmark], rv)
            if name == benchmark:
                row["DM_stat"], row["DM_p"] = np.nan, np.nan
            else:
                row["DM_stat"], row["DM_p"] = diebold_mariano(losses[name], losses[benchmark], horizon)
        rows[name] = row
    out = pd.DataFrame(rows).T
    out.attrs.update(n=len(table), first=table.index[0], last=table.index[-1], horizon=horizon)
    return out


def compare_models(
    returns: pd.Series,
    forecasts: dict[str, pd.Series],
    horizon: int = 5,
    start: str | None = None,
) -> pd.DataFrame:
    """Score one-day-ahead forecasts from flat-term-structure models (historical, EWMA)
    at an h-day horizon, by multiplying them by h. Columns: MSE, QLIKE, bias_%.

    `start` limits scoring to dates on or after it (forecasts may still use
    earlier data).
    """
    table = pd.DataFrame({name: f * horizon for name, f in forecasts.items()})
    if start:
        table = table.loc[start:]
    out = score(table, realized_variance(returns, horizon), horizon)
    return out[["MSE", "QLIKE", "bias_%"]]
