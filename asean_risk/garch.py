"""GARCH-family forecasts, refitted monthly in a walk-forward loop.

GARCH(1,1) (Bollerslev, 1986)
-----------------------------
    r_t = sigma_t * z_t,      z_t ~ i.i.d. with mean 0 and variance 1
    sigma^2_{t+1} = omega + alpha * r_t^2 + beta * sigma^2_t

Compare EWMA: sigma^2_{t+1} = lambda sigma^2_t + (1 - lambda) r_t^2. GARCH
adds the constant omega and lets the data choose alpha and beta. If
alpha + beta < 1, the variance is pulled back towards a long-run level

    sigma_bar^2 = omega / (1 - alpha - beta)

and k steps ahead the forecast is (taking expectations of the recursion)

    E_t[sigma^2_{t+k}] = sigma_bar^2 + (alpha + beta)^(k-1) (sigma^2_{t+1} - sigma_bar^2)

so a shock fades at rate alpha + beta, the *persistence*. Its half-life is
ln(0.5) / ln(alpha + beta) days. EWMA is the special case omega = 0,
alpha + beta = 1: shocks never fade, so its forecast is flat at every horizon.

GJR-GARCH (Glosten, Jagannathan and Runkle, 1993)
-------------------------------------------------
    sigma^2_{t+1} = omega + (alpha + gamma * 1[r_t < 0]) r_t^2 + beta sigma^2_t

gamma > 0 means a fall raises next-day volatility more than a rise of the
same size: the "leverage effect" seen in almost every stock market.

Student-t errors
----------------
z_t can follow a standardised Student-t with nu degrees of freedom instead of
a normal: fat tails, as notebook 01 showed the data has. nu is estimated too.

Estimation and the walk-forward
-------------------------------
Parameters are estimated by maximum likelihood with the `arch` library
(garch_mle.py re-does GARCH(1,1) by hand as a check). Returns are multiplied
by 100 first, because the optimiser is more reliable when the numbers are
around 1 rather than 0.0001. Each month the model is refitted on all returns
before that month (expanding window), then forecasts are made daily with
those parameters, using each day's new return. The forecast stored at date t
uses the return of day t and nothing later (tests/test_models.py checks).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from .walkforward import refit_schedule

# name -> (o, distribution): o = 1 adds the GJR asymmetric term
VARIANTS: dict[str, tuple[int, str]] = {
    "garch_n": (0, "normal"),
    "garch_t": (0, "t"),
    "gjr_n": (1, "normal"),
    "gjr_t": (1, "t"),
}

MIN_OBS = 750  # about 3 years of history before the first fit


def _model(returns_pct: pd.Series, variant: str):
    o, dist = VARIANTS[variant]
    return arch_model(returns_pct, mean="Zero", vol="GARCH", p=1, o=o, q=1, dist=dist, rescale=False)


def fit_full(returns: pd.Series, variant: str):
    """One fit on the whole series (for the parameter table in the paper)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _model(100 * returns, variant).fit(disp="off")


def walk_forward(
    returns: pd.Series,
    variant: str,
    first_origin: str,
    horizon: int = 5,
    min_obs: int = MIN_OBS,
) -> pd.DataFrame:
    """Monthly-refitted forecasts for every origin from first_origin on.

    Returns a DataFrame indexed by origin date with columns
      h1     1-day variance forecast for day t+1 (log-return^2 units)
      hH     sum of the 1..horizon-day forecasts: the h-day variance forecast
      nu     Student-t degrees of freedom (NaN for normal models)
    Blocks before the market has min_obs days of history are skipped.
    """
    r_pct = 100 * returns
    pieces = []
    start_values = None
    failures = 0
    for block in refit_schedule(r_pct.index, first_origin, "MS"):
        n_train = int(r_pct.index.searchsorted(block[0]))  # observations strictly before the block
        if n_train < min_obs:
            continue
        end = int(r_pct.index.get_loc(block[-1])) + 1      # data up to the block's last origin
        model = _model(r_pct.iloc[:end], variant)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = model.fit(last_obs=n_train, disp="off", starting_values=start_values,
                            options={"maxiter": 1000})
            if res.convergence_flag != 0 and start_values is not None:
                # keep last month's parameters rather than trust a failed optimisation
                failures += 1
                res = model.fix(start_values, last_obs=n_train)
            else:
                start_values = res.params.to_numpy()
            fc = res.forecast(horizon=horizon, start=block[0], reindex=False)
        var = fc.variance.loc[block] / 1e4  # back from %^2 to log-return^2
        piece = pd.DataFrame({"h1": var["h.1"], "hH": var.sum(axis=1)}, index=block)
        piece["nu"] = float(res.params["nu"]) if "nu" in res.params else np.nan
        pieces.append(piece)
    out = pd.concat(pieces) if pieces else pd.DataFrame(columns=["h1", "hH", "nu"])
    out.attrs["failed_fits"] = failures
    return out


def parameter_table(returns: pd.Series, variant: str) -> dict:
    """Full-sample parameters with persistence, half-life and long-run volatility."""
    res = fit_full(returns, variant)
    p = res.params
    alpha, beta = p["alpha[1]"], p["beta[1]"]
    gamma = p.get("gamma[1]", 0.0)
    # with symmetric shocks, a negative return happens half the time, so gamma counts half
    persistence = alpha + beta + gamma / 2
    # At persistence ~1 shocks never fade ("integrated GARCH"): there is no long-run
    # level to report, and a half-life in the thousands of days means nothing.
    stationary = persistence < 0.999
    long_run_var = p["omega"] / (1 - persistence) if stationary else np.nan
    return {
        "omega": p["omega"], "alpha": alpha, "gamma": gamma, "beta": beta,
        "nu": p.get("nu", np.nan),
        "persistence": persistence,
        "half_life_days": np.log(0.5) / np.log(persistence) if stationary else np.nan,
        "long_run_vol_%": np.sqrt(252 * long_run_var) if stationary else np.nan,
        "loglik": res.loglikelihood,
    }
