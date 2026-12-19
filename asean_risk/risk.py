"""Value-at-Risk from volatility forecasts, and tests of whether it is honest.

What VaR means
--------------
"The 1-day 99% VaR is 3%" means: on 99 days out of 100, the index should not
fall by more than 3% in a day. A day when it does is a *hit* (or breach).

With a zero mean and a variance forecast sigma^2_{t+1}, the return is
r_{t+1} = sigma_{t+1} * z with z a standardised shock (mean 0, variance 1), so

    VaR_{t+1} = -q_alpha * sigma_{t+1}

where q_alpha is the alpha-quantile of z (negative: q_0.01 = -2.33 for a
normal). Fat tails matter here: under a Student-t with nu degrees of freedom,
the standardised quantile is t_nu^{-1}(alpha) * sqrt((nu - 2) / nu), which is
further from zero at alpha = 1% when nu is small.

Is the VaR honest? Two backtests
--------------------------------
Kupiec (1995), unconditional coverage: with n days and x hits, is the hit rate
x/n consistent with alpha? Likelihood ratio, chi-squared with 1 degree of
freedom under the null:

    LR_uc = -2 ln[ (1-alpha)^(n-x) alpha^x ] + 2 ln[ (1-p)^(n-x) p^x ],  p = x/n

Christoffersen (1998), independence: hits should not come in clusters. If a
hit today makes a hit tomorrow more likely, the model reacts too slowly to
rising risk. With n_ij = number of days in state i followed by state j
(0 = no hit, 1 = hit), compare one hit probability with two
(pi_01 after a calm day, pi_11 after a hit):

    LR_ind = -2 ln[ (1-pi)^(n00+n10) pi^(n01+n11) ]
             + 2 ln[ (1-pi01)^n00 pi01^n01 (1-pi11)^n10 pi11^n11 ]

also chi-squared(1). Small p-values reject the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def standardized_quantile(alpha: float, nu: float | np.ndarray | None = None) -> float | np.ndarray:
    """alpha-quantile of a mean-0, variance-1 shock: normal, or Student-t if nu is given."""
    if nu is None:
        return stats.norm.ppf(alpha)
    nu = np.asarray(nu, dtype=float)
    return stats.t.ppf(alpha, nu) * np.sqrt((nu - 2) / nu)


def value_at_risk(sigma2: pd.Series, alpha: float, nu: pd.Series | None = None) -> pd.Series:
    """1-day VaR as a positive loss (in log-return units) from 1-day variance forecasts."""
    q = standardized_quantile(alpha, None if nu is None else nu.reindex(sigma2.index).to_numpy())
    return pd.Series(-q * np.sqrt(sigma2.to_numpy()), index=sigma2.index, name=f"var_{alpha}")


def hits(next_return: pd.Series, var: pd.Series) -> pd.Series:
    """1 where the next day's loss exceeded the VaR (return below -VaR), else 0.

    `next_return` must be aligned to the forecast origin: r_{t+1} stored at t.
    """
    both = pd.concat([next_return, var], axis=1, keys=["r", "var"]).dropna()
    return (both["r"] < -both["var"]).astype(int)


def _xlogy(x: float, y: float) -> float:
    """x * ln(y), with 0 * ln(0) = 0."""
    return 0.0 if x == 0 else x * np.log(y)


def kupiec(hit: pd.Series, alpha: float) -> tuple[float, float]:
    """Kupiec unconditional coverage test. Returns (LR statistic, p-value)."""
    n, x = len(hit), int(hit.sum())
    p = x / n
    log_null = _xlogy(n - x, 1 - alpha) + _xlogy(x, alpha)
    log_alt = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    lr = -2 * (log_null - log_alt)
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen(hit: pd.Series) -> tuple[float, float]:
    """Christoffersen independence test. Returns (LR statistic, p-value).

    Returns (nan, nan) when there are no hits or no hit is followed by a day.
    """
    h = hit.to_numpy(dtype=int)
    prev, nxt = h[:-1], h[1:]
    n00 = int(((prev == 0) & (nxt == 0)).sum())
    n01 = int(((prev == 0) & (nxt == 1)).sum())
    n10 = int(((prev == 1) & (nxt == 0)).sum())
    n11 = int(((prev == 1) & (nxt == 1)).sum())
    if n01 + n11 == 0 or n10 + n11 == 0:
        return float("nan"), float("nan")
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    pi01 = n01 / (n00 + n01)
    pi11 = n11 / (n10 + n11)
    log_null = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    log_alt = _xlogy(n00, 1 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11)
    lr = -2 * (log_null - log_alt)
    return float(lr), float(stats.chi2.sf(lr, 1))


def backtest(next_return: pd.Series, var: pd.Series, alpha: float) -> dict:
    """Hit rate plus both tests for one VaR series."""
    hit = hits(next_return, var)
    lr_uc, p_uc = kupiec(hit, alpha)
    lr_ind, p_ind = christoffersen(hit)
    return {
        "days": len(hit),
        "hits": int(hit.sum()),
        "hit_rate_%": 100 * hit.mean(),
        "expected_%": 100 * alpha,
        "kupiec_p": p_uc,
        "christoffersen_p": p_ind,
    }
