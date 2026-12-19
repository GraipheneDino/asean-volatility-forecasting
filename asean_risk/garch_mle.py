"""GARCH(1,1) by maximum likelihood, written out by hand.

garch.py uses the `arch` library. This file does the same estimation from
first principles, so every step can be followed and checked; the test suite
confirms that both give the same parameters.

The likelihood
--------------
Model: r_t = sigma_t z_t with z_t ~ N(0, 1), and

    sigma^2_t = omega + alpha r^2_{t-1} + beta sigma^2_{t-1}

Given the past, r_t is normal with mean 0 and variance sigma^2_t, so its
density is

    f(r_t) = exp(-r_t^2 / (2 sigma^2_t)) / sqrt(2 pi sigma^2_t)

The returns are not independent (sigma^2_t depends on the past), but the
joint density still factorises into these conditional densities, one per day.
Taking logs turns the product into a sum:

    log L(omega, alpha, beta) = -1/2 * sum_t [ ln(2 pi) + ln sigma^2_t + r_t^2 / sigma^2_t ]

Maximum likelihood picks the (omega, alpha, beta) that make the observed
returns most probable, i.e. maximise log L. There is no formula for the
answer, so a numerical optimiser searches for it.

Constraints
-----------
omega > 0, alpha >= 0, beta >= 0 keep the variance positive. alpha + beta < 1
makes the process "covariance stationary": the long-run variance
omega / (1 - alpha - beta) exists, and shocks fade.

Starting the recursion
----------------------
sigma^2_1 needs a sigma^2_0 and an r^2_0 that we don't have. Like `arch`, we
use a "backcast": a weighted average of the first 75 squared returns with
weights proportional to 0.94^i.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def backcast(r: np.ndarray) -> float:
    n = min(75, len(r))
    w = 0.94 ** np.arange(n)
    return float(np.sum(w / w.sum() * r[:n] ** 2))


def conditional_variance(params: np.ndarray, r: np.ndarray) -> np.ndarray:
    """sigma^2_t for every t, from the recursion."""
    omega, alpha, beta = params
    sigma2 = np.empty(len(r))
    start = backcast(r)
    sigma2[0] = omega + alpha * start + beta * start
    for t in range(1, len(r)):
        sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2


def log_likelihood(params: np.ndarray, r: np.ndarray) -> float:
    sigma2 = conditional_variance(params, r)
    return float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + r**2 / sigma2))


def fit(r: np.ndarray) -> dict:
    """Estimate (omega, alpha, beta) for returns r (use percent returns, as in garch.py).

    Returns the parameters, the maximised log-likelihood and whether the
    optimiser reported success.
    """
    r = np.asarray(r, dtype=float)
    var = r.var()
    x0 = np.array([0.05 * var, 0.10, 0.85])  # alpha+beta = 0.95: typical for daily stock returns
    result = minimize(
        lambda p: -log_likelihood(p, r),
        x0,
        method="SLSQP",
        bounds=[(1e-8 * var, 10 * var), (0.0, 1.0), (0.0, 1.0)],
        constraints=[{"type": "ineq", "fun": lambda p: 0.9999 - p[1] - p[2]}],  # alpha + beta < 1
        options={"maxiter": 500, "ftol": 1e-10},
    )
    omega, alpha, beta = result.x
    return {
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "loglik": -result.fun,
        "converged": bool(result.success),
    }
