"""Range-based estimators of one day's variance, from open, high, low and close.

A close-to-close squared return uses one number per day. The day's high and
low say how far the price wandered in between, so they carry extra
information about volatility. All formulas assume a price that moves like a
random walk with no drift during the day.

    Parkinson (1980):     sigma^2 = (ln(H/L))^2 / (4 ln 2)
    Garman-Klass (1980):  sigma^2 = 0.5 (ln(H/L))^2 - (2 ln 2 - 1) (ln(C/O))^2
    Garman-Klass with Yang-Zhang's overnight term (2000):
                          sigma^2 = (ln(O_t / C_{t-1}))^2 + Garman-Klass

Where the 4 ln 2 comes from: for a driftless random walk with daily variance
sigma^2, the expected squared log-range is E[(ln H/L)^2] = 4 ln 2 * sigma^2.
Dividing by 4 ln 2 makes the estimator unbiased.

Why the overnight term matters here: Parkinson and Garman-Klass only see the
trading session. The jump between yesterday's close and today's open is
invisible to them. On these six markets that jump carries 19-39% of the
close-to-close variance, so plain Parkinson and Garman-Klass capture only
about 45-60% of it (notebook 02). That is why these estimators are used as
model *inputs*, where a constant bias does not matter, and not as the
evaluation target (see EVALUATION_DESIGN.md).

Garman-Klass can't go negative on clean data: the cleaning step guarantees
low <= open, close <= high, so |ln(C/O)| <= ln(H/L), and then
0.5 a^2 - 0.386 b^2 >= (0.5 - 0.386) a^2 >= 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LN2 = np.log(2.0)


def parkinson(df: pd.DataFrame) -> pd.Series:
    """Parkinson (1980) daily variance from the high-low range."""
    return (np.log(df["high"] / df["low"]) ** 2 / (4 * LN2)).rename("parkinson")


def garman_klass(df: pd.DataFrame) -> pd.Series:
    """Garman-Klass (1980) daily variance from open, high, low and close."""
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    return (0.5 * hl**2 - (2 * LN2 - 1) * co**2).rename("garman_klass")


def gk_yang_zhang(df: pd.DataFrame) -> pd.Series:
    """Garman-Klass plus the squared overnight return ln(O_t / C_{t-1}).

    The first row has no previous close, so it is NaN.
    """
    overnight = np.log(df["open"] / df["close"].shift(1))
    return (overnight**2 + garman_klass(df)).rename("gk_yz")


def all_estimators(df: pd.DataFrame) -> pd.DataFrame:
    """Squared return and the three range estimators side by side."""
    return pd.DataFrame({
        "squared_return": df["log_return"] ** 2,
        "parkinson": parkinson(df),
        "garman_klass": garman_klass(df),
        "gk_yz": gk_yang_zhang(df),
    })
