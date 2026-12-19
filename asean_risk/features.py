"""Inputs ("features") for the HAR and LightGBM models.

Every feature at origin t uses only information available at the end of
trading day t (EVALUATION_DESIGN.md, section 3):

* the market's own returns and high/low/open/close up to day t;
* other ASEAN markets' data up to day t: all six close within about 2.5 hours
  of each other on the same calendar day, before any of them reopens;
* the VIX only up to the *previous* US trading day: US markets close after
  Asia, so on Asian date t the US day t hasn't finished yet.

tests/test_features.py checks this by changing data after day t.

Variances are in log-return^2 units and enter as logarithms: volatility
spans orders of magnitude between calm and crisis, and logs make a doubling
look the same at any level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .baselines import ewma_variance
from .evaluate import realized_variance
from .range_vol import gk_yang_zhang
from .walkforward import target_end_dates

FLOOR = 1e-8  # (0.01%)^2: stops log(0) on days with no price movement

OWN = ["rk_d", "rk_w", "rk_m", "rs_w", "rs_m", "abs_ret", "ret", "ret_w", "semi_down_w", "ewma"]
CROSS = ["region_w", "vix", "vix_chg"]
HAR = ["rk_d", "rk_w", "rk_m"]


def _log(x: pd.Series) -> pd.Series:
    return np.log(np.maximum(x, FLOOR))


def own_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features from one market's own prices. df comes from load_market()."""
    r = df["log_return"]
    r2 = r**2
    yz = gk_yang_zhang(df)
    return pd.DataFrame({
        # HAR components: range-based variance over a day, a week, a month (Corsi, 2009)
        "rk_d": _log(yz),
        "rk_w": _log(yz.rolling(5).mean()),
        "rk_m": _log(yz.rolling(22).mean()),
        # the same from squared close-to-close returns (these include the overnight gap)
        "rs_w": _log(r2.rolling(5).mean()),
        "rs_m": _log(r2.rolling(22).mean()),
        # direction matters too: falls raise volatility more than rises (leverage effect)
        "abs_ret": r.abs(),
        "ret": r,
        "ret_w": r.rolling(5).sum(),
        "semi_down_w": _log((r2 * (r < 0)).rolling(5).mean()),
        # the benchmark's own forecast, so the model can learn corrections to it
        "ewma": _log(ewma_variance(r)),
    }, index=df.index)


def asof(values: pd.Series, dates: pd.DatetimeIndex, strictly_before: bool = False) -> pd.Series:
    """For each date in `dates`, the latest value of `values` dated on (or strictly before) it."""
    left = pd.DataFrame({"date": dates})
    right = values.dropna().rename("value").rename_axis("vdate").reset_index()
    merged = pd.merge_asof(left, right, left_on="date", right_on="vdate",
                           allow_exact_matches=not strictly_before)
    return pd.Series(merged["value"].to_numpy(), index=dates)


def cross_features(key: str, own: dict[str, pd.DataFrame], vix: pd.DataFrame) -> pd.DataFrame:
    """Regional spillover and global fear features for market `key`, on its own dates."""
    dates = own[key].index
    others = [asof(own[j]["rk_w"], dates) for j in own if j != key]
    log_vix = np.log(vix["close"])
    return pd.DataFrame({
        # average weekly range-variance of the other ASEAN markets, as of day t
        "region_w": pd.concat(others, axis=1).mean(axis=1),
        # VIX from US trading days strictly before t
        "vix": asof(log_vix, dates, strictly_before=True),
        "vix_chg": asof(log_vix.diff(5), dates, strictly_before=True),
    }, index=dates)


def build_panel(data: dict[str, pd.DataFrame], vix: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """All markets stacked into one table, one row per (market, origin date).

    Columns: market, date, the features, `y` (the h-day realised variance
    target), `target_end` (date of day t+h, for purging) and `n_hist` (number
    of returns available up to t).
    """
    own = {k: own_features(df) for k, df in data.items()}
    frames = []
    for k, df in data.items():
        f = own[k].join(cross_features(k, own, vix))
        f["y"] = realized_variance(df["log_return"], horizon)
        f["target_end"] = target_end_dates(df.index, horizon)
        f["n_hist"] = np.arange(1, len(df) + 1)
        f["market"] = k
        frames.append(f.rename_axis("date").reset_index())
    panel = pd.concat(frames, ignore_index=True)
    panel["market"] = pd.Categorical(panel["market"], categories=list(data))
    return panel
