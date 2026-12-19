"""Tests for range estimators, evaluation statistics, VaR backtests and GARCH. No internet needed."""

import numpy as np
import pandas as pd
import pytest

from asean_risk import garch, garch_mle, range_vol, risk
from asean_risk.evaluate import diebold_mariano, newey_west_lag, score
from asean_risk.walkforward import refit_schedule, trainable


def simulate_garch(n=1500, omega=0.02, alpha=0.08, beta=0.9, seed=1):
    """Percent returns from a GARCH(1,1) with normal shocks, on business days from 2001."""
    rng = np.random.default_rng(seed)
    r, s2 = np.empty(n), omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + alpha * r[t] ** 2 + beta * s2
    return pd.Series(r, index=pd.bdate_range("2001-01-01", periods=n))


# ---------------------------------------------------------------- range estimators

def ohlc(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                        index=pd.bdate_range("2024-01-01", periods=len(rows)))


def test_parkinson_by_hand():
    df = ohlc([(100, 110, 100, 105)])
    assert range_vol.parkinson(df).iloc[0] == pytest.approx(np.log(1.1) ** 2 / (4 * np.log(2)))


def test_garman_klass_by_hand_and_flat_day():
    df = ohlc([(100, 110, 100, 105), (100, 100, 100, 100)])
    gk = range_vol.garman_klass(df)
    expected = 0.5 * np.log(1.1) ** 2 - (2 * np.log(2) - 1) * np.log(1.05) ** 2
    assert gk.iloc[0] == pytest.approx(expected)
    assert gk.iloc[1] == 0


def test_garman_klass_never_negative_on_valid_rows():
    rng = np.random.default_rng(0)
    low = 100 + rng.random(500)
    high = low * (1 + rng.random(500) * 0.05)
    o = low + (high - low) * rng.random(500)
    c = low + (high - low) * rng.random(500)
    df = ohlc(list(zip(o, high, low, c)))
    assert (range_vol.garman_klass(df) >= -1e-15).all()


def test_yang_zhang_adds_the_overnight_jump():
    df = ohlc([(100, 101, 99, 100), (102, 103, 101, 102)])  # opens 2% above yesterday's close
    yz = range_vol.gk_yang_zhang(df)
    assert np.isnan(yz.iloc[0])
    assert yz.iloc[1] == pytest.approx(np.log(1.02) ** 2 + range_vol.garman_klass(df).iloc[1])


# ---------------------------------------------------------------- Diebold-Mariano and score

def test_newey_west_lag():
    assert newey_west_lag(100, 5) == 4      # max(h-1, floor(4 * 1)) = 4
    assert newey_west_lag(4000, 1) == 9     # floor(4 * 40^(2/9)) = 9


def test_dm_identical_forecasts():
    loss = pd.Series(np.random.default_rng(0).random(500))
    assert diebold_mariano(loss, loss, 5) == (0.0, 1.0)


def test_dm_detects_a_clearly_better_model():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.random(2000))
    stat, p = diebold_mariano(base, base + 0.1 + 0.05 * rng.standard_normal(2000), 5)
    assert stat < 0 and p < 1e-6
    stat, p = diebold_mariano(base, base + 0.05 * rng.standard_normal(2000), 5)  # no real difference
    assert p > 0.01


def test_score_against_a_benchmark():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rv = pd.Series(np.random.default_rng(1).gamma(2, 1e-4, 300), index=idx)
    f = pd.DataFrame({"bench": rv.mean(), "perfect": rv, "low": rv.mean() / 3}, index=idx)
    table = score(f, rv, 5, benchmark="bench")
    assert table.loc["bench", "dQLIKE"] == 0 and np.isnan(table.loc["bench", "DM_p"])
    assert table.loc["perfect", "dQLIKE"] < 0
    assert table.loc["low", "dQLIKE"] > 0  # under-forecasting risk is punished
    assert table.attrs["n"] == 300


# ---------------------------------------------------------------- VaR backtests

def test_standardized_t_quantile_is_wider_in_the_tail():
    assert risk.standardized_quantile(0.01) == pytest.approx(-2.3263, abs=1e-4)
    assert risk.standardized_quantile(0.01, 4.0) < risk.standardized_quantile(0.01)


def test_hits_and_var():
    idx = pd.bdate_range("2024-01-01", periods=3)
    var = risk.value_at_risk(pd.Series([1e-4] * 3, index=idx), 0.05)  # sigma = 1%
    assert var.iloc[0] == pytest.approx(0.01 * 1.6449, abs=1e-6)
    h = risk.hits(pd.Series([-0.02, 0.0, -0.01], index=idx), var)
    assert h.tolist() == [1, 0, 0]


def test_kupiec():
    exact = pd.Series([1] * 10 + [0] * 990)
    assert risk.kupiec(exact, 0.01) == (pytest.approx(0.0, abs=1e-9), pytest.approx(1.0))
    lr, p = risk.kupiec(pd.Series([1] * 20 + [0] * 980), 0.01)
    assert lr == pytest.approx(7.83, abs=0.01) and p < 0.01


def test_christoffersen_spots_clustered_hits():
    spread = np.zeros(1000, dtype=int)
    spread[::50] = 1                       # 20 isolated hits
    clustered = np.zeros(1000, dtype=int)
    for start in range(0, 1000, 200):      # 5 clusters of 4 hits in a row
        clustered[start:start + 4] = 1
    _, p_spread = risk.christoffersen(pd.Series(spread))
    _, p_clustered = risk.christoffersen(pd.Series(clustered))
    assert p_spread > 0.05 and p_clustered < 0.001


# ---------------------------------------------------------------- walk-forward helpers

def test_refit_schedule_monthly_and_yearly():
    idx = pd.bdate_range("2020-01-01", "2021-12-31")
    monthly = refit_schedule(idx, "2020-03-15", "MS")
    assert monthly[0][0] == pd.Timestamp("2020-03-16") and len(monthly) == 22
    yearly = refit_schedule(idx, "2020-01-01", "YS")
    assert [b[0].year for b in yearly] == [2020, 2021]


def test_trainable_purges_overlapping_targets():
    idx = pd.bdate_range("2024-01-01", periods=20)
    ok = trainable(idx, horizon=5, refit_date=idx[10])
    # row 4's target covers rows 5..9, which ends before row 10: allowed; row 5's ends at row 10: purged
    assert ok.iloc[4] and not ok.iloc[5]
    assert not ok.iloc[-5:].any()


# ---------------------------------------------------------------- GARCH

def test_own_mle_matches_arch():
    r = simulate_garch(2000)
    own = garch_mle.fit(r.to_numpy())
    lib = garch.fit_full(r / 100, "garch_n").params
    assert own["converged"]
    assert own["alpha"] == pytest.approx(lib["alpha[1]"], abs=0.005)
    assert own["beta"] == pytest.approx(lib["beta[1]"], abs=0.005)


def test_garch_walk_forward_has_no_look_ahead():
    r = simulate_garch(1300) / 100
    first = r.index[1000]
    base = garch.walk_forward(r, "gjr_t", first_origin=first, min_obs=500)
    t = r.index[1100]
    changed = r.copy()
    changed.loc[changed.index > t] *= 5
    moved = garch.walk_forward(changed, "gjr_t", first_origin=first, min_obs=500)
    pd.testing.assert_frame_equal(base.loc[:t], moved.loc[:t])
    assert not np.allclose(base.loc[t:].iloc[1:]["h1"], moved.loc[t:].iloc[1:]["h1"])


def test_garch_forecasts_mean_revert():
    """GARCH's 5-day forecast lies between 5 x the 1-day forecast and 5 x the long-run variance."""
    r = simulate_garch(1300) / 100
    fc = garch.walk_forward(r, "garch_n", first_origin=r.index[1000], min_obs=500)
    long_run = 5 * 0.02 / (1 - 0.08 - 0.9) / 1e4
    lo = np.minimum(5 * fc["h1"], long_run) * 0.8
    hi = np.maximum(5 * fc["h1"], long_run) * 1.2
    assert ((fc["hH"] > lo) & (fc["hH"] < hi)).mean() > 0.95
