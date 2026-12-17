"""Tests for the baseline forecasts and the evaluation code. No internet needed."""

import numpy as np
import pandas as pd
import pytest

from asean_risk.baselines import ewma_variance, historical_variance, to_annual_vol
from asean_risk.evaluate import compare_models, qlike, realized_variance


def series(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)), dtype=float)


@pytest.fixture
def random_returns():
    rng = np.random.default_rng(0)
    return series(rng.normal(0, 0.01, 400))


def test_historical_is_mean_of_last_n_squared_returns():
    r = series([0.01, -0.02, 0.03, -0.01])
    f = historical_variance(r, window=3)
    assert np.isnan(f.iloc[1])
    assert f.iloc[2] == pytest.approx((0.01**2 + 0.02**2 + 0.03**2) / 3)
    assert f.iloc[3] == pytest.approx((0.02**2 + 0.03**2 + 0.01**2) / 3)


def test_ewma_follows_the_recursion_by_hand():
    r = series([0.01, 0.03, -0.02, 0.01])
    f = ewma_variance(r, lam=0.9, init_window=2)
    seed = (0.01**2 + 0.03**2) / 2
    step = 0.9 * seed + 0.1 * 0.02**2
    assert np.isnan(f.iloc[0])
    assert f.iloc[1] == pytest.approx(seed)
    assert f.iloc[2] == pytest.approx(step)
    assert f.iloc[3] == pytest.approx(0.9 * step + 0.1 * 0.01**2)


def test_ewma_matches_pandas_ewm(random_returns):
    # pandas' ewm with adjust=False is the same recursion; seed it identically to compare.
    ours = ewma_variance(random_returns, lam=0.94, init_window=1)
    theirs = (random_returns**2).ewm(alpha=0.06, adjust=False).mean()
    pd.testing.assert_series_equal(ours, theirs, check_names=False)


def test_constant_returns_give_that_variance():
    r = series([0.02] * 50)
    assert ewma_variance(r).dropna().to_numpy() == pytest.approx(0.02**2)
    assert historical_variance(r, 10).dropna().to_numpy() == pytest.approx(0.02**2)


@pytest.mark.parametrize("model", [lambda r: historical_variance(r, 21), lambda r: ewma_variance(r)])
def test_no_look_ahead(random_returns, model):
    """Changing returns after day t must not change any forecast made at or before t."""
    t = 200
    changed = random_returns.copy()
    changed.iloc[t + 1:] *= 10
    before, after = model(random_returns), model(changed)
    pd.testing.assert_series_equal(before.iloc[: t + 1], after.iloc[: t + 1])
    assert not np.allclose(before.iloc[t + 1:], after.iloc[t + 1:])


def test_nan_returns_are_refused():
    with pytest.raises(ValueError, match="NaN"):
        ewma_variance(series([0.01, np.nan, 0.02]))


def test_realized_variance_sums_the_next_h_days():
    r = series([0.01, 0.02, 0.03, 0.04, 0.05])
    rv = realized_variance(r, horizon=2)
    assert rv.iloc[0] == pytest.approx(0.02**2 + 0.03**2)  # days 1 and 2, not day 0
    assert rv.iloc[2] == pytest.approx(0.04**2 + 0.05**2)
    assert rv.iloc[3:].isna().all()


def test_qlike_prefers_the_right_forecast():
    realized = series([2.0] * 10)
    scores = {c: qlike(series([c] * 10), realized) for c in [1.0, 2.0, 4.0]}
    assert min(scores, key=scores.get) == 2.0
    assert scores[1.0] > scores[4.0]  # under-forecasting risk costs more than over-forecasting


def test_compare_uses_the_same_dates_for_every_model(random_returns):
    forecasts = {"short": historical_variance(random_returns, 5), "long": historical_variance(random_returns, 100)}
    table = compare_models(random_returns, forecasts, horizon=5)
    # first date where the 100-day window is full, last date with 5 future days
    assert table.attrs["first"] == random_returns.index[99]
    assert table.attrs["last"] == random_returns.index[-6]
    assert table.attrs["n"] == 400 - 99 - 5


def test_annual_vol():
    assert to_annual_vol(0.01**2) == pytest.approx(100 * 0.01 * np.sqrt(252))
