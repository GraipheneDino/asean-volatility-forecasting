"""Look-ahead tests for the ML features, HAR and LightGBM purging. No internet needed."""

import numpy as np
import pandas as pd
import pytest

from asean_risk import har, ml
from asean_risk.features import FLOOR, asof, build_panel, own_features


def fake_market(n=1200, seed=0, start="2001-01-01"):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.01, n)
    close = 100 * np.exp(np.cumsum(r))
    open_ = close * np.exp(rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.004, n)))
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close},
                      index=pd.bdate_range(start, periods=n))
    df["log_return"] = np.log(df["close"]).diff()
    return df.iloc[1:]


def fake_vix(index):
    rng = np.random.default_rng(9)
    return pd.DataFrame({"close": 20 * np.exp(np.cumsum(rng.normal(0, 0.05, len(index))))}, index=index)


def test_asof_strictly_before():
    v = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    dates = pd.to_datetime(["2024-01-02", "2024-01-05"])
    assert asof(v, dates).tolist() == [2.0, 3.0]
    assert asof(v, dates, strictly_before=True).tolist() == [1.0, 3.0]


def test_own_features_floor_and_ewma():
    df = fake_market(100)
    f = own_features(df)
    assert (f["rk_d"].dropna() >= np.log(FLOOR)).all()
    assert f["ret"].iloc[-1] == df["log_return"].iloc[-1]


def test_panel_has_no_look_ahead():
    a, b = fake_market(seed=1), fake_market(seed=2)
    vix = fake_vix(a.index)
    base = build_panel({"a": a, "b": b}, vix)
    t = a.index[600]
    a2, b2, vix2 = a.copy(), b.copy(), vix.copy()
    for df in (a2, b2):
        later = df.index > t
        df.loc[later, ["open", "high", "low", "close"]] *= 1.5
        df.loc[later, "log_return"] *= 3
    vix2.loc[vix2.index >= t, "close"] *= 2  # even the VIX on day t itself must not be used
    moved = build_panel({"a": a2, "b": b2}, vix2)
    feats = [c for c in base.columns if c not in ("y", "target_end", "n_hist", "market", "date")]
    upto = base["date"] <= t
    pd.testing.assert_frame_equal(base.loc[upto, feats], moved.loc[upto, feats])
    # the target does look ahead, by design: it is what we are trying to predict
    assert not np.allclose(base.loc[upto, "y"].iloc[-10:], moved.loc[upto, "y"].iloc[-10:])


def test_har_has_no_look_ahead():
    df = fake_market(1100)
    panel = build_panel({"a": df, "b": fake_market(1100, seed=3)}, fake_vix(df.index))
    p = panel[panel["market"] == "a"].set_index("date")
    t = p.index[900]
    base = har.walk_forward(p, p["y"], first_origin=p.index[850], min_obs=500)
    y2 = p["y"].copy()
    y2[p.index > t] *= 4  # later targets change; forecasts up to t must not
    f2 = p.copy()
    f2.loc[f2.index > t, ["rk_d", "rk_w", "rk_m"]] += 1
    moved = har.walk_forward(f2, y2, first_origin=p.index[850], min_obs=500)
    pd.testing.assert_series_equal(base.loc[:t], moved.loc[:t])


def test_lgbm_trains_only_on_purged_rows(monkeypatch):
    df = fake_market(1300, start="2001-01-01")
    panel = build_panel({"a": df, "b": fake_market(1300, seed=4)}, fake_vix(df.index))
    seen = []
    original = ml._fit

    def spy(train, params):
        seen.append(train["target_end"].max())
        return original(train, params)

    monkeypatch.setattr(ml, "_fit", spy)
    fc, model = ml.walk_forward(panel, dict(num_leaves=7, n_estimators=20, min_child_samples=20), [2005])
    assert seen[0] < pd.Timestamp("2005-01-01")
    assert (fc > 0).all() and fc.index.get_level_values("date").min() >= pd.Timestamp("2005-01-01")
    assert set(ml.feature_importance(model).index) <= set(ml.FEATURES)
