"""Run every model on every market and save the forecasts.

    python -m asean_risk.experiments            # uses cached forecasts where they exist
    python -m asean_risk.experiments --refresh  # recompute everything (about 10 minutes)

Then `python -m asean_risk.report` turns the forecasts into tables and figures.

Output: results/forecasts/<market>.csv, one row per origin date t, with
  rv5        realised variance over days t+1..t+5 (the target)
  r_next     return on day t+1 (for the Value-at-Risk backtest)
  <model>    5-day variance forecast made at t, for every model
  <model>_1  1-day variance forecast (classical models), plus nu_<model>
             (Student-t degrees of freedom) for the t models
All variances in log-return^2 units. The settings follow EVALUATION_DESIGN.md.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from . import garch, har, ml
from .baselines import ewma_variance, historical_variance
from .data import PROJECT_ROOT, load_market
from .evaluate import realized_variance
from .features import build_panel
from .markets import STUDY_MARKETS

RESULTS = PROJECT_ROOT / "results"
FORECASTS = RESULTS / "forecasts"
CACHE = RESULTS / "cache"

H = 5
FIRST_ORIGIN = "2005-01-01"           # validation starts here; test starts in 2010
VALIDATION_YEARS = list(range(2005, 2010))
LAST_YEAR = 2026

CLASSICAL = ["hist_21", "hist_63", "hist_252", "ewma"]
GARCH = list(garch.VARIANTS)
MODELS_5D = CLASSICAL + GARCH + ["har", "lgbm"]
MODELS_1D = CLASSICAL + GARCH


def load_all() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    return {k: load_market(k) for k in STUDY_MARKETS}, load_market("vix")


def classical(r: pd.Series) -> pd.DataFrame:
    one_day = {
        "hist_21": historical_variance(r, 21),
        "hist_63": historical_variance(r, 63),
        "hist_252": historical_variance(r, 252),
        "ewma": ewma_variance(r, 0.94),
    }
    out = pd.DataFrame({f"{m}_1": f for m, f in one_day.items()})
    for m, f in one_day.items():
        out[m] = H * f  # flat term structure: 5-day forecast = 5 x 1-day
    return out


def _garch_job(args):
    key, variant, returns = args
    t0 = time.time()
    fc = garch.walk_forward(returns, variant, FIRST_ORIGIN, horizon=H)
    return key, variant, fc, fc.attrs.get("failed_fits", 0), time.time() - t0


def garch_forecasts(data: dict[str, pd.DataFrame], refresh: bool, workers: int = 6) -> dict:
    """{(market, variant): DataFrame[h1, hH, nu]}, computed in parallel and cached."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out, jobs = {}, []
    for k, df in data.items():
        for v in GARCH:
            path = CACHE / f"garch_{k}_{v}.csv"
            if path.exists() and not refresh:
                out[(k, v)] = pd.read_csv(path, index_col=0, parse_dates=True)
            else:
                jobs.append((k, v, df["log_return"]))
    if jobs:
        print(f"fitting {len(jobs)} GARCH walk-forwards in parallel ...")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for k, v, fc, failed, secs in pool.map(_garch_job, jobs):
                fc.to_csv(CACHE / f"garch_{k}_{v}.csv")
                out[(k, v)] = fc
                print(f"  {k:8} {v:8} {len(fc):5} forecasts, {failed} failed refits kept old parameters, {secs:5.0f}s")
    return out


def har_forecasts(panel: pd.DataFrame, refresh: bool) -> dict[str, pd.Series]:
    out = {}
    for k in STUDY_MARKETS:
        path = CACHE / f"har_{k}.csv"
        if path.exists() and not refresh:
            out[k] = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
            continue
        p = panel[panel["market"] == k].set_index("date")
        out[k] = har.walk_forward(p, p["y"], FIRST_ORIGIN, horizon=H)
        out[k].to_csv(path)
    return out


def lgbm_forecasts(panel: pd.DataFrame, refresh: bool) -> pd.Series:
    path = CACHE / "lgbm.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=[0, 1], parse_dates=[1]).iloc[:, 0]
    print("LightGBM: choosing hyperparameters on the 2005-2009 validation years ...")
    table, best = ml.validation_search(panel, VALIDATION_YEARS)
    table.to_csv(RESULTS / "lgbm_validation.csv", index=False)
    (RESULTS / "lgbm_best_params.json").write_text(json.dumps(best, indent=2))
    print(table.to_string(index=False))
    print(f"  chosen: {best}")
    print("LightGBM: yearly walk-forward 2005-2026 with the chosen settings ...")
    fc, last_model = ml.walk_forward(panel, best, list(range(2005, LAST_YEAR + 1)))
    ml.feature_importance(last_model).rename("gain_share").to_csv(RESULTS / "feature_importance.csv")
    fc.to_csv(path)
    return fc


def assemble(key: str, df: pd.DataFrame, garch_fc: dict, har_fc: dict, lgbm_fc: pd.Series) -> pd.DataFrame:
    r = df["log_return"]
    out = pd.DataFrame({"rv5": realized_variance(r, H), "r_next": r.shift(-1)}, index=df.index)
    out = out.join(classical(r))
    for v in GARCH:
        fc = garch_fc[(key, v)]
        out[v] = fc["hH"]
        out[f"{v}_1"] = fc["h1"]
        if fc["nu"].notna().any():
            out[f"nu_{v}"] = fc["nu"]
    out["har"] = har_fc[key]
    out["lgbm"] = lgbm_fc.xs(key, level="market") if key in lgbm_fc.index.get_level_values(0) else float("nan")
    return out.loc[FIRST_ORIGIN:].rename_axis("date")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all models and save forecasts.")
    parser.add_argument("--refresh", action="store_true", help="recompute instead of using the cache")
    args = parser.parse_args()

    t0 = time.time()
    data, vix = load_all()
    panel = build_panel(data, vix, H)
    garch_fc = garch_forecasts(data, args.refresh)
    print("HAR: monthly walk-forward ...")
    har_fc = har_forecasts(panel, args.refresh)
    lgbm_fc = lgbm_forecasts(panel, args.refresh)

    FORECASTS.mkdir(parents=True, exist_ok=True)
    for k, df in data.items():
        assemble(k, df, garch_fc, har_fc, lgbm_fc).to_csv(FORECASTS / f"{k}.csv")
    print(f"saved results/forecasts/<market>.csv for {', '.join(data)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
