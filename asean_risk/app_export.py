"""Write the small data files the Streamlit app reads (app/data/).

    python -m asean_risk.app_export      # also run at the end of asean_risk.report

The app must not ship daily returns: they are enough to rebuild the price
series, and the data sources' terms may not allow republishing that. So the
app gets only derived numbers, rounded:

* app/data/<market>.csv, one row per forecast date in the test period:
    realised   volatility that actually followed over the next 5 trading days
    ewma, gjr_t, lgbm   each model's 5-day forecast, as volatility
    var95, var99        1-day Value-at-Risk from GJR-GARCH-t, in % of the index
  Volatilities are annualised, in %, rounded to 0.1 (x 252/5 trading weeks).
* app/data/summary.json: each market's test-period scores and VaR backtest.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from .data import PROJECT_ROOT
from .experiments import GARCH, H, RESULTS
from .markets import STUDY_MARKETS, get_market
from .report import TEST_START, load_forecasts
from .risk import value_at_risk

APP_DATA = PROJECT_ROOT / "app" / "data"
APP_MODELS = ["lgbm", "gjr_t", "ewma"]  # shown in the app's chart
VAR_MODEL = "gjr_t"                      # the model that passed the VaR backtests best


def annual_vol(var_h: pd.Series) -> pd.Series:
    """h-day variance -> annualised volatility in %."""
    return 100 * np.sqrt(var_h * 252 / H)


def market_frame(key: str) -> pd.DataFrame:
    f = load_forecasts(key).loc[TEST_START[key]:]
    out = pd.DataFrame(index=f.index)
    out["realised"] = annual_vol(f["rv5"]).round(1)
    for m in APP_MODELS:
        out[m] = annual_vol(f[m]).round(1)
    for alpha, col in [(0.05, "var95"), (0.01, "var99")]:
        var = value_at_risk(f[f"{VAR_MODEL}_1"], alpha, f[f"nu_{VAR_MODEL}"])
        out[col] = (100 * var).round(2)
    out = out.dropna(subset=APP_MODELS + ["var95", "var99"])
    return out.rename_axis("date")


def market_summary(key: str, main: pd.DataFrame, var: pd.DataFrame) -> dict:
    m = get_market(key)
    rows = main[main["market"] == key].set_index("model")
    lg = rows.loc["lgbm"]
    v = var[(var["market"] == key) & (var["model"] == VAR_MODEL)].set_index("alpha")
    return {
        "name": m.name,
        "country": m.country,
        "currency": m.currency,
        "test_first": str(rows["first"].iloc[0]),
        "test_last": str(rows["last"].iloc[0]),
        "scores": {
            model: {
                "dqlike": round(float(r["dQLIKE"]), 4),
                "dm_p": None if pd.isna(r["DM_p"]) else round(float(r["DM_p"]), 4),
                "bias_pct": round(float(r["bias_%"]), 1),
            }
            for model, r in rows.iterrows()
        },
        "best_garch": str(lg["best_garch"]),
        "lgbm_vs_best_garch": {
            "dqlike": round(float(lg["dQLIKE_vs_best_garch"]), 4),
            "dm_p": round(float(lg["DM_p_vs_best_garch"]), 4),
        },
        "var_backtest": {
            level: {
                "hit_rate_pct": round(float(v.loc[alpha, "hit_rate_%"]), 2),
                "kupiec_p": round(float(v.loc[alpha, "kupiec_p"]), 4),
            }
            for level, alpha in [("95", 0.05), ("99", 0.01)]
        },
    }


def main() -> None:
    APP_DATA.mkdir(parents=True, exist_ok=True)
    main_t = pd.read_csv(RESULTS / "main_results.csv")
    var = pd.read_csv(RESULTS / "var_backtest.csv")
    summary = {"generated": date.today().isoformat(), "garch_models": GARCH, "markets": {}}
    for k in STUDY_MARKETS:
        frame = market_frame(k)
        frame.to_csv(APP_DATA / f"{k}.csv", date_format="%Y-%m-%d")
        summary["markets"][k] = market_summary(k, main_t, var) | {"last_forecast": frame.index[-1].strftime("%Y-%m-%d")}
        print(f"{k:8s} {len(frame):5d} rows, last forecast {frame.index[-1].date()}")
    (APP_DATA / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"wrote {APP_DATA}")


if __name__ == "__main__":
    main()
