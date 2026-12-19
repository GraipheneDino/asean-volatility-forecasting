"""Compare the baseline forecasts on each market.

    python -m asean_risk.compare_baselines                 # all six markets, 5-day horizon
    python -m asean_risk.compare_baselines --horizon 1
    python -m asean_risk.compare_baselines jkse --start 2015-01-01

The model settings below (windows 21/63/252, lambda 0.94) are standard values
chosen before looking at any results. Don't change them to whatever scores
best here: that would be tuning on the test data, and the score would no
longer be an honest estimate. Choosing settings properly is what the
walk-forward framework is for.
"""

import argparse

import pandas as pd

from .baselines import ewma_variance, historical_variance
from .data import DataUnavailable, load_market
from .evaluate import compare_models
from .markets import STUDY_MARKETS

DEFAULT_MARKETS = STUDY_MARKETS


def baseline_forecasts(returns: pd.Series) -> dict[str, pd.Series]:
    return {
        "hist_21": historical_variance(returns, 21),
        "hist_63": historical_variance(returns, 63),
        "hist_252": historical_variance(returns, 252),
        "ewma_0.94": ewma_variance(returns, 0.94),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline volatility forecasts.")
    parser.add_argument("markets", nargs="*", default=DEFAULT_MARKETS)
    parser.add_argument("--horizon", type=int, default=5, help="trading days ahead (default 5)")
    parser.add_argument("--start", default=None, help="score only from this date (default: all)")
    args = parser.parse_args()

    pd.set_option("display.float_format", "{:.3f}".format)
    for key in args.markets:
        try:
            returns = load_market(key)["log_return"]
        except DataUnavailable as err:
            print(f"{key}: skipped. {err}\n")
            continue
        table = compare_models(returns, baseline_forecasts(returns), args.horizon, args.start)
        a = table.attrs
        print(f"{key}: {a['horizon']}-day horizon, {a['n']} forecasts, "
              f"{a['first'].date()} to {a['last'].date()}  (variance in %^2; lower loss is better)")
        print(table.sort_values("QLIKE").to_string(), "\n")


if __name__ == "__main__":
    main()
