"""Walk-forward testing: refit on the past, forecast the future, move on.

A model is never allowed to see data from after the day it forecasts from.
The forecast origins are split into blocks (a month or a year each). For
each block:

    1. fit the model on data strictly before the block's first day
       (an *expanding* window: everything from the start of the data);
    2. forecast from every origin in the block, updating with each new day's
       data but keeping the fitted parameters;
    3. move to the next block and refit.

This mimics a person running the model live: re-estimate once a month (or a
year), and use the latest data every day in between.

Purging (for models trained on targets)
---------------------------------------
A training example at date s has a target covering days s+1 ... s+h. If that
window reaches into the forecast block, part of the "future" leaks into
training. So a row is only used for training if its target window ends
before the refit date. See `trainable()`.
"""

from __future__ import annotations

import pandas as pd


def refit_schedule(
    index: pd.DatetimeIndex,
    first_origin: str | pd.Timestamp,
    freq: str = "MS",
    last_origin: str | pd.Timestamp | None = None,
) -> list[pd.DatetimeIndex]:
    """Split the trading days from first_origin to last_origin into blocks.

    freq "MS" = one block per calendar month, "YS" = one per calendar year.
    The first trading day of each block is its refit date.
    """
    origins = index[index >= pd.Timestamp(first_origin)]
    if last_origin is not None:
        origins = origins[origins <= pd.Timestamp(last_origin)]
    if len(origins) == 0:
        return []
    period = origins.to_period("M" if freq == "MS" else "Y")
    return [origins[period == p] for p in period.unique()]


def target_end_dates(index: pd.DatetimeIndex, horizon: int) -> pd.Series:
    """For each date t, the date of t+h in the same trading calendar (NaT near the end)."""
    ends = pd.Series(index, index=index).shift(-horizon)
    return ends


def trainable(index: pd.DatetimeIndex, horizon: int, refit_date: pd.Timestamp) -> pd.Series:
    """True for rows whose h-day target window ends strictly before refit_date."""
    ends = target_end_dates(index, horizon)
    return ends.notna() & (ends < refit_date)
