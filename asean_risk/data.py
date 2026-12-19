"""Load, clean and cache daily index prices, and compute log returns.

Typical use:

    from asean_risk.data import load_market
    df = load_market("jkse")          # columns: open, high, low, close, volume, log_return

Where the data comes from, in order:
  1. hand-downloaded files: data/manual/<key>.csv, or several pieces named
     <key>_<anything>.csv (e.g. vnindex_2000-2021.csv, vnindex_2021-2026.csv),
     which are merged. They always win, so you can also override Yahoo.
  2. data/raw/<key>.csv, the cached Yahoo download
  3. a fresh Yahoo Finance download, which is then cached in data/raw/

Pass refresh=True to ignore the cache and download again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .markets import STUDY_MARKETS, Market, get_market

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANUAL_DIR = PROJECT_ROOT / "data" / "manual"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DEFAULT_START = "2000-01-01"
PRICE_COLS = ["open", "high", "low", "close"]
COLUMNS = PRICE_COLS + ["volume"]

# A daily index move bigger than this is unusual enough to check by hand.
# These rows are reported, never deleted: real crashes must stay in the data.
EXTREME_RETURN = 0.15

# Longest normal break between trading days, in calendar days. Indonesia's Eid
# closure in 2018 was 12; anything much longer means missing data.
MAX_HOLIDAY_GAP = 16


class DataUnavailable(RuntimeError):
    """Raised when no usable price history can be found for a market."""


@dataclass
class CleaningReport:
    """What clean_prices() removed and why, so nothing is dropped silently."""

    rows_in: int = 0
    duplicate_dates: int = 0
    missing_or_nonpositive: int = 0
    inconsistent_ohlc: int = 0
    stale_rows: int = 0
    rows_out: int = 0
    no_range_rows: int = 0
    extreme_returns: list[tuple[str, float]] = field(default_factory=list)
    largest_gap_days: int = 0
    largest_gap_after: str = ""

    def summary(self) -> str:
        lines = [
            f"rows in: {self.rows_in}, rows out: {self.rows_out}",
            f"  longest gap between trading days: {self.largest_gap_days} days (after {self.largest_gap_after})",
            f"  removed duplicate dates:        {self.duplicate_dates}",
            f"  removed missing/<=0 prices:     {self.missing_or_nonpositive}",
            f"  removed high/low inconsistent:  {self.inconsistent_ohlc}",
            f"  removed stale (holiday) rows:   {self.stale_rows}",
            f"  kept, but high == low:          {self.no_range_rows}",
        ]
        if self.extreme_returns:
            shown = ", ".join(f"{d} ({r:+.1%})" for d, r in self.extreme_returns[:5])
            more = "" if len(self.extreme_returns) <= 5 else f" and {len(self.extreme_returns) - 5} more"
            lines.append(f"  check by hand, |log return| > {EXTREME_RETURN}: {shown}{more}")
        if self.largest_gap_days > MAX_HOLIDAY_GAP:
            lines.append(
                f"  WARNING: a {self.largest_gap_days}-day gap after {self.largest_gap_after} is longer than "
                f"any holiday. Is a piece of a hand-downloaded file missing?"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------- sources


def download_yahoo(market: Market, start: str = DEFAULT_START, end: str | None = None) -> pd.DataFrame:
    """Download daily OHLCV from Yahoo Finance.

    `end` is exclusive and defaults to today, so today's unfinished trading
    day is left out: a half-day high/low would distort volatility.
    """
    import yfinance as yf  # imported here so the tests run without network access

    if market.yahoo is None:
        raise DataUnavailable(
            f"{market.name} has no Yahoo Finance history. Save a CSV as "
            f"data/manual/{market.key}.csv (see data/manual/README.md)."
        )
    end = end or date.today().isoformat()
    df = yf.Ticker(market.yahoo).history(start=start, end=end, auto_adjust=False, actions=False)
    if len(df) < 2:
        raise DataUnavailable(
            f"Yahoo returned {len(df)} rows for {market.yahoo}. Try again later, or save a CSV "
            f"as data/manual/{market.key}.csv (see data/manual/README.md)."
        )
    df.index = df.index.tz_localize(None).normalize()  # keep the exchange's local date, drop the time zone
    df.index.name = "date"
    df.columns = [c.lower() for c in df.columns]
    return df[COLUMNS]


def read_manual_csv(path: Path) -> pd.DataFrame:
    """Read a hand-downloaded price file.

    Accepts two layouts:
      * plain:          Date,Open,High,Low,Close,Volume with dates like 2024-03-15
      * Investing.com:  "Date","Price","Open","High","Low","Vol.","Change %"
                        with dates like 03/15/2024, numbers like "7,123.45",
                        and volumes like "1.23B" or "-".
    Column names are matched without regard to case. Volume is optional.
    """
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig")  # utf-8-sig strips the byte-order mark some sites add
    raw.columns = [c.strip().lower() for c in raw.columns]
    raw = raw.rename(columns={"price": "close", "vol.": "volume", "vol": "volume"})

    missing = [c for c in ["date", *PRICE_COLS] if c not in raw.columns]
    if missing:
        raise ValueError(f"{path.name}: missing column(s) {missing}. Found: {list(raw.columns)}")

    df = pd.DataFrame(index=_parse_dates(raw["date"], path.name))
    df.index.name = "date"
    for col in PRICE_COLS:
        df[col] = _to_number(raw[col]).to_numpy()
    df["volume"] = _parse_volume(raw["volume"]).to_numpy() if "volume" in raw.columns else np.nan
    return df


def _parse_dates(s: pd.Series, filename: str) -> pd.DatetimeIndex:
    """Parse dates with an explicit format, so 03/04 is never silently read as 3 April *and* 4 March."""
    s = s.str.strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
        parsed = pd.to_datetime(s, format=fmt, errors="coerce")
        if parsed.notna().all():
            return pd.DatetimeIndex(parsed)
    raise ValueError(
        f"{filename}: dates must be YYYY-MM-DD or MM/DD/YYYY (Investing.com's format). "
        f"First value: {s.iloc[0]!r}"
    )


def _to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.replace(",", "", regex=False).str.strip(), errors="coerce")


def _parse_volume(s: pd.Series) -> pd.Series:
    """Turn '1.23B', '450.5M', '12K', '-' into numbers."""
    s = s.fillna("").str.replace(",", "", regex=False).str.strip().str.upper()
    multiplier = s.str[-1].map({"K": 1e3, "M": 1e6, "B": 1e9}).fillna(1.0)
    digits = s.where(~s.str[-1].isin(["K", "M", "B"]), s.str[:-1])
    return pd.to_numeric(digits, errors="coerce") * multiplier


# ---------------------------------------------------------------- cleaning


def clean_prices(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Remove bad rows and add log returns. Returns the clean frame and a report.

    Rules, in order:
      1. Sort by date; where a date appears twice, keep the last row.
      2. Drop rows with a missing, zero or negative open/high/low/close.
      3. Drop rows where high is below the open or close, or low is above them:
         such a row is impossible and means a data error.
      4. Drop "stale" rows: same open/high/low/close as the previous row and no
         volume. Yahoo sometimes repeats the last price on exchange holidays.
      5. Add log_return = ln(close_t / close_{t-1}). The first row has no
         previous close, so it is dropped.
    Rows where high == low are kept but counted: they carry no intraday range,
    so range-based volatility estimators (Parkinson, Garman-Klass) will read
    them as zero. Older data often has these; you may want a later start date.
    """
    rep = CleaningReport(rows_in=len(df))
    df = df.copy()
    if "volume" not in df.columns:
        df["volume"] = np.nan

    df = df.sort_index()
    dup = df.index.duplicated(keep="last")
    rep.duplicate_dates = int(dup.sum())
    df = df[~dup]

    bad = df[PRICE_COLS].isna().any(axis=1) | (df[PRICE_COLS] <= 0).any(axis=1)
    rep.missing_or_nonpositive = int(bad.sum())
    df = df[~bad]

    body_high = df[["open", "close"]].max(axis=1)
    body_low = df[["open", "close"]].min(axis=1)
    tol = 1e-9 * df["close"]  # allow for floating-point rounding
    inconsistent = (df["high"] < body_high - tol) | (df["low"] > body_low + tol)
    rep.inconsistent_ohlc = int(inconsistent.sum())
    df = df[~inconsistent]

    same_as_prev = (df[PRICE_COLS] == df[PRICE_COLS].shift(1)).all(axis=1)
    no_volume = df["volume"].fillna(0) == 0
    stale = same_as_prev & no_volume
    rep.stale_rows = int(stale.sum())
    df = df[~stale]

    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df = df.iloc[1:]

    gaps = df.index.to_series().diff().dt.days
    if gaps.notna().any():
        after = gaps.idxmax()
        rep.largest_gap_days = int(gaps.max())
        rep.largest_gap_after = df.index[df.index.get_loc(after) - 1].date().isoformat()

    rep.no_range_rows = int((df["high"] == df["low"]).sum())
    extreme = df.loc[df["log_return"].abs() > EXTREME_RETURN, "log_return"]
    rep.extreme_returns = [(d.date().isoformat(), float(np.expm1(r))) for d, r in extreme.items()]
    rep.rows_out = len(df)
    return df, rep


# ---------------------------------------------------------------- public API


def manual_files(key: str) -> list[Path]:
    """Hand-downloaded files for a market: <key>.csv plus any <key>_*.csv pieces."""
    return sorted(MANUAL_DIR.glob(f"{key}.csv")) + sorted(MANUAL_DIR.glob(f"{key}_*.csv"))


def load_market(
    key: str,
    start: str | None = None,
    end: str | None = None,
    refresh: bool = False,
    verbose: bool = False,
) -> pd.DataFrame:
    """Return clean daily data for one market, indexed by date.

    Columns: open, high, low, close, volume, log_return.
    `start` defaults to the market's study start date (see markets.py).
    The clean result is also saved to data/processed/<key>.csv.
    """
    market = get_market(key)
    start = start or market.start
    manual = manual_files(market.key)
    cached = RAW_DIR / f"{market.key}.csv"

    if manual:
        # Overlapping dates between pieces are fine: clean_prices() keeps one row per date.
        raw = pd.concat([read_manual_csv(p) for p in manual])
        source = "manual file" + ("s " if len(manual) > 1 else " ") + ", ".join(p.name for p in manual)
    elif cached.exists() and not refresh:
        raw, source = pd.read_csv(cached, index_col="date", parse_dates=True), f"cache {cached.name}"
    else:
        # Always cache the full history up to today, whatever window was asked for.
        raw = download_yahoo(market, start=min(start, DEFAULT_START))
        source = f"Yahoo {market.yahoo}"
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        raw.to_csv(cached)

    # Sort first: hand-downloaded files are often newest-first, and pandas
    # can only cut a date window out of a sorted index.
    raw = raw.sort_index()
    # Leave out today, whatever the source: a day still trading has an unfinished high/low.
    raw = raw[raw.index < pd.Timestamp(date.today())]
    raw = raw.loc[start:end] if end else raw.loc[start:]
    if raw.empty:
        raise DataUnavailable(f"{market.name}: no rows between {start} and {end or 'today'} in {source}.")

    df, report = clean_prices(raw)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / f"{market.key}.csv")

    if verbose:
        first, last = df.index[0].date(), df.index[-1].date()
        print(f"{market.name} ({market.country}) from {source}: {first} to {last}")
        print(report.summary())
    return df


def load_returns(keys: list[str] | None = None, **kwargs) -> pd.DataFrame:
    """Log returns of several markets side by side, one column per market.

    Markets have different holidays, so a date where one market was closed is
    NaN in that column. Markets that cannot be loaded are skipped with a note.
    """
    keys = keys or STUDY_MARKETS
    columns = {}
    for key in keys:
        try:
            columns[key] = load_market(key, **kwargs)["log_return"]
        except DataUnavailable as err:
            print(f"skipped {key}: {err}")
    return pd.DataFrame(columns)
