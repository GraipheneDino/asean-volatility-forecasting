"""Tests for the cleaning rules and the manual CSV reader. They need no internet."""

import numpy as np
import pandas as pd
import pytest

from asean_risk.data import clean_prices, read_manual_csv


def make_prices(rows):
    """rows: list of (date, open, high, low, close, volume)."""
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    return df.set_index(pd.to_datetime(df.pop("date")))


def test_log_return_and_first_row_dropped():
    df = make_prices([
        ("2024-01-02", 100, 101, 99, 100, 10),
        ("2024-01-03", 100, 111, 99, 110, 10),
    ])
    clean, rep = clean_prices(df)
    assert len(clean) == 1
    assert clean["log_return"].iloc[0] == pytest.approx(np.log(110 / 100))
    assert rep.rows_in == 2 and rep.rows_out == 1


def test_unsorted_and_duplicate_dates_keep_last():
    df = make_prices([
        ("2024-01-03", 100, 106, 99, 105, 10),
        ("2024-01-02", 100, 101, 99, 100, 10),
        ("2024-01-03", 100, 111, 99, 110, 10),  # later correction of the same day
    ])
    clean, rep = clean_prices(df)
    assert rep.duplicate_dates == 1
    assert clean["close"].iloc[-1] == 110


def test_missing_and_nonpositive_prices_removed():
    df = make_prices([
        ("2024-01-02", 100, 101, 99, 100, 10),
        ("2024-01-03", 100, 101, 99, np.nan, 10),
        ("2024-01-04", 100, 101, 0, 100, 10),
        ("2024-01-05", 100, 103, 99, 102, 10),
    ])
    clean, rep = clean_prices(df)
    assert rep.missing_or_nonpositive == 2
    assert list(clean.index.strftime("%Y-%m-%d")) == ["2024-01-05"]


def test_impossible_high_low_removed():
    df = make_prices([
        ("2024-01-02", 100, 101, 99, 100, 10),
        ("2024-01-03", 100, 101, 99, 105, 10),   # close above high
        ("2024-01-04", 100, 101, 100.5, 100, 10),  # low above close
        ("2024-01-05", 100, 103, 99, 102, 10),
    ])
    _, rep = clean_prices(df)
    assert rep.inconsistent_ohlc == 2


def test_stale_holiday_row_removed_but_real_flat_day_kept():
    df = make_prices([
        ("2024-01-02", 100, 101, 99, 100, 10),
        ("2024-01-03", 100, 101, 99, 100, 0),    # identical, no volume: holiday copy
        ("2024-01-04", 100, 101, 99, 100, 50),   # identical but traded: keep
        ("2024-01-05", 100, 103, 99, 102, 10),
    ])
    clean, rep = clean_prices(df)
    assert rep.stale_rows == 1
    assert pd.Timestamp("2024-01-03") not in clean.index
    assert pd.Timestamp("2024-01-04") in clean.index


def test_extreme_returns_reported_not_removed():
    df = make_prices([
        ("2024-01-02", 100, 101, 99, 100, 10),
        ("2024-01-03", 100, 100, 70, 75, 10),  # a 25% crash
    ])
    clean, rep = clean_prices(df)
    assert len(clean) == 1
    assert rep.extreme_returns == [("2024-01-03", pytest.approx(-0.25))]


def test_no_range_rows_counted():
    df = make_prices([
        ("2024-01-02", 100, 100, 100, 100, 10),
        ("2024-01-03", 101, 101, 101, 101, 10),
    ])
    _, rep = clean_prices(df)
    assert rep.no_range_rows == 1


def test_read_investing_com_format(tmp_path):
    path = tmp_path / "set.csv"
    path.write_text(
        '﻿"Date","Price","Open","High","Low","Vol.","Change %"\n'
        '"03/15/2024","1,390.12","1,385.00","1,395.50","1,380.25","12.34B","0.37%"\n'
        '"03/14/2024","1,385.00","1,380.00","1,388.00","1,377.00","-","-0.10%"\n',
        encoding="utf-8",
    )
    df = read_manual_csv(path)
    first = df.loc["2024-03-15"]
    assert first["close"] == pytest.approx(1390.12)
    assert first["high"] == pytest.approx(1395.50)
    assert first["volume"] == pytest.approx(12.34e9)
    assert np.isnan(df.loc["2024-03-14", "volume"])


def test_read_plain_format_without_volume(tmp_path):
    path = tmp_path / "psei.csv"
    path.write_text("date,open,high,low,close\n2024-03-15,6800,6850,6790,6840\n", encoding="utf-8")
    df = read_manual_csv(path)
    assert df.loc["2024-03-15", "close"] == 6840
    assert df["volume"].isna().all()


def test_load_market_with_newest_first_manual_file(tmp_path, monkeypatch):
    import asean_risk.data as data

    manual = tmp_path / "manual"
    manual.mkdir()
    (manual / "set.csv").write_text(  # newest first, as Investing.com exports
        '"Date","Price","Open","High","Low","Vol.","Change %"\n'
        '"01/05/2024","102","100","103","99","1M","0%"\n'
        '"01/04/2024","100","99","101","98","1M","0%"\n'
        '"01/03/2024","99","98","100","97","1M","0%"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(data, "MANUAL_DIR", manual)
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path / "processed")

    df = data.load_market("set", start="2024-01-04")
    assert list(df.index.strftime("%Y-%m-%d")) == ["2024-01-05"]
    assert df["log_return"].iloc[0] == pytest.approx(np.log(102 / 100))
    assert (tmp_path / "processed" / "set.csv").exists()


def test_manual_pieces_are_merged_and_gaps_reported(tmp_path, monkeypatch):
    import asean_risk.data as data

    manual = tmp_path / "manual"
    manual.mkdir()
    header = '"Date","Price","Open","High","Low","Vol.","Change %"\n'
    (manual / "vnindex_old.csv").write_text(header +  # newest first, like Investing.com
        '"01/04/2021","101","100","102","99","1M","0%"\n'
        '"01/03/2021","100","99","101","98","1M","0%"\n', encoding="utf-8")
    (manual / "vnindex_new.csv").write_text(header +  # overlaps on 01/04, then a 3-month hole
        '"04/05/2021","104","103","105","102","1M","0%"\n'
        '"01/04/2021","101","100","102","99","1M","0%"\n', encoding="utf-8")
    monkeypatch.setattr(data, "MANUAL_DIR", manual)
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path / "processed")

    assert [p.name for p in data.manual_files("vnindex")] == ["vnindex_new.csv", "vnindex_old.csv"]
    raw = pd.concat([data.read_manual_csv(p) for p in data.manual_files("vnindex")])
    df, rep = data.clean_prices(raw)
    assert rep.duplicate_dates == 1
    assert list(df.index.strftime("%Y-%m-%d")) == ["2021-01-04", "2021-04-05"]
    assert rep.largest_gap_days == 91 and rep.largest_gap_after == "2021-01-04"
    assert "WARNING" in rep.summary()


def test_load_market_drops_today(tmp_path, monkeypatch):
    import asean_risk.data as data

    today = pd.Timestamp.today().normalize()
    days = [today - pd.Timedelta(days=2), today - pd.Timedelta(days=1), today]
    manual = tmp_path / "manual"
    manual.mkdir()
    rows = "\n".join(f"{d:%Y-%m-%d},100,{101 + i},99,{100 + i}" for i, d in enumerate(days))
    (manual / "psei.csv").write_text("date,open,high,low,close\n" + rows + "\n", encoding="utf-8")
    monkeypatch.setattr(data, "MANUAL_DIR", manual)
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path / "processed")

    df = data.load_market("psei")
    assert today not in df.index
    assert df.index[-1] == days[1]


def test_day_first_dates_are_rejected(tmp_path):
    path = tmp_path / "vnindex.csv"
    path.write_text("Date,Open,High,Low,Close\n15/03/2024,1,1,1,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dates must be"):
        read_manual_csv(path)


def test_missing_column_is_explained(tmp_path):
    path = tmp_path / "set.csv"
    path.write_text("Date,Close\n2024-03-15,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing column"):
        read_manual_csv(path)
