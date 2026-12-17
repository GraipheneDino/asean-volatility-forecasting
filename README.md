# Can AI Forecast Risk in ASEAN Markets?

Comparing statistical models (GARCH) with machine learning (LightGBM, LSTM) at forecasting the volatility of ASEAN stock indices, tested walk-forward with no look-ahead.

## Setup

Requires Python 3.11 or newer. From the project folder:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Get the data

```bash
python -m asean_risk.download              # all markets
python -m asean_risk.download jkse sti     # just these
python -m asean_risk.download --refresh    # download again (e.g. to add recent days)
```

It prints, for each market, what the cleaning removed and why. Clean files go to `data/processed/`.

| Key | Index | Country | Source |
|---|---|---|---|
| `jkse` | Jakarta Composite Index | Indonesia | Yahoo Finance `^JKSE` |
| `sti` | Straits Times Index | Singapore | Yahoo Finance `^STI` |
| `klci` | FTSE Bursa Malaysia KLCI | Malaysia | Yahoo Finance `^KLSE` |
| `set` | SET Index | Thailand | manual CSV |
| `psei` | PSEi | Philippines | manual CSV |
| `vnindex` | VN-Index | Vietnam | manual CSV |

Yahoo returns no history for the last three, so they need a file you download yourself: see [data/manual/README.md](data/manual/README.md).

## Use it in code or a notebook

```python
from asean_risk import load_market, load_returns

jkse = load_market("jkse", start="2005-01-01")   # open, high, low, close, volume, log_return
returns = load_returns(["jkse", "sti", "klci"])  # one column of log returns per market
```

## How the data is cleaned

All rules are in `clean_prices()` in [asean_risk/data.py](asean_risk/data.py), and every removed row is counted in the printed report:

1. Sort by date; for a duplicated date keep the last row.
2. Remove rows with a missing, zero or negative price.
3. Remove impossible rows, where the high is below the open/close or the low is above them.
4. Remove stale rows: identical to the day before with no volume (Yahoo copies prices onto holidays).
5. Add the log return, rₜ = ln(Pₜ / Pₜ₋₁).

Large moves (over 15% in a day) are **reported but kept**: real crashes are exactly what a risk model must see. Days where high equals low are also kept but counted, because range-based volatility estimators will read them as zero.

Today's unfinished trading day is left out of downloads, so a half-day high/low never enters the data.

**Known data notes**
- Yahoo has no volume for many STI days; volume is not used by the models.
- Returns across holidays (e.g. Indonesia's week-long Eid closures) cover several days, not one.

## Baseline forecasts

Two simple models every later model has to beat, in [asean_risk/baselines.py](asean_risk/baselines.py):

- **Historical**: σ²ₜ₊₁ = average of the last *n* squared returns (n = 21, 63, 252 trading days).
- **EWMA** (RiskMetrics): σ²ₜ₊₁ = λσ²ₜ + (1−λ)rₜ², with λ = 0.94.

**Timing rule:** a forecast stored at date *t* uses returns up to day *t* only and predicts day *t*+1. Tests check that changing future returns never moves a past forecast.

Forecasts are scored in [asean_risk/evaluate.py](asean_risk/evaluate.py) against the realised variance of the next *h* days (sum of squared returns), with two loss functions that rank models correctly even with a noisy target (Patton, 2011): **MSE** and **QLIKE**. Every model is scored on the same dates.

```bash
python -m asean_risk.compare_baselines               # 5-day horizon, all three markets
python -m asean_risk.compare_baselines --horizon 1
```

## Tests

```bash
python -m pytest
```

## Layout

```
asean_risk/        project code
  markets.py       the six indices and their tickers
  data.py          download, read manual CSVs, clean, compute returns
  download.py      command-line downloader
  baselines.py     historical and EWMA volatility forecasts
  evaluate.py      realised-variance target, MSE and QLIKE
  compare_baselines.py  scores the baselines on each market
data/
  raw/             cached Yahoo downloads (not committed)
  manual/          hand-downloaded CSVs + instructions
  processed/       clean data used by the models (not committed)
notebooks/         exploration and charts
tests/             tests for the data, baseline and evaluation code
```
