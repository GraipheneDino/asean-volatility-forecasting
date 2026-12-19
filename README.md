# Can AI Forecast Risk in ASEAN Markets?

How much will an ASEAN stock market swing next week? This project compares classical statistical models (GARCH, HAR) with machine learning (LightGBM) at forecasting the volatility of six Southeast Asian stock indices, 2010–2026. Every forecast is made walk-forward, using only data available on the day it is made, under an evaluation design fixed **before** any test result was computed ([EVALUATION_DESIGN.md](EVALUATION_DESIGN.md)).

**Short answer: yes, a little, and not everywhere.** Machine learning had the lowest forecast loss in all six markets, but beat the best statistical model by a margin unlikely to be luck only in Indonesia and Vietnam.

![Test-period results: each model's loss against the EWMA benchmark, six markets](figures/04_main_results.png)

## Key findings

Test period 2010–2026 (Philippines 2015–2026), forecasting the variance of the next 5 trading days, scored with QLIKE (lower is better). Full tables: [results/tables.md](results/tables.md).

| Model | QLIKE − EWMA (mean of 6 markets) | Mean rank | Significantly better than EWMA | Mean bias |
|---|---|---|---|---|
| LightGBM (machine learning) | −0.063 | 1.0 | 5 of 6 | +7.9% |
| GJR-GARCH-t | −0.038 | 3.8 | 3 of 6 | +15.0% |
| GARCH-t | −0.032 | 5.0 | 3 of 6 | +11.1% |
| HAR | −0.031 | 3.5 | 1 of 6 | +19.1% |
| GJR-GARCH | −0.029 | 3.8 | 3 of 6 | +18.2% |
| GARCH | −0.023 | 4.8 | 2 of 6 | +14.3% |
| EWMA (benchmark) | 0 | 6.5 | – | +0.0% |
| Historical average, 21 / 63 / 252 days | +0.043 / +0.052 / +0.135 | 7.7 / 9.0 / 9.8 | 0 of 6 | ≈ 0% |

1. **The test fixed in advance:** LightGBM beats the best GARCH model in that market with Diebold–Mariano p < 0.05 in **Indonesia** (p < 0.001) and **Vietnam** (p = 0.011). In Singapore, Malaysia, Thailand and the Philippines it is ahead, but not significantly. HAR never beats the best GARCH model significantly.
2. **What the machine learns:** LightGBM leans most on the EWMA forecast itself (38% of its gain), then on range-based and squared-return volatility. The US VIX and the other ASEAN markets add about 10%. It mostly learns corrections to the benchmark.
3. **Trees cannot extrapolate:** in the 2008 crash (validation period) LightGBM's highest forecast was 41–49% annualised in four markets while volatility reached 70–121%; it had seen volatility above 60% in only 0.6% of its training examples. GJR-GARCH-t, a formula, reached 64–94%.
4. **Mean reversion has a cost:** GARCH, HAR and LightGBM forecast too much risk in calm years (+74% to +96% in 2017) and too little in crises, because they revert towards a long-run level learned in the turbulent 2000s. EWMA stays within about ±15% every year ([figure 10](figures/10_bias_by_year.png)).
5. **For risk limits, fat tails matter most:** a 99% Value-at-Risk from EWMA with normal errors is broken on 2.2% of days instead of 1% and fails Kupiec's test in all six markets. GJR-GARCH with Student-t errors is broken on 1.18% of days on average and passes in five of six. Vietnam fails for every model.

## The app: ASEAN Risk Lens

A plain-language page for ordinary investors, in **English and Bahasa Indonesia**: next week's expected volatility, a risk level, Value-at-Risk in the reader's own currency, forecasts against what happened, and how each model did in that market.

![ASEAN Risk Lens app](figures/app_screenshot.png)

```bash
streamlit run app/streamlit_app.py
```

It reads small precomputed files in `app/data/` (rounded volatilities and VaR only, no prices or returns), written by `python -m asean_risk.report`.

**Deploy it for free on Streamlit Community Cloud:** sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, choose *Create app*, then this repository, branch `main`, main file `app/streamlit_app.py`. Community Cloud installs `app/requirements.txt` (only streamlit, pandas and altair) and reads the theme from `.streamlit/config.toml`. To update the numbers, rerun the pipeline below and push the new `app/data/`.

## Data

| Key | Index | Country | Source | Used from |
|---|---|---|---|---|
| `jkse` | Jakarta Composite Index (IHSG) | Indonesia | Yahoo Finance `^JKSE` | 2000 |
| `sti` | Straits Times Index | Singapore | Yahoo Finance `^STI` | 2000 |
| `klci` | FTSE Bursa Malaysia KLCI | Malaysia | Yahoo Finance `^KLSE` | 2000 |
| `set` | SET Index | Thailand | Investing.com, manual download | 2000 |
| `psei` | PSEi | Philippines | Investing.com, manual download | Nov 2011 |
| `vnindex` | VN-Index | Vietnam | Investing.com, manual download | 2005 |
| `vix` | CBOE Volatility Index | United States | Yahoo Finance `^VIX` | input only |

Yahoo has no daily history for the last three indices, so they come from CSV files downloaded by hand ([data/manual/README.md](data/manual/README.md)). Downloaded data is not committed; the snapshot used for the results ends on 16–17 December 2026.

All cleaning rules are in `clean_prices()` in [asean_risk/data.py](asean_risk/data.py), and every removed row is counted in a printed report: duplicate dates, missing or non-positive prices, impossible high/low values, and stale holiday rows. Large moves are reported but kept, because crashes are exactly what a risk model must see.

## Method in brief

- **Target:** the realised variance of the next 5 trading days, the sum of squared daily log returns. A 1-day horizon is also scored for the classical models.
- **Models:** historical averages (21, 63, 252 days); EWMA with λ = 0.94 (RiskMetrics, the benchmark); GARCH(1,1) and GJR-GARCH(1,1) with normal or Student-t errors, refitted monthly; HAR (Corsi, 2009) fitted as a Gamma GLM on range-based variance, refitted monthly; LightGBM pooled across the six markets with a gamma objective, refitted yearly, hyperparameters chosen on 2005–2009 only.
- **No look-ahead:** a forecast dated *t* uses data up to the close of day *t*; training rows whose target ends on or after a refit date are purged; the VIX enters only from the previous US trading day. Tests change future data and check that past forecasts do not move.
- **Scoring:** QLIKE (primary) and MSE, both robust to the noise in realised variance (Patton, 2011); Diebold–Mariano tests with Newey–West standard errors; Kupiec and Christoffersen backtests for 95% and 99% one-day VaR; six stress windows from the 2008 crisis to the 2026 Jakarta sell-off.

## Reproduce everything

Requires Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m asean_risk.download       # Yahoo markets; put the three manual CSVs in data/manual/ first
python -m asean_risk.experiments    # every model, walk-forward (about 2 minutes; numba speeds up GARCH)
python -m asean_risk.report         # results/*.csv, results/tables.md, figures 04-07, app/data
python -m pytest                    # 50 tests, including look-ahead checks
```

Newer downloads add days, so the numbers will move slightly from those above. The notebooks in `notebooks/` read the same files:

| Notebook | What it shows |
|---|---|
| [01_data_overview](notebooks/01_data_overview.ipynb) | Fat tails and volatility clustering in all six markets |
| [02_baselines](notebooks/02_baselines.ipynb) | Range-based estimators, the baselines in crises, rolling losses |
| [03_results](notebooks/03_results.ipynb) | The results above, the bias by year, VaR, fitted parameters |

## Layout

```
asean_risk/            project code
  markets.py           the six indices and the VIX
  data.py              download, read manual CSVs, clean, compute returns
  download.py          command-line downloader
  baselines.py         historical and EWMA forecasts
  range_vol.py         Parkinson, Garman-Klass and Yang-Zhang range estimators
  garch.py             GARCH family, walk-forward (uses the arch package)
  garch_mle.py         GARCH(1,1) fitted by hand, to check the arch package
  features.py          inputs for HAR and LightGBM, with as-of alignment
  har.py               HAR as a Gamma GLM
  ml.py                LightGBM: purged yearly refits, validation search
  walkforward.py       refit schedules and purging
  evaluate.py          realised variance, QLIKE, MSE, Diebold-Mariano
  risk.py              Value-at-Risk, Kupiec and Christoffersen tests
  experiments.py       runs every model, saves forecasts
  report.py            tables and figures
  app_export.py        the app's data files
app/                   the Streamlit app and its data
data/manual/           instructions for the hand-downloaded files
figures/               every chart in the notebooks and the paper
notebooks/             exploration and results
results/               tables (forecasts themselves are not committed)
tests/                 50 tests
EVALUATION_DESIGN.md   the evaluation rules, fixed before testing
```

## Limitations

- Daily data only: no intraday prices, so realised variance is a noisy measure of true volatility.
- Three markets come from hand-downloaded files; Thailand's high/low data changes character around 2014, which hurts the range-based HAR model there.
- Models refitted on an expanding window over-predict in the calm 2010s; a rolling window is the obvious next experiment.
- Six markets and ten models make many comparisons, so a few p-values below 0.05 would appear by chance; that is why one primary test was fixed in advance.
- Not tested: deep learning (an LSTM was left out to spend the time on testing).

This is an educational research project, not financial advice.

## References

- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841–862.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Garman, M. B., & Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *Journal of Business*, 53(1), 67–78.
- Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*, 48(5), 1779–1801.
- J.P. Morgan/Reuters (1996). *RiskMetrics: Technical Document* (4th ed.).
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73–84.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1), 61–65.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
- Yang, D., & Zhang, Q. (2000). Drift-independent volatility estimation based on high, low, open, and close prices. *Journal of Business*, 73(3), 477–491.
