# Evaluation design

*Fixed on 19 December 2026, before any GARCH, HAR or machine-learning forecast was computed for the test period. Any later change is listed under [Changes](#changes) with its reason.*

The point of writing this down first: if settings were chosen after looking at test results, the test score would no longer be an honest estimate of how the model would do on new data.

## 1. Question

Do machine-learning models forecast the volatility of ASEAN stock indices better than classical statistical models, out of sample?

## 2. Data

| Market | Index | Data used from | Source |
|---|---|---|---|
| `jkse` | Jakarta Composite (Indonesia) | January 2000 | Yahoo Finance |
| `sti` | Straits Times (Singapore) | January 2000 | Yahoo Finance |
| `klci` | FTSE Bursa Malaysia KLCI (Malaysia) | January 2000 | Yahoo Finance |
| `set` | SET Index (Thailand) | January 2000 | Investing.com |
| `psei` | PSEi (Philippines) | November 2011 (start of available history) | Investing.com |
| `vnindex` | VN-Index (Vietnam) | January 2005 (earlier days have no high/low) | Investing.com |

Snapshot downloaded 17 December 2026; the last complete trading day is 15–16 December 2026. Daily log returns rₜ = ln(Pₜ/Pₜ₋₁), cleaned as described in the README. The CBOE VIX (Yahoo Finance) is used as a global feature only.

## 3. Timing rule

A forecast made at **origin t** uses only information available at the end of trading day t in that market. All six ASEAN markets close within about 2.5 hours of each other on the same calendar day, so other ASEAN markets' day-t data counts as available. US markets close after Asia, so the VIX is used **only up to the previous US trading day** (US date < t).

## 4. Targets and horizons

- **Primary target:** realised variance over the next 5 trading days, RV_{t,5} = r²_{t+1} + … + r²_{t+5} (squared close-to-close returns, the market's own trading days).
- **Secondary:** next-day squared return r²_{t+1} (h = 1), for the classical models only, and the Value-at-Risk backtest.
- Range-based estimators (Parkinson, Garman–Klass, Garman–Klass–Yang–Zhang) are **not** used as targets: on this data they capture only 45–80% of close-to-close variance (they miss part or all of the overnight gap), so they are biased proxies. They are used as model inputs instead.

## 5. Models and their fixed settings

All settings below are fixed by convention or chosen on the validation period only (section 6).

| Model | Settings | Refit |
|---|---|---|
| Historical | mean of last 21 / 63 / 252 squared returns | none (rolling) |
| EWMA | λ = 0.94 (RiskMetrics), the **benchmark** | none (recursive) |
| GARCH(1,1) normal | zero mean, returns in %, maximum likelihood | first trading day of each month, expanding window |
| GARCH(1,1) Student-t | as above, Student-t errors | monthly, expanding |
| GJR-GARCH(1,1,1) normal | as above, plus asymmetric (leverage) term | monthly, expanding |
| GJR-GARCH(1,1,1) Student-t | both of the above | monthly, expanding |
| HAR | 5-day variance regressed on log mean Garman–Klass–Yang–Zhang variance over the last 1, 5 and 22 days; estimated as a Gamma GLM with log link (its deviance equals QLIKE up to constants) | monthly, expanding |
| LightGBM | one model pooled across the six markets; Gamma objective (= QLIKE); features listed below; hyperparameters chosen once on the validation period | 1 January each year, expanding |

Multi-day forecasts: historical and EWMA models forecast the same variance for every future day (5-day forecast = 5 × 1-day); GARCH models use their own multi-step formulas (mean reversion); HAR and LightGBM forecast the 5-day variance directly.

Every model needs **750 trading days (about 3 years)** of history before its first fit.

**LightGBM features** (all known at the end of day t): log mean Garman–Klass–Yang–Zhang variance over 1, 5 and 22 days; log mean squared return over 5 and 22 days; |rₜ|; rₜ; 5-day return; log 5-day downside semivariance; log EWMA variance; the other ASEAN markets' average log 5-day range variance; log VIX and its 5-day change (US date < t); market (categorical).

**Purging:** a training row whose 5-day target window ends on or after the refit date is dropped, so no training target overlaps the forecast period.

**LightGBM hyperparameter grid** (8 combinations): `num_leaves` ∈ {7, 15}; `n_estimators` ∈ {200, 500}; `min_child_samples` ∈ {50, 200}; fixed `learning_rate` = 0.03, `subsample` = 0.8, `colsample_bytree` = 0.8, `reg_lambda` = 1. The combination with the lowest pooled QLIKE on the validation period is used for the test period.

**Not included:** an LSTM. Decision (Phase 3 go/no-go): no-go. The time is better spent on testing; it stays as future work.

## 6. Periods

- **Validation:** forecast origins 1 Jan 2005 – 31 Dec 2009. Used **only** to choose LightGBM's hyperparameters.
- **Test:** forecast origins from 1 Jan 2010 to the last origin whose 5-day target is complete. The Philippines' test starts on **1 Jan 2015**, the first full year with 3 years of history.
- Within each market, every model is scored on **exactly the same origin dates**.

## 7. Metrics and tests

- **QLIKE** (primary) = mean(RV/F + ln F); **MSE** (secondary); **bias** = mean forecast / mean RV − 1. Variances in %².
- Results are reported as the QLIKE **difference from EWMA** (negative = better than the benchmark).
- **Diebold–Mariano test** on QLIKE loss differences, Newey–West variance with lag max(h − 1, ⌊4(T/100)^{2/9}⌋), two-sided, 5% level. Each model is tested against EWMA, and LightGBM and HAR against the best GARCH variant in that market. With many comparisons some 5% rejections are expected by chance; the count is reported.
- **"Machine learning wins" in a market** means LightGBM's QLIKE is lower than the best GARCH variant's with a Diebold–Mariano p-value below 0.05.

## 8. Stress periods (descriptive, test period unless marked)

| Event | Origins |
|---|---|
| Global financial crisis (**validation period**) | 2008-09-01 – 2009-03-31 |
| Taper tantrum | 2013-05-22 – 2013-09-30 |
| Yuan devaluation sell-off | 2015-08-11 – 2015-09-30 |
| COVID crash | 2020-02-20 – 2020-04-30 |
| US tariff shock | 2025-04-02 – 2025-04-30 |
| 2026 Jakarta sell-off (dates from the JKSE peak and trough) | 2026-01-20 – 2026-11-03 |

## 9. Value-at-Risk backtest

1-day VaR at 95% and 99%, zero mean: VaR = −q_α · σ̂ₜ₊₁, with the normal quantile, or the standardised Student-t quantile for t-GARCH models. Models: EWMA and the four GARCH variants. Tests: Kupiec (1995) unconditional coverage and Christoffersen (1998) independence, 5% level, on the test period.

## Changes

- **19 Dec 2026, after the first results:** no change to data, models, settings, periods or tests. Reporting only: in the GARCH parameter table, the long-run volatility and half-life are left blank when persistence is at least 0.999, because an integrated process has no long-run level (Vietnam's full-sample GJR-GARCH-t estimate gave a meaningless 146%).
