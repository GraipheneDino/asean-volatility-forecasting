"""Turn the saved forecasts into the results tables and the paper's figures.

    python -m asean_risk.report

Reads results/forecasts/<market>.csv (made by asean_risk.experiments) and
writes results/*.csv, results/tables.md and figures/*.png. Periods, metrics
and tests follow EVALUATION_DESIGN.md.
"""

from __future__ import annotations

import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import garch, har, style
from .data import PROJECT_ROOT, load_market
from .evaluate import PERCENT_SQ, diebold_mariano, qlike_losses, score
from .experiments import FORECASTS, GARCH, H, MODELS_1D, MODELS_5D, RESULTS, load_all
from .features import build_panel
from .markets import STUDY_MARKETS, get_market
from .risk import backtest, value_at_risk

FIGURES = PROJECT_ROOT / "figures"
TEST_START = {k: "2010-01-01" for k in STUDY_MARKETS} | {"psei": "2015-01-01"}

STRESS = [
    ("GFC 2008-09 (validation period)", "2008-09-01", "2009-03-31"),
    ("Taper tantrum 2013", "2013-05-22", "2013-09-30"),
    ("Yuan devaluation 2015", "2015-08-11", "2015-09-30"),
    ("COVID crash 2020", "2020-02-20", "2020-04-30"),
    ("US tariff shock 2025", "2025-04-02", "2025-04-30"),
    ("Jakarta sell-off 2026", "2026-01-20", "2026-11-03"),
]
VAR_MODELS = ["ewma"] + GARCH
NAMES = style.MODEL_NAMES


def load_forecasts(key: str) -> pd.DataFrame:
    return pd.read_csv(FORECASTS / f"{key}.csv", index_col="date", parse_dates=True)


def test_period(key: str, f: pd.DataFrame) -> pd.DataFrame:
    return f.loc[TEST_START[key]:]


# ---------------------------------------------------------------- tables

def main_results() -> pd.DataFrame:
    """5-day horizon, test period: every model against EWMA, plus HAR/LightGBM against the best GARCH."""
    rows = []
    for k in STUDY_MARKETS:
        f = test_period(k, load_forecasts(k))
        t = score(f[MODELS_5D], f["rv5"], H, benchmark="ewma")
        best_garch = t.loc[GARCH, "QLIKE"].idxmin()
        common = f[MODELS_5D + ["rv5"]].dropna() * PERCENT_SQ
        loss = {m: qlike_losses(common[m], common["rv5"]) for m in MODELS_5D}
        for m in MODELS_5D:
            row = {"market": k, "model": m, **t.loc[m].to_dict(), "best_garch": best_garch,
                   "n": t.attrs["n"], "first": t.attrs["first"].date(), "last": t.attrs["last"].date()}
            if m in ("har", "lgbm"):
                row["DM_stat_vs_best_garch"], row["DM_p_vs_best_garch"] = diebold_mariano(loss[m], loss[best_garch], H)
                row["dQLIKE_vs_best_garch"] = row["QLIKE"] - t.loc[best_garch, "QLIKE"]
            rows.append(row)
    return pd.DataFrame(rows)


def summary(main: pd.DataFrame) -> pd.DataFrame:
    """Across the six markets: average QLIKE gain over EWMA, significant wins, ranks."""
    main = main.copy()
    main["rank"] = main.groupby("market")["QLIKE"].rank()
    main["beats_ewma_sig"] = (main["dQLIKE"] < 0) & (main["DM_p"] < 0.05)
    main["worse_than_ewma_sig"] = (main["dQLIKE"] > 0) & (main["DM_p"] < 0.05)
    out = main.groupby("model", sort=False).agg(
        mean_dQLIKE=("dQLIKE", "mean"),
        mean_rank=("rank", "mean"),
        best_in=("rank", lambda r: int((r == 1).sum())),
        significantly_better_than_ewma=("beats_ewma_sig", "sum"),
        significantly_worse_than_ewma=("worse_than_ewma_sig", "sum"),
        mean_bias_pct=("bias_%", "mean"),
    )
    return out.sort_values("mean_rank")


def one_day_results() -> pd.DataFrame:
    """1-day horizon (classical models): forecast vs next day's squared return."""
    rows = []
    for k in STUDY_MARKETS:
        f = test_period(k, load_forecasts(k))
        cols = [f"{m}_1" for m in MODELS_1D]
        t = score(f[cols], f["r_next"] ** 2, 1, benchmark="ewma_1")
        for m in MODELS_1D:
            rows.append({"market": k, "model": m, **t.loc[f"{m}_1"].to_dict(), "n": t.attrs["n"]})
    return pd.DataFrame(rows)


def stress_results() -> pd.DataFrame:
    """QLIKE difference from EWMA inside each stress window, per market."""
    rows = []
    for event, start, end in STRESS:
        for k in STUDY_MARKETS:
            f = load_forecasts(k).loc[start:end]
            common = f[MODELS_5D + ["rv5"]].dropna()
            if len(common) < 10:
                continue
            t = score(common[MODELS_5D], common["rv5"], H, benchmark="ewma")
            for m in MODELS_5D:
                rows.append({"event": event, "market": k, "model": m, "dQLIKE": t.loc[m, "dQLIKE"],
                             "n": t.attrs["n"]})
    return pd.DataFrame(rows)


def var_results() -> pd.DataFrame:
    rows = []
    for k in STUDY_MARKETS:
        f = test_period(k, load_forecasts(k))
        cols = [f"{m}_1" for m in VAR_MODELS] + ["r_next"]
        f = f[cols + [c for c in f.columns if c.startswith("nu_")]].dropna(subset=cols)
        for alpha in (0.05, 0.01):
            for m in VAR_MODELS:
                nu = f.get(f"nu_{m}")
                var = value_at_risk(f[f"{m}_1"], alpha, nu)
                rows.append({"market": k, "model": m, "alpha": alpha, **backtest(f["r_next"], var, alpha)})
    return pd.DataFrame(rows)


def garch_parameters() -> pd.DataFrame:
    rows = []
    for k in STUDY_MARKETS:
        r = load_market(k)["log_return"]
        for v in GARCH:
            rows.append({"market": k, "model": v, **garch.parameter_table(r, v)})
    return pd.DataFrame(rows)


def har_coefficients() -> pd.DataFrame:
    data, vix = load_all()
    panel = build_panel(data, vix, H)
    rows = {}
    for k in STUDY_MARKETS:
        p = panel[panel["market"] == k].set_index("date")
        rows[k] = har.full_sample_coefficients(p, p["y"])
    return pd.DataFrame(rows).T.rename(columns={"const": "b0", "rk_d": "b_day", "rk_w": "b_week", "rk_m": "b_month"})


# ---------------------------------------------------------------- figures

def fig_main(main: pd.DataFrame) -> None:
    """QLIKE difference from EWMA, one panel per market."""
    order = [m for m in MODELS_5D if m != "ewma"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey=True)
    lo = main.loc[main["model"].isin(order), "dQLIKE"].min()
    hi = main.loc[main["model"].isin(order), "dQLIKE"].max()
    for ax, k in zip(axes.flat, STUDY_MARKETS):
        d = main[main["market"] == k].set_index("model").loc[order]
        y = np.arange(len(order))[::-1]
        colors = [style.FAMILY_COLOR[style.FAMILY[m]] for m in order]
        ax.barh(y, d["dQLIKE"], color=colors, height=0.62)
        for yi, (m, row) in zip(y, d.iterrows()):
            if row["DM_p"] < 0.05:  # significant at 5%: mark with a star next to the bar end
                x = row["dQLIKE"]
                ax.text(x + (0.006 if x >= 0 else -0.006), yi, "*", va="center",
                        ha="left" if x >= 0 else "right", color=style.INK, fontsize=10)
        ax.axvline(0, color=style.INK_2, lw=0.8)
        ax.set_xlim(lo - 0.03, hi + 0.03)
        ax.set_yticks(y, [NAMES[m] for m in order])
        ax.set_title(f"{get_market(k).country}", fontsize=10)
        ax.grid(axis="y", visible=False)
    for ax in axes[-1]:
        ax.set_xlabel("QLIKE − EWMA")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in style.FAMILY_COLOR.values()]
    fig.legend(handles, list(style.FAMILY_COLOR), loc="upper left", ncol=4, bbox_to_anchor=(0.005, 0.95))
    style.suptitle(fig, "Test period, 5-day horizon: which models beat the EWMA benchmark?")
    fig.text(0.01, -0.01, "Left of 0 = lower loss than EWMA (better). * Diebold–Mariano test against EWMA, "
             "p < 0.05. Test period 2010–2026 (Philippines 2015–2026).", color=style.INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIGURES / "04_main_results.png")
    plt.close(fig)


def _annual_vol(var5: pd.Series) -> pd.Series:
    """5-day variance -> annualised volatility in % (x 252/5 trading weeks)."""
    return 100 * np.sqrt(var5 * 252 / H)


def fig_crises() -> None:
    """Forecasts against what happened, in the two sharpest test-period episodes for Jakarta."""
    f = load_forecasts("jkse")
    episodes = [("COVID crash, 2020", "2020-01-01", "2020-07-31"),
                ("Jakarta sell-off, 2026", "2025-12-01", "2026-12-09")]
    series = [("ewma", style.BLUE), ("gjr_t", style.ORANGE), ("lgbm", style.YELLOW)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (title, a, b) in zip(axes, episodes):
        w = f.loc[a:b]
        ax.fill_between(w.index, _annual_vol(w["rv5"]), color=style.BAND, lw=0, label="What happened (next 5 days)")
        for m, c in series:
            ax.plot(w.index, _annual_vol(w[m]), color=c, lw=1.6, label=f"{NAMES[m]} forecast")
        ax.set_title(f"Indonesia · {title}")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y" if a[:4] != b[:4] else "%b"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1 if title.startswith("COVID") else 2))
    axes[0].set_ylabel("Volatility, annualised %")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=4, bbox_to_anchor=(0.005, 0.93))
    style.suptitle(fig, "Forecasts made each day for the next week, against what happened")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(FIGURES / "05_crises_jakarta.png")
    plt.close(fig)


def fig_importance() -> None:
    imp = pd.read_csv(RESULTS / "feature_importance.csv", index_col=0)["gain_share"]
    pretty = {
        "rk_d": "Range variance, last day", "rk_w": "Range variance, last week", "rk_m": "Range variance, last month",
        "rs_w": "Squared returns, last week", "rs_m": "Squared returns, last month", "abs_ret": "Size of last return",
        "ret": "Last return (signed)", "ret_w": "Last week's return", "semi_down_w": "Downside variance, last week",
        "ewma": "EWMA forecast", "region_w": "Other ASEAN markets' volatility", "vix": "VIX (US fear index)",
        "vix_chg": "VIX change, last week", "market": "Which market",
    }
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh([pretty.get(i, i) for i in imp.index], 100 * imp.to_numpy(), color=style.YELLOW, height=0.62)
    for y, v in enumerate(100 * imp.to_numpy()):
        ax.text(v + 0.4, y, f"{v:.1f}%", va="center", fontsize=8, color=style.INK)
    ax.set_xlabel("Share of LightGBM's total loss reduction (gain), %")
    ax.grid(axis="y", visible=False)
    style.suptitle(fig, "What LightGBM relies on (model trained for 2026)")
    fig.tight_layout()
    fig.savefig(FIGURES / "06_feature_importance.png")
    plt.close(fig)


def fig_var() -> None:
    """Daily returns with the 99% VaR of EWMA and GJR-GARCH-t, COVID period, Jakarta."""
    f = load_forecasts("jkse").loc["2020-01-01":"2020-06-30"]
    r = f["r_next"].shift(1).dropna()  # return of day t, plotted on day t
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(r.index, 100 * r, color=style.INK_2, width=1.0, label="Daily return")
    for m, c in [("ewma", style.BLUE), ("gjr_t", style.ORANGE)]:
        var = value_at_risk(f[f"{m}_1"], 0.01, f.get(f"nu_{m}")).shift(1).dropna()  # VaR for day t made at t-1
        ax.plot(var.index, -100 * var, color=c, lw=1.6, label=f"{NAMES[m]}: 99% VaR")
        hit = r.reindex(var.index) < -var
        ax.scatter(var.index[hit], 100 * r.reindex(var.index)[hit], s=36, color=c, edgecolor="white", lw=1.2, zorder=3)
    ax.axhline(0, color=style.INK_2, lw=0.6)
    ax.set_ylabel("Daily return, %")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylim(top=100 * r.max() + 4)  # headroom so the legend clears the tallest bar
    ax.legend(loc="upper left", ncol=3)
    style.suptitle(fig, "Value-at-Risk in the COVID crash, Jakarta: dots mark days the loss broke through")
    fig.tight_layout()
    fig.savefig(FIGURES / "07_var_covid_jakarta.png")
    plt.close(fig)


# ---------------------------------------------------------------- markdown

def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    def fmt(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def _p(p: float) -> str:
    return "" if p != p else ("<0.001" if p < 0.001 else f"{p:.3f}")


def write_markdown(main, summ, one_day, stress, var, params, harc) -> None:
    out = ["# Results tables", "", "*Generated by `python -m asean_risk.report`. Do not edit by hand.*", ""]

    out += ["## Summary across the six markets (test period, 5-day horizon)", ""]
    s = summ.reset_index()
    s["model"] = s["model"].map(NAMES)
    s = s.rename(columns={"mean_dQLIKE": "mean QLIKE − EWMA", "mean_rank": "mean rank (1 = best)",
                          "best_in": "best in # markets", "significantly_better_than_ewma": "sig. better than EWMA",
                          "significantly_worse_than_ewma": "sig. worse than EWMA", "mean_bias_pct": "mean bias %"})
    out += [_md(s), ""]

    out += ["## Each market (test period, 5-day horizon)", "",
            "QLIKE − EWMA: negative = better than the benchmark. DM p: Diebold–Mariano p-value against EWMA. "
            "MSE ratio: below 1 = better than EWMA.", ""]
    for k in STUDY_MARKETS:
        d = main[main["market"] == k].copy()
        first, last, n = d["first"].iloc[0], d["last"].iloc[0], d["n"].iloc[0]
        d = d.sort_values("QLIKE")
        tbl = pd.DataFrame({
            "model": d["model"].map(NAMES),
            "QLIKE − EWMA": d["dQLIKE"].round(4),
            "DM p": d["DM_p"].map(_p),
            "MSE ratio": d["MSE_ratio"].round(3),
            "bias %": d["bias_%"].round(1),
        })
        out += [f"### {get_market(k).country} · {get_market(k).name}  ({first} to {last}, {n} forecasts)", "",
                _md(tbl, ".4f"), ""]
        ml_rows = d[d["model"].isin(["har", "lgbm"])]
        bg = NAMES[d["best_garch"].iloc[0]]
        for _, row in ml_rows.iterrows():
            out.append(f"- {NAMES[row['model']]} vs best GARCH ({bg}): QLIKE difference "
                       f"{row['dQLIKE_vs_best_garch']:+.4f}, DM p = {_p(row['DM_p_vs_best_garch'])}")
        out.append("")

    out += ["## Stress periods: QLIKE − EWMA, averaged over the markets with data", ""]
    piv = stress.pivot_table(index="event", columns="model", values="dQLIKE", aggfunc="mean", sort=False)
    piv = piv[[m for m in MODELS_5D if m != "ewma"]].rename(columns=NAMES)
    counts = stress.groupby("event", sort=False)["market"].nunique()
    piv.insert(0, "markets", counts.reindex(piv.index).to_numpy())
    out += [_md(piv.reset_index(), ".3f"), ""]

    out += ["## 1-day horizon (test period, classical models): QLIKE − EWMA", ""]
    piv1 = one_day.pivot_table(index="model", columns="market", values="dQLIKE", sort=False).reindex(MODELS_1D)
    piv1.index = piv1.index.map(NAMES)
    out += [_md(piv1.reset_index(), ".4f"), ""]

    out += ["## Value-at-Risk backtest (test period, 1-day)", "",
            "Hit rate should be close to 5% (95% VaR) or 1% (99% VaR). Kupiec p < 0.05: wrong number of hits. "
            "Christoffersen p < 0.05: hits come in clusters.", ""]
    v = var.copy()
    v["model"] = v["model"].map(NAMES)
    v["VaR"] = (100 * (1 - v["alpha"])).astype(int).astype(str) + "%"
    v = v[["market", "VaR", "model", "days", "hits", "hit_rate_%", "kupiec_p", "christoffersen_p"]]
    v["kupiec_p"] = v["kupiec_p"].map(_p)
    v["christoffersen_p"] = v["christoffersen_p"].map(_p)
    out += [_md(v, ".2f"), ""]

    out += ["## GARCH parameters (full sample, returns in %)", ""]
    pr = params.copy()
    pr["model"] = pr["model"].map(NAMES)
    pr = pr[["market", "model", "omega", "alpha", "gamma", "beta", "nu", "persistence", "half_life_days", "long_run_vol_%"]]
    out += [_md(pr, ".3f"), ""]

    out += ["## HAR coefficients (full sample, Gamma GLM, log link)", ""]
    out += [_md(harc.reset_index().rename(columns={"index": "market"}), ".3f"), ""]

    best = json.loads((RESULTS / "lgbm_best_params.json").read_text())
    val = pd.read_csv(RESULTS / "lgbm_validation.csv")
    out += ["## LightGBM hyperparameter search (validation 2005–2009)", "", f"Chosen: `{best}`", "", _md(val, ".4f"), ""]
    (RESULTS / "tables.md").write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    style.apply()
    FIGURES.mkdir(exist_ok=True)
    print("scoring ...")
    main_t = main_results()
    summ = summary(main_t)
    one_day = one_day_results()
    stress = stress_results()
    var = var_results()
    print("full-sample parameters ...")
    params = garch_parameters()
    harc = har_coefficients()
    for name, df in [("main_results", main_t), ("summary", summ.reset_index()), ("one_day_results", one_day),
                     ("stress_results", stress), ("var_backtest", var), ("garch_parameters", params),
                     ("har_coefficients", harc.reset_index().rename(columns={"index": "market"}))]:
        df.to_csv(RESULTS / f"{name}.csv", index=False)
    write_markdown(main_t, summ, one_day, stress, var, params, harc)
    print("figures ...")
    fig_main(main_t)
    fig_crises()
    fig_importance()
    fig_var()
    print(summ.round(4).to_string())
    print("wrote results/*.csv, results/tables.md and figures/04-07")
    from . import app_export  # imported here: app_export itself imports this module
    app_export.main()


if __name__ == "__main__":
    main()
