"""ASEAN Risk Lens: how much could an ASEAN stock market move next week?

Run locally:   streamlit run app/streamlit_app.py
Data:          app/data/, written by `python -m asean_risk.report` (no daily returns inside)

The app only reads precomputed numbers: it does no modelling itself, so it
starts fast and needs only streamlit, pandas and altair.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
REPO = "https://github.com/GraipheneDino/asean-volatility-forecasting"
MARKETS = ["jkse", "sti", "klci", "set", "psei", "vnindex"]
SHORT = {"jkse": "JCI (IHSG)", "sti": "STI", "klci": "KLCI", "set": "SET", "psei": "PSEi", "vnindex": "VN-Index"}
CHART_MODELS = ["lgbm", "gjr_t", "ewma"]
COLORS = {"lgbm": "#f2a600", "gjr_t": "#f47230", "ewma": "#257de0"}  # the same colours as the project's figures
SYMBOL = {"IDR": "Rp", "SGD": "S$", "MYR": "RM", "THB": "฿", "PHP": "₱", "VND": "₫"}
DEFAULT_AMOUNT = {"IDR": 10_000_000, "SGD": 10_000, "MYR": 10_000, "THB": 100_000, "PHP": 100_000,
                  "VND": 100_000_000}
WEEK = (5 / 252) ** 0.5  # annualised volatility -> one week
SPANS = ["1y", "3y", "all"]
MONTHS = {"en": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
          "id": ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]}

TEXT = {
    "en": {
        "market": "Market",
        "amount": "Amount invested ({cur})",
        "history": "Chart history",
        "hist_opts": {"1y": "1 year", "3y": "3 years", "all": "Since {start}"},
        "countries": {},
        "subtitle": "How much could this stock market move next week? Forecasts from a student research project "
                    "that compared statistical models with machine learning on six ASEAN markets.",
        "asof": "Forecast made at the close of {date}, for the next 5 trading days.",
        "vol_label": "Expected volatility (annualised)",
        "vol_help": "How much prices are expected to swing over the next 5 trading days, scaled to a year. "
                    "20% means a typical yearly move of about ±20%. Model: LightGBM.",
        "vs_usual": "{delta} pts vs usual",
        "level_label": "Risk level",
        "levels": {"calm": "Calm", "normal": "Normal", "elevated": "Elevated", "very_high": "Very high"},
        "level_help": "Compared with all of this model's forecasts for this market since {start}.",
        "level_caption": "Higher than {pct}% of forecasts since {start}",
        "var_label": "1-day 99% Value-at-Risk",
        "var_help": "On 99 days out of 100, the index should not fall by more than this in one day. Model: GJR-GARCH-t.",
        "money_title": "What this means for {amount}",
        "week_move": "**In a typical week**, the value could move up or down by about **{move}** "
                     "(one standard deviation: about two weeks in three stay within this).",
        "var99_text": "**On 99 days out of 100**, the one-day loss should be no more than **{v99}** ({p99}%). "
                      "On the remaining day, expect a bigger loss.",
        "var95_text": "**On 19 days out of 20**, no more than **{v95}** ({p95}%).",
        "backtest": "Track record in this market, {first} to {last}: the 99% limit was broken on {hit99}% of days "
                    "(target 1%), the 95% limit on {hit95}% (target 5%).",
        "chart_title": "Forecasts against what happened",
        "chart_caption": "Lines: forecasts made each day for the next 5 trading days. Grey area: the volatility that "
                         "actually followed. Hover over the chart to read the values.",
        "axis": "Volatility, annualised %",
        "date": "Date",
        "series": {"realised": "What happened", "lgbm": "LightGBM (machine learning)",
                   "gjr_t": "GJR-GARCH-t (statistical)", "ewma": "EWMA (simple benchmark)"},
        "table_title": "How each model did in {country}",
        "table_caption": "Test period {first} to {last}. *Loss vs EWMA* uses QLIKE: negative means more accurate than "
                         "the benchmark. *Significant*: a difference this large would rarely happen by luck "
                         "(Diebold–Mariano test, p < 0.05). *Bias*: how much too high (+) or too low (−) the "
                         "forecasts were on average.",
        "cols": {"model": "Model", "dqlike": "Loss vs EWMA", "sig": "Significant?", "bias": "Bias"},
        "yes": "Yes", "no": "No", "benchmark": "benchmark",
        "verdict_win": "In {country}, machine learning beat the best statistical model ({garch}) by a margin "
                       "unlikely to be luck ({p}).",
        "verdict_ahead": "In {country}, machine learning was ahead of the best statistical model ({garch}), "
                         "but not by enough to rule out luck ({p}).",
        "verdict_behind": "In {country}, machine learning did not beat the best statistical model ({garch}).",
        "models": {"lgbm": "LightGBM (machine learning)", "har": "HAR (regression)", "gjr_t": "GJR-GARCH-t",
                   "gjr_n": "GJR-GARCH", "garch_t": "GARCH-t", "garch_n": "GARCH", "ewma": "EWMA",
                   "hist_21": "21-day average", "hist_63": "63-day average", "hist_252": "252-day average"},
        "how_title": "How it works",
        "how": """
**Volatility** measures how much prices swing. An annualised volatility of 20% means a typical move over a year of about ±20%, or about ±2.8% over a week.

**Three models are shown.**
- **EWMA** averages recent squared daily returns, with more weight on recent days. It is the industry's simple benchmark (RiskMetrics, 1996).
- **GJR-GARCH-t** is a classic statistical model. Volatility drifts back towards a long-run level, rises more after falls than after rises, and big surprises are more likely than a bell curve suggests ("fat tails").
- **LightGBM** is a machine-learning model (gradient-boosted decision trees). It is trained on all six markets at once and uses recent volatility, daily price ranges, the US VIX "fear index" and the other ASEAN markets.

**How they were tested.** Walk-forward: every forecast used only data available on the day it was made, and the models were refitted regularly as time moved on. The rules (test period, loss function, statistical tests) were fixed before any test result was seen. Accuracy is measured with QLIKE, a loss that punishes under-estimating risk more than over-estimating it.

**The Value-at-Risk** numbers come from GJR-GARCH-t, which passed the standard backtests in five of the six markets. In Vietnam, losses broke the 99% limit more often than they should (on about 1.75% of days instead of 1%).

**Known weaknesses.** The GARCH and machine-learning forecasts tend to be too high in calm years and too low at the start of sudden crises. Only daily prices are used. The forecasts change only when the project's pipeline is run again; the date at the top shows how recent they are.
""",
        "disclaimer": "**Educational project, not financial advice.** Forecasts can be wrong, especially at the start "
                      "of a sudden crisis, and past accuracy does not guarantee future accuracy.",
        "source": "Code, data notes and full results: [GitHub]({repo})",
    },
    "id": {
        "market": "Pasar",
        "amount": "Jumlah investasi ({cur})",
        "history": "Rentang grafik",
        "hist_opts": {"1y": "1 tahun", "3y": "3 tahun", "all": "Sejak {start}"},
        "countries": {"Singapore": "Singapura", "Philippines": "Filipina"},
        "subtitle": "Seberapa besar pasar saham ini bisa bergerak minggu depan? Prakiraan dari proyek riset pelajar "
                    "yang membandingkan model statistik dengan machine learning di enam pasar ASEAN.",
        "asof": "Prakiraan dibuat saat penutupan {date}, untuk 5 hari bursa berikutnya.",
        "vol_label": "Perkiraan volatilitas (disetahunkan)",
        "vol_help": "Seberapa besar harga diperkirakan berayun dalam 5 hari bursa ke depan, disetarakan ke satu tahun. "
                    "20% berarti pergerakan setahun yang lazim sekitar ±20%. Model: LightGBM.",
        "vs_usual": "{delta} poin vs biasanya",
        "level_label": "Tingkat risiko",
        "levels": {"calm": "Tenang", "normal": "Normal", "elevated": "Meningkat", "very_high": "Sangat tinggi"},
        "level_help": "Dibandingkan dengan semua prakiraan model ini untuk pasar ini sejak {start}.",
        "level_caption": "Lebih tinggi dari {pct}% prakiraan sejak {start}",
        "var_label": "Value-at-Risk 99%, 1 hari",
        "var_help": "Pada 99 dari 100 hari, indeks seharusnya tidak turun lebih dari angka ini dalam satu hari. "
                    "Model: GJR-GARCH-t.",
        "money_title": "Artinya untuk {amount}",
        "week_move": "**Dalam minggu biasa**, nilainya bisa naik atau turun sekitar **{move}** "
                     "(satu simpangan baku: kira-kira dua dari tiga minggu tetap dalam batas ini).",
        "var99_text": "**Pada 99 dari 100 hari**, kerugian satu hari seharusnya tidak lebih dari **{v99}** ({p99}%). "
                      "Pada satu hari sisanya, kerugian bisa lebih besar.",
        "var95_text": "**Pada 19 dari 20 hari**, tidak lebih dari **{v95}** ({p95}%).",
        "backtest": "Rekam jejak di pasar ini, {first} sampai {last}: batas 99% terlampaui pada {hit99}% hari "
                    "(target 1%), batas 95% pada {hit95}% hari (target 5%).",
        "chart_title": "Prakiraan dibandingkan kenyataan",
        "chart_caption": "Garis: prakiraan yang dibuat setiap hari untuk 5 hari bursa berikutnya. Area abu-abu: "
                         "volatilitas yang benar-benar terjadi. Arahkan kursor ke grafik untuk melihat angkanya.",
        "axis": "Volatilitas, % disetahunkan",
        "date": "Tanggal",
        "series": {"realised": "Yang terjadi", "lgbm": "LightGBM (machine learning)",
                   "gjr_t": "GJR-GARCH-t (statistik)", "ewma": "EWMA (pembanding sederhana)"},
        "table_title": "Kinerja setiap model di {country}",
        "table_caption": "Periode uji {first} sampai {last}. *Loss vs EWMA* memakai QLIKE: negatif berarti lebih "
                         "akurat daripada pembanding. *Signifikan*: selisih sebesar ini jarang terjadi karena "
                         "kebetulan (uji Diebold–Mariano, p < 0,05). *Bias*: seberapa terlalu tinggi (+) atau "
                         "terlalu rendah (−) prakiraan secara rata-rata.",
        "cols": {"model": "Model", "dqlike": "Loss vs EWMA", "sig": "Signifikan?", "bias": "Bias"},
        "yes": "Ya", "no": "Tidak", "benchmark": "pembanding",
        "verdict_win": "Di {country}, machine learning mengalahkan model statistik terbaik ({garch}) dengan selisih "
                       "yang kecil kemungkinannya terjadi karena kebetulan ({p}).",
        "verdict_ahead": "Di {country}, machine learning unggul atas model statistik terbaik ({garch}), tetapi "
                         "selisihnya belum cukup untuk menyingkirkan faktor kebetulan ({p}).",
        "verdict_behind": "Di {country}, machine learning tidak mengalahkan model statistik terbaik ({garch}).",
        "models": {"lgbm": "LightGBM (machine learning)", "har": "HAR (regresi)", "gjr_t": "GJR-GARCH-t",
                   "gjr_n": "GJR-GARCH", "garch_t": "GARCH-t", "garch_n": "GARCH", "ewma": "EWMA",
                   "hist_21": "Rata-rata 21 hari", "hist_63": "Rata-rata 63 hari", "hist_252": "Rata-rata 252 hari"},
        "how_title": "Cara kerjanya",
        "how": """
**Volatilitas** mengukur seberapa besar harga berayun. Volatilitas 20% per tahun berarti pergerakan setahun yang lazim sekitar ±20%, atau sekitar ±2,8% dalam seminggu.

**Ada tiga model yang ditampilkan.**
- **EWMA** merata-ratakan kuadrat return harian terbaru, dengan bobot lebih besar pada hari-hari terakhir. Ini pembanding sederhana yang lazim dipakai di industri (RiskMetrics, 1996).
- **GJR-GARCH-t** adalah model statistik klasik. Volatilitas cenderung kembali ke tingkat jangka panjangnya, naik lebih tinggi setelah harga turun daripada setelah harga naik, dan kejutan besar lebih sering terjadi daripada yang diperkirakan kurva lonceng ("ekor gemuk").
- **LightGBM** adalah model machine learning (pohon keputusan dengan gradient boosting). Model ini dilatih pada keenam pasar sekaligus dan memakai volatilitas terbaru, rentang harga harian, indeks "ketakutan" VIX dari AS, serta pasar ASEAN lainnya.

**Cara pengujiannya.** Walk-forward: setiap prakiraan hanya memakai data yang tersedia pada hari prakiraan itu dibuat, dan model dilatih ulang secara berkala seiring berjalannya waktu. Aturannya (periode uji, fungsi loss, uji statistik) ditetapkan sebelum hasil uji apa pun dilihat. Akurasi diukur dengan QLIKE, fungsi loss yang menghukum risiko yang diremehkan lebih berat daripada risiko yang dibesar-besarkan.

**Angka Value-at-Risk** berasal dari GJR-GARCH-t, yang lolos uji balik (backtest) standar di lima dari enam pasar. Di Vietnam, kerugian melampaui batas 99% lebih sering dari seharusnya (sekitar 1,75% hari, bukan 1%).

**Kelemahan yang diketahui.** Prakiraan GARCH dan machine learning cenderung terlalu tinggi di tahun-tahun tenang dan terlalu rendah di awal krisis yang datang tiba-tiba. Hanya harga harian yang dipakai. Prakiraan hanya berubah ketika pipeline proyek dijalankan ulang; tanggal di bagian atas menunjukkan seberapa baru prakiraannya.
""",
        "disclaimer": "**Proyek edukasi, bukan saran keuangan.** Prakiraan bisa salah, terutama di awal krisis yang "
                      "datang tiba-tiba, dan akurasi masa lalu tidak menjamin akurasi di masa depan.",
        "source": "Kode, catatan data, dan hasil lengkap: [GitHub]({repo})",
    },
}


# ------------------------------------------------------------------ data

@st.cache_data
def load_summary() -> dict:
    return json.loads((DATA / "summary.json").read_text(encoding="utf-8"))


@st.cache_data
def load_market(key: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{key}.csv", index_col="date", parse_dates=True)


# ------------------------------------------------------------------ formatting

def num(x: float, lang: str, decimals: int = 1) -> str:
    """1,234.5 in English, 1.234,5 in Indonesian."""
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".") if lang == "id" else s


def money(x: float, cur: str, lang: str) -> str:
    s = num(x, lang, 0)
    return f"{s} {SYMBOL[cur]}" if cur == "VND" else f"{SYMBOL[cur]} {s}"


def p_text(p: float, lang: str) -> str:
    return "p < " + num(0.001, lang, 3) if p < 0.001 else "p = " + num(p, lang, 3)


def round_sig(x: float, digits: int = 3) -> float:
    """362,008 -> 362,000: a forecast does not justify more precision."""
    return 0.0 if x == 0 else round(x, digits - 1 - math.floor(math.log10(abs(x))))


def risk_level(percentile: float) -> str:
    if percentile < 25:
        return "calm"
    if percentile < 75:
        return "normal"
    if percentile < 95:
        return "elevated"
    return "very_high"


def country_name(country: str, t: dict) -> str:
    return t["countries"].get(country, country)


def day(ts: pd.Timestamp, lang: str) -> str:
    """16 Dec 2026 / 16 Des 2026, without depending on the computer's locale."""
    return f"{ts.day} {MONTHS[lang][ts.month - 1]} {ts.year}"


def remembered(name: str, options: list[str], default: str) -> int:
    """Index of the option chosen last time.

    Widgets get a different key in each language (their labels change, and a
    widget whose labels change can lose its selection), so the choice is kept
    under a separate name and handed to the new widget.
    """
    return options.index(st.session_state.get(f"chosen_{name}", default))


# ------------------------------------------------------------------ chart

def forecast_chart(df: pd.DataFrame, t: dict, lang: str) -> alt.LayerChart:
    d = df.reset_index()
    d["day"] = [day(ts, lang) for ts in d["date"]]
    names = {m: t["series"][m] for m in CHART_MODELS}
    long = d.melt(id_vars="date", value_vars=CHART_MODELS, var_name="model", value_name="vol")
    long["model"] = long["model"].map(names)
    months = json.dumps(MONTHS[lang])
    x = alt.X("date:T", title=None, axis=alt.Axis(labelExpr=(  # month names in the page's language
        f"month(datum.value) == 0 ? '' + year(datum.value) : {months}[month(datum.value)] + ' ' + year(datum.value)")))
    area = alt.Chart(d).mark_area(color="#d9d9d9").encode(x=x, y=alt.Y("realised:Q", title=t["axis"]))
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=x, y="vol:Q",
        color=alt.Color("model:N", title=None,
                        scale=alt.Scale(domain=list(names.values()), range=[COLORS[m] for m in CHART_MODELS]),
                        legend=alt.Legend(orient="top", labelLimit=260)))
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", clear="pointerout", empty=False)
    tooltip = [alt.Tooltip("day:N", title=t["date"]),
               alt.Tooltip("realised:Q", title=t["series"]["realised"], format=".1f")]
    tooltip += [alt.Tooltip(f"{m}:Q", title=names[m], format=".1f") for m in CHART_MODELS]
    rule = alt.Chart(d).mark_rule(color="#666666").encode(
        x=x, opacity=alt.condition(hover, alt.value(0.6), alt.value(0)), tooltip=tooltip).add_params(hover)
    return alt.layer(area, lines, rule).properties(height=340)


# ------------------------------------------------------------------ page

def main() -> None:
    st.set_page_config(page_title="ASEAN Risk Lens", layout="wide")
    alt.data_transformers.disable_max_rows()
    summary = load_summary()["markets"]

    with st.sidebar:
        lang_name = st.radio("Language / Bahasa", ["English", "Bahasa Indonesia"], horizontal=True, key="lang")
        lang = "id" if lang_name == "Bahasa Indonesia" else "en"
        t = TEXT[lang]
        key = st.selectbox(t["market"], MARKETS, index=remembered("market", MARKETS, "jkse"), key=f"market_{lang}",
                           format_func=lambda k: f"{country_name(summary[k]['country'], t)} · {SHORT[k]}")
        st.session_state["chosen_market"] = key
        info = summary[key]
        cur = info["currency"]
        amount = st.number_input(t["amount"].format(cur=cur), min_value=0, value=DEFAULT_AMOUNT[cur],
                                 step=DEFAULT_AMOUNT[cur] // 10, key=f"amount_{cur}")
        df = load_market(key)
        start = df.index[0].strftime("%Y")
        span = st.radio(t["history"], SPANS, index=remembered("span", SPANS, "3y"), key=f"span_{lang}",
                        format_func=lambda s: t["hist_opts"][s].format(start=start))
        st.session_state["chosen_span"] = span

    country = country_name(info["country"], t)
    last = df.iloc[-1]
    now = float(last["lgbm"])
    typical = float(df["lgbm"].median())
    percentile = 100 * float((df["lgbm"] < now).mean())

    st.title("ASEAN Risk Lens")
    st.markdown(t["subtitle"])
    st.subheader(f"{country} · {info['name']}")
    st.caption(t["asof"].format(date=day(df.index[-1], lang)))

    c1, c2, c3 = st.columns(3)
    c1.metric(t["vol_label"], f"{num(now, lang)}%", delta=t["vs_usual"].format(delta=num(now - typical, lang)),
              delta_color="inverse", help=t["vol_help"], border=True)
    c2.metric(t["level_label"], t["levels"][risk_level(percentile)],
              delta=t["level_caption"].format(pct=f"{percentile:.0f}", start=start), delta_color="off",
              delta_arrow="off", help=t["level_help"].format(start=start), border=True)
    c3.metric(t["var_label"], f"{num(float(last['var99']), lang, 2)}%", help=t["var_help"], border=True)

    st.markdown(f"#### {t['money_title'].format(amount=money(amount, cur, lang))}")
    move = amount * now / 100 * WEEK
    loss99 = amount * (1 - math.exp(-float(last["var99"]) / 100))  # VaR is a log-return loss
    loss95 = amount * (1 - math.exp(-float(last["var95"]) / 100))
    st.markdown(t["week_move"].format(move=money(round_sig(move), cur, lang)))
    st.markdown(t["var99_text"].format(v99=money(round_sig(loss99), cur, lang), p99=num(float(last["var99"]), lang, 2)))
    st.markdown(t["var95_text"].format(v95=money(round_sig(loss95), cur, lang), p95=num(float(last["var95"]), lang, 2)))
    bt = info["var_backtest"]
    st.caption(t["backtest"].format(first=info["test_first"][:4], last=info["test_last"][:4],
                                    hit99=num(bt["99"]["hit_rate_pct"], lang, 2),
                                    hit95=num(bt["95"]["hit_rate_pct"], lang, 2)))

    st.markdown(f"#### {t['chart_title']}")
    window = {"1y": pd.DateOffset(years=1), "3y": pd.DateOffset(years=3)}.get(span)
    shown = df.loc[df.index[-1] - window:] if window is not None else df
    st.altair_chart(forecast_chart(shown, t, lang), width="stretch")
    st.caption(t["chart_caption"])

    st.markdown(f"#### {t['table_title'].format(country=country)}")
    vs = info["lgbm_vs_best_garch"]
    garch = t["models"][info["best_garch"]]
    verdict = ("verdict_win" if vs["dqlike"] < 0 and vs["dm_p"] < 0.05
               else "verdict_ahead" if vs["dqlike"] < 0 else "verdict_behind")
    st.markdown(t[verdict].format(country=country, garch=garch, p=p_text(vs["dm_p"], lang)))
    rows = []
    for model, s in sorted(info["scores"].items(), key=lambda kv: kv[1]["dqlike"]):
        sig = t["benchmark"] if s["dm_p"] is None else (t["yes"] if s["dm_p"] < 0.05 else t["no"])
        rows.append({t["cols"]["model"]: t["models"][model],
                     t["cols"]["dqlike"]: ("+" if s["dqlike"] > 0 else "") + num(s["dqlike"], lang, 4),
                     t["cols"]["sig"]: sig,
                     t["cols"]["bias"]: ("+" if s["bias_pct"] > 0 else "") + num(s["bias_pct"], lang, 1) + "%"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(t["table_caption"].format(first=info["test_first"], last=info["test_last"]))

    with st.expander(t["how_title"]):
        st.markdown(t["how"])

    st.info(t["disclaimer"])
    st.caption(t["source"].format(repo=REPO))


main()
