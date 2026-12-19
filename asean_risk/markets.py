"""The ASEAN stock indices studied in this project, plus the VIX.

Yahoo Finance gives long daily histories for Indonesia, Singapore and Malaysia.
For Thailand, the Philippines and Vietnam it only returns the latest day
(checked December 2026), so those three are loaded from CSVs you download by
hand and save in data/manual/. See data/manual/README.md.

The VIX (the US "fear index") is not a study market: it is only used as an
input to the machine-learning model.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Market:
    key: str            # short name used for file names and on the command line
    name: str           # full index name, for charts and the paper
    country: str
    yahoo: str | None   # Yahoo Finance ticker, or None if it must come from a manual CSV
    start: str = "2000-01-01"  # first date used in the study (see EVALUATION_DESIGN.md)
    currency: str = ""  # for plain-language risk numbers in the app
    study: bool = True  # False for helper series such as the VIX


MARKETS: dict[str, Market] = {
    m.key: m
    for m in [
        Market("jkse", "Jakarta Composite Index", "Indonesia", "^JKSE", currency="IDR"),
        Market("sti", "Straits Times Index", "Singapore", "^STI", currency="SGD"),
        Market("klci", "FTSE Bursa Malaysia KLCI", "Malaysia", "^KLSE", currency="MYR"),
        Market("set", "SET Index", "Thailand", None, currency="THB"),
        # Investing.com's PSEi history starts in November 2011.
        Market("psei", "PSEi", "Philippines", None, start="2011-01-01", currency="PHP"),
        # Before 2005 most VN-Index days have no high/low (close-only data).
        Market("vnindex", "VN-Index", "Vietnam", None, start="2005-01-01", currency="VND"),
        Market("vix", "CBOE Volatility Index", "United States", "^VIX", study=False),
    ]
}

# The six ASEAN markets, in the order used in every table and chart.
STUDY_MARKETS: list[str] = [k for k, m in MARKETS.items() if m.study]


def get_market(key: str) -> Market:
    try:
        return MARKETS[key.lower()]
    except KeyError:
        raise KeyError(f"Unknown market '{key}'. Choose from: {', '.join(MARKETS)}") from None


def label(key: str) -> str:
    """'Indonesia · Jakarta Composite Index', for chart titles and tables."""
    m = get_market(key)
    return f"{m.country} · {m.name}"
