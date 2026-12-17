"""The ASEAN stock indices studied in this project.

Yahoo Finance gives long daily histories for Indonesia, Singapore and Malaysia.
For Thailand, the Philippines and Vietnam it only returns the latest day
(checked December 2026), so those three are loaded from a CSV you download by
hand and save in data/manual/. See data/manual/README.md.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Market:
    key: str            # short name used for file names and on the command line
    name: str           # full index name, for charts and the paper
    country: str
    yahoo: str | None   # Yahoo Finance ticker, or None if it must come from a manual CSV


MARKETS: dict[str, Market] = {
    m.key: m
    for m in [
        Market("jkse", "Jakarta Composite Index", "Indonesia", "^JKSE"),
        Market("sti", "Straits Times Index", "Singapore", "^STI"),
        Market("klci", "FTSE Bursa Malaysia KLCI", "Malaysia", "^KLSE"),
        Market("set", "SET Index", "Thailand", None),
        Market("psei", "PSEi", "Philippines", None),
        Market("vnindex", "VN-Index", "Vietnam", None),
    ]
}


def get_market(key: str) -> Market:
    try:
        return MARKETS[key.lower()]
    except KeyError:
        raise KeyError(f"Unknown market '{key}'. Choose from: {', '.join(MARKETS)}") from None
