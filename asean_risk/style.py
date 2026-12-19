"""One chart style for every figure: quiet axes, hairline grid, fixed colours.

Colours follow a fixed categorical order (slot 1 blue, 2 orange, 3 aqua,
4 yellow), checked for colour-blind separation. Text is always dark or grey
ink; colour only marks which series a line or bar belongs to.
"""

import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_2 = "#191919", "#666666"
GRID, BAND = "#e5e5e5", "#efefef"

MODEL_NAMES = {
    "hist_21": "Historical 21d",
    "hist_63": "Historical 63d",
    "hist_252": "Historical 252d",
    "ewma": "EWMA (benchmark)",
    "garch_n": "GARCH",
    "garch_t": "GARCH-t",
    "gjr_n": "GJR-GARCH",
    "gjr_t": "GJR-GARCH-t",
    "har": "HAR",
    "lgbm": "LightGBM",
}

# model family -> colour, for charts that compare families
FAMILY = {
    "hist_21": "Baselines", "hist_63": "Baselines", "hist_252": "Baselines", "ewma": "Baselines",
    "garch_n": "GARCH family", "garch_t": "GARCH family", "gjr_n": "GARCH family", "gjr_t": "GARCH family",
    "har": "HAR", "lgbm": "LightGBM",
}
FAMILY_COLOR = {"Baselines": BLUE, "GARCH family": ORANGE, "HAR": AQUA, "LightGBM": YELLOW}


def apply() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.4,
    })


def suptitle(fig, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=12, fontweight="bold")
