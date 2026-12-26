"""Figure for the note on the frontier: a rule that means what it says.

A community of 100, simple majority; one side, unknown which, is up to twice as eager to
vote. Panel a: wrong calls each rule says it will make against the wrong calls it makes,
as the level moves. Panel b: votes against wrong calls for the same rules, with the best
rules found by search.

Run ``python fig_calibrated.py [folder]`` after ``frontier_calibrated.py`` and
``frontier.py`` have written their tables.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator

N = 100
WIDTH = 5.5
NEW = "#7A3E9D"       # whole votes with an explicit allowance for eagerness
OURS = "#0F6E84"      # the paper's current rule
TYPICAL = "#C0871F"   # random-sample rule
INK = "#2E3440"
SOFT = "#6B6B6B"
BAND = "#E9E0F0"

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "paper" / "tables" / "frontier"
WORLD = "one side up to 2x"


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SOFT)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK, width=0.6, length=3, direction="out")


def _percent_axis(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(lambda v, _: f"{v:g}%")


def draw(folder: Path) -> Path:
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    cal = np.load(TABLES / f"calibrated_N{N}.npz")
    found = np.load(TABLES / "frontier_curves.npz")["selection"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.95), gridspec_kw={"wspace": 0.42})

    # ---- panel a: stated against made ---------------------------------------------------
    lo, hi = 0.008, 40
    a.plot([lo, hi], [lo, hi], color=SOFT, lw=0.7, ls=(0, (4, 3)), zorder=1)
    new = cal[f"2x|{WORLD}"]
    mild, harsh = cal["2x|random order"], cal["2x|supporters 2x"]
    grid = np.geomspace(0.02, 30, 80)
    def made_at(rows):
        keep = rows[:, 3] > 0
        return np.exp(np.interp(np.log(grid), np.log(100 * rows[keep, 2][::-1]), np.log(100 * rows[keep, 3][::-1])))
    a.fill_between(grid, made_at(mild), made_at(harsh), color=BAND, lw=0, zorder=0)
    for key, colour, width in ((f"none|{WORLD}", TYPICAL, 1.1), (f"ours|{WORLD}", OURS, 1.1), (f"2x|{WORLD}", NEW, 1.8)):
        rows = cal[key]
        keep = rows[:, 3] > 0
        a.plot(100 * rows[keep, 2], 100 * rows[keep, 3], color=colour, lw=width, zorder=3)
        at90 = rows[np.isclose(rows[:, 0], 0.1)][0]
        a.plot(100 * at90[2], 100 * at90[3], "o", ms=4.2, color=colour, mec="white", mew=0.6, zorder=4)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlim(hi, lo); a.set_ylim(lo, hi)
    _percent_axis(a.xaxis, [10, 1, 0.1, 0.01]); _percent_axis(a.yaxis, [10, 1, 0.1, 0.01])
    a.set_xlabel("Wrong calls the rule says it makes")
    a.set_ylabel("Wrong calls it makes")
    a.text(0.011, 30, "more wrong calls\nthan it says", color=SOFT, fontsize=7, ha="right", va="top",
           linespacing=1.15)
    a.text(33, 0.0105, "fewer wrong calls\nthan it says", color=SOFT, fontsize=7, ha="left", va="bottom",
           linespacing=1.15)
    a.set_title("a", loc="left", fontweight="bold", fontsize=10, x=-0.3)

    # ---- panel b: votes against wrong calls -------------------------------------------
    keep = found[:, 1] > 0
    b.plot(found[keep, 0], 100 * found[keep, 1], color=INK, lw=0.9, ls=(0, (4, 2)), zorder=2)
    ends = {}
    for key, colour, width in ((f"none|{WORLD}", TYPICAL, 1.1), (f"ours|{WORLD}", OURS, 1.1), (f"2x|{WORLD}", NEW, 1.8)):
        rows = cal[key]
        keep = rows[:, 3] > 0
        b.plot(rows[keep, 1], 100 * rows[keep, 3], color=colour, lw=width, zorder=3)
        at90 = rows[np.isclose(rows[:, 0], 0.1)][0]
        b.plot(at90[1], 100 * at90[3], "o", ms=4.2, color=colour, mec="white", mew=0.6, zorder=4)
        ends[key] = at90
    b.set_yscale("log")
    b.set_xlim(0, 70); b.set_ylim(lo, hi)
    _percent_axis(b.yaxis, [10, 1, 0.1, 0.01])
    b.set_xticks([0, 20, 40, 60])
    b.set_xlabel("Votes before the call, on average")
    b.set_ylabel("Wrong calls made")
    b.set_title("b", loc="left", fontweight="bold", fontsize=10, x=-0.3)
    for ax in (a, b):
        _clean(ax)
    handles = [Line2D([], [], color=NEW, lw=1.8), Line2D([], [], color=OURS, lw=1.1),
               Line2D([], [], color=TYPICAL, lw=1.1), Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2))),
               Patch(color=BAND), Line2D([], [], color=SOFT, lw=0, marker="o", ms=4.2, mec="white", mew=0.6)]
    labels = ["Whole votes; one side may be twice as eager", "Current rule (a vote counts as a tenth)",
              "Whole votes, no allowance", "Best rules found by search",
              "First rule, in milder and harsher worlds", "Each rule at its 90% level"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=2, frameon=False,
               fontsize=7, handlelength=2.2, columnspacing=2.0, labelcolor=INK)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "calibrated.png"
    fig.savefig(path, dpi=400, bbox_inches="tight")
    return path


if __name__ == "__main__":
    print(draw(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "paper" / "figures"))
