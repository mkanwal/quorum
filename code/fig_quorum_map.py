"""Figure: the quorum map.

Turnout against the lead needed for a statistical quorum, one curve per
assumption about non-voters, for a community of 100 deciding by simple majority
at the 90% level, with example tallies placed on it.

Run ``python fig_quorum_map.py [output.png]`` from this folder.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import statquorum as sq

N = 100          # community size for the two curves that depend on it
LEVEL = 0.90     # credibility required
TAU = 0.5        # simple majority
DEPLOYED = "#7A3E9D"   # colour of rules in deployed use

# (label, yes, no, population)
TOY_TALLIES = [("35–0", 35, 0, 100), ("15–5", 15, 5, 100),
               ("21–10", 21, 10, 100), ("41–39", 41, 39, 100)]
REAL_VOTES = [("Brexit 2016", 17410742, 16141241, 46500001),
              ("US 2016 popular vote", 65853516, 62984825, 230585915)]


def lead_needed(credibility, n: int) -> float:
    """Smallest lead at which ``credibility(yes, no)`` reaches LEVEL with n votes cast."""
    for yes in range(math.floor(TAU * n) + 1, n + 1):
        if credibility(yes, n - yes) >= LEVEL:
            return yes / n - TAU
    return float("nan")


def compute_curves() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    cast = np.arange(1, N)
    f = cast / N
    random_arrival = np.array([lead_needed(
        lambda y, z: sq.random_arrival_credibility(y, z, N, leading=False), n) for n in cast])
    legacy = np.array([lead_needed(
        lambda y, z: sq.legacy_credibility(y, z, N, leading=False), n) for n in cast])
    fine = np.linspace(0.01, 0.995, 400)

    def clip(lead):
        return np.where(lead <= 0.5, lead, np.nan)

    return {
        "random": (f, random_arrival),
        "legacy": (f, legacy),
        "rho01": (fine, clip(np.array([sq.lead_required_bounded_correlation(t, 0.1) for t in fine]))),
        "rho03": (fine, clip(np.array([sq.lead_required_bounded_correlation(t, 0.3) for t in fine]))),
        # yes votes alone must exceed half of the N members (whole votes, as for the two curves above)
        "none": (f, clip((math.floor(TAU * N) + 1) / cast - TAU)),
        "aqb": (fine, np.array([sq.lead_required_adaptive_quorum_biasing(t) for t in fine])),
    }


def draw(ax, curves=None):
    curves = curves or compute_curves()
    dark, mid, accent = "#222222", "#6B6B6B", "#1F5FA8"

    ax.plot(*curves["aqb"], color=DEPLOYED, lw=1.3, ls=(0, (6, 1.5, 1, 1.5, 1, 1.5)))
    ax.plot(*curves["none"], color=dark, lw=1.6, ls="-")
    ax.plot(*curves["rho03"], color=mid, lw=1.2, ls="--")
    ax.plot(*curves["rho01"], color=mid, lw=1.2, ls=":")
    ax.plot(*curves["legacy"], color=accent, lw=1.6, ls="-")
    ax.plot(*curves["random"], color=accent, lw=1.2, ls="-.")
    ax.axvline(0.30, color="#B0452C", lw=1.0, ls=(0, (1, 1)))

    halo = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
    small = plt.rcParams["legend.fontsize"]
    # label offsets in points, chosen so that no label sits on a curve
    offsets = {"35–0": ((6, 0), "left", "center"), "15–5": ((-6, 3), "right", "bottom"),
               "21–10": ((7, -1), "left", "center"), "41–39": ((0, -7), "center", "top"),
               "Brexit 2016": ((6, 4), "left", "bottom"),
               "US 2016 popular vote": ((-7, 0), "right", "center")}
    for label, yes, no, pop in TOY_TALLIES:
        t = sq.tipping_points(yes, no, pop)
        xy, ha, va = offsets[label]
        ax.plot(t.turnout, t.lead, "o", ms=4.5, color=dark, zorder=5)
        ax.annotate(label, (t.turnout, t.lead), xytext=xy, textcoords="offset points",
                    fontsize=small, color=dark, ha=ha, va=va, bbox=halo, zorder=6)
    for label, yes, no, pop in REAL_VOTES:
        t = sq.tipping_points(yes, no, pop)
        xy, ha, va = offsets[label]
        ax.plot(t.turnout, t.lead, "D", ms=4.5, mfc="white", mec=dark, mew=1.0, zorder=5)
        ax.annotate(label, (t.turnout, t.lead), xytext=xy, textcoords="offset points",
                    fontsize=small, color=dark, ha=ha, va=va, bbox=halo, zorder=6)

    ax.set_yscale("log")
    ax.set_ylim(0.006, 0.62)
    ax.set_xlim(0, 1.0)
    ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0", "20", "40", "60", "80", "100"])
    ax.set_xlabel("Turnout (% of members who have voted)")
    ax.set_ylabel("Lead over 50% among votes cast\n(percentage points)")
    ax.grid(True, which="major", color="#E6E6E6", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    return curves


def add_legend(fig, ax):
    from matplotlib.lines import Line2D
    dark, mid, accent = "#222222", "#6B6B6B", "#1F5FA8"
    handles = [
        Line2D([], [], color=dark, lw=1.6, ls="-", label="No assumption (absolute majority)"),
        Line2D([], [], color=mid, lw=1.2, ls="--", label="Correlation of voting with opinion ≤ 0.3"),
        Line2D([], [], color=mid, lw=1.2, ls=":", label="Correlation of voting with opinion ≤ 0.1"),
        Line2D([], [], color=accent, lw=1.6, ls="-", label="2018 formula, c = 10 (90% credibility)"),
        Line2D([], [], color=accent, lw=1.2, ls="-.", label="Random arrival (90% credibility)"),
        Line2D([], [], color=DEPLOYED, lw=1.3, ls=(0, (6, 1.5, 1, 1.5, 1, 1.5)),
               label="Polkadot adaptive quorum biasing"),
        Line2D([], [], color="#B0452C", lw=1.0, ls=(0, (1, 1)), label="Fixed 30% quorum (any lead to its right)"),
        Line2D([], [], color=dark, marker="o", ms=4.5, ls="none", label="Example tallies, 100 members"),
        Line2D([], [], color=dark, marker="D", ms=4.5, mfc="white", ls="none", label="National votes"),
    ]
    return fig.legend(handles=handles, loc="outside right center", ncols=1)


def main(path: str = "quorum_map.png") -> None:
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(figsize=(7.0, 3.4), layout="constrained")
    draw(ax)
    add_legend(fig, ax)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("quorum_map.png")))
