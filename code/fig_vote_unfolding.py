"""Figure: one vote unfolding, seen from both perspectives.

A community of 100 with 60 members in favour votes in random order (fixed seed).
Panel a follows the credibility of acceptance under random arrival and under the
2018 formula; panel b follows the tipping non-voter share, the yes share among
those who have not voted below which the full result would be overturned. Ticks
mark the vote at which each rule first has quorum.

Run ``python fig_vote_unfolding.py [output.png]`` from this folder.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np

import paper_tables as pt
import statquorum as sq

N = 100
IN_FAVOUR = 60
LEVEL = 0.90
RHO = 0.2
SEED = 2026

# (key, label) in the order the rules are listed
RULES = [("random", "Random arrival, 90%"), ("legacy", "2018 formula, 90%"),
         ("every", "Safe for every community"), ("rho", f"Correlation ≤ {RHO}"),
         ("absolute", "Absolute majority")]


def simulate(seed: int = SEED) -> dict:
    """One random order of arrival and everything the figure shows about it."""
    rng = np.random.default_rng(seed)
    votes = rng.permutation(np.r_[np.ones(IN_FAVOUR, int), np.zeros(N - IN_FAVOUR, int)])
    yes = np.cumsum(votes)[:-1]              # tallies after 1 .. N-1 votes
    cast = np.arange(1, N)
    no = cast - yes
    every = pt.decision_tables(N, 1 - LEVEL)["every population"]
    out = {
        "cast": cast, "yes": yes, "no": no,
        "random": np.array([sq.random_arrival_credibility(y, z, N, leading=False) for y, z in zip(yes, no)]),
        "legacy": np.array([sq.legacy_credibility(y, z, N, leading=False) for y, z in zip(yes, no)]),
        "tipping_share": np.array([sq.tipping_points(y, z, N).nonvoter_yes_share for y, z in zip(yes, no)]),
    }
    accepted = {
        "random": out["random"] >= LEVEL,
        "legacy": out["legacy"] >= LEVEL,
        "every": np.array([every[y, z] == pt.ACCEPT for y, z in zip(yes, no)]),
        "rho": np.array([pt.curve_rule_accepts(y, z, N, RHO) for y, z in zip(yes, no)]),
        "absolute": yes > 0.5 * N,
    }
    out["first_call"] = {k: (int(cast[np.argmax(v)]) if v.any() else None) for k, v in accepted.items()}
    return out


def draw(axes, data: dict | None = None) -> dict:
    data = data or simulate()
    ax_a, ax_b = axes
    dark, mid, accent, light = "#222222", "#6B6B6B", "#1F5FA8", "#8FB4DD"
    cast = data["cast"]

    ax_a.plot(cast, data["random"], color=accent, lw=1.2, ls="-.", label="Random arrival")
    ax_a.plot(cast, data["legacy"], color=accent, lw=1.6, ls="-", label="2018 formula, c = 10")
    ax_a.axhline(LEVEL, color=mid, lw=0.8, ls=":")
    ax_a.text(N - 1, LEVEL + 0.015, "90% level", ha="right", va="bottom", color=mid,
              fontsize=plt.rcParams["legend.fontsize"])
    ax_a.set_ylim(0, 1.04)
    ax_a.set_ylabel("Credibility of acceptance")
    ax_a.legend(loc="lower right", frameon=False)

    share = np.clip(data["tipping_share"], 0, None)
    ax_b.plot(cast, share, color=dark, lw=1.4)
    ax_b.fill_between(cast, 0, share, color=light, alpha=0.35, lw=0)
    ax_b.set_ylim(0, 0.62)
    ax_b.set_yticks([0, 0.2, 0.4, 0.6])
    ax_b.set_yticklabels(["0", "20", "40", "60"])
    ax_b.set_ylabel("Non-voters' yes share\nthat would overturn (%)")
    ax_b.set_xlabel("Votes cast (of 100 members)")
    ax_b.set_xlim(0, N)

    # first vote at which each rule has quorum, as labelled ticks along the top of panel b
    styles = {"random": (accent, "-."), "legacy": (accent, "-"), "every": (dark, "--"),
              "rho": (mid, "--"), "absolute": (dark, "-")}
    for key, label in RULES:
        t = data["first_call"][key]
        if t is None:
            continue
        colour, ls = styles[key]
        for ax in (ax_a, ax_b):
            ax.axvline(t, color=colour, lw=0.8, ls=ls, alpha=0.8, zorder=1)
    for ax in (ax_a, ax_b):
        ax.grid(True, axis="y", color="#E6E6E6", lw=0.6)
        ax.set_axisbelow(True)
    return data


def add_call_labels(ax, data: dict) -> None:
    """Name each rule above panel a at the vote where it first has quorum."""
    small = plt.rcParams["legend.fontsize"]
    calls = sorted((data["first_call"][k], label) for k, label in RULES if data["first_call"][k])
    for i, (t, label) in enumerate(calls):
        ax.annotate(f"{label}: vote {t}", xy=(t, 1.04), xytext=(t, 1.10 + 0.085 * (len(calls) - 1 - i)),
                    xycoords=("data", "data"), textcoords=("data", "data"), annotation_clip=False,
                    ha="left" if t < 60 else "right", va="bottom", fontsize=small, color="#222222",
                    arrowprops=dict(arrowstyle="-", color="#6B6B6B", lw=0.6, shrinkA=0, shrinkB=0,
                                    relpos=(0.0 if t < 60 else 1.0, 0.0)))


def main(path: str = "vote_unfolding.png") -> None:
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.6), sharex=True, layout="constrained",
                             height_ratios=[1.25, 1])
    data = draw(axes)
    add_call_labels(axes[0], data)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:2])
