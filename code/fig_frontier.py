"""Figure for the note on the frontier: attention against wrong calls.

Panel a: votes arrive in random order. The exact frontier, and where each rule of the
paper sits. Panel b: one side is up to twice as eager to vote. The same rules, the best
rules found by search, and the best found when the rule is told which side is eager.

Run ``python fig_frontier.py [folder]``. Curves are read from
``paper/tables/frontier/frontier_curves.npz`` if ``frontier.py`` has written it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

import frontier as fr

N = 100
WIDTH = 5.5
OURS = "#0F6E84"
TYPICAL = "#C0871F"
AUDIT = "#6C7A89"
FIXED = "#9A9A9A"
INK = "#2E3440"
SOFT = "#6B6B6B"
REACH = "#EEF0F2"

HERE = Path(__file__).resolve().parent
CURVES = HERE.parent / "paper" / "tables" / "frontier" / "frontier_curves.npz"
FLOOR = 0.01          # lowest wrong-call rate drawn, in percent


def compute() -> dict:
    if CURVES.exists():
        saved = np.load(CURVES)
        random, selection, known = saved["random"][:, 1:], saved["selection"], saved["known"]
    else:
        random = fr.frontier(N, np.geomspace(1e-7, 0.5, 141))[:, 1:]
        selection = fr.lower_envelope(fr.selection_frontier(N)[:, 1:])
        known = fr.lower_envelope(fr.known_selection_frontier(N)[:, 1:])
    data = {"random frontier": random[np.argsort(random[:, 0])], "selection found": selection,
            "selection known": known}
    C_sample, C_ours = fr.credibility(N, N), fr.credibility(N, 10.0)
    rules = {"sample": fr.level_table(C_sample, 0.10), "audit": fr.audit_table(N, 0.10),
             "ours": fr.level_table(C_ours, 0.10), "fixed 30": fr.fixed_quorum_table(N, 30),
             "fixed 50": fr.fixed_quorum_table(N, 50), "early 30": fr.early_closing_table(N, 30),
             "early 50": fr.early_closing_table(N, 50), "absolute": fr.absolute_majority_table(N)}
    for tag, eagerness in (("random", (1.0,)), ("selection", fr.SELECTION)):
        data[tag] = {name: fr.performance(t, eagerness) for name, t in rules.items()}
        data[tag]["fixed line"] = np.array([fr.performance(fr.fixed_quorum_table(N, q), eagerness)
                                            for q in range(3, 71)])
    return data


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SOFT)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(length=2.5, color=SOFT)


def _axes(ax):
    ax.set_yscale("log")
    ax.set_xlim(0, 74)
    ax.set_ylim(FLOOR, 40)
    ax.set_xticks([0, 20, 40, 60])
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["0.01", "0.1", "1", "10"])
    ax.set_xlabel("votes before the call (average)")
    _clean(ax)


def _curve(ax, pts, **kw):
    keep = 100 * pts[:, 1] >= FLOOR * 0.5
    ax.plot(pts[keep, 0], 100 * pts[keep, 1], **kw)


def _points(ax, perf, labels: bool):
    marks = (("fixed 30", FIXED, "D", 22), ("fixed 50", FIXED, "D", 22), ("sample", TYPICAL, "^", 30),
             ("audit", AUDIT, "s", 24), ("ours", OURS, "o", 42))
    for name, colour, marker, size in marks:
        a, e = perf[name]
        ax.scatter([a], [100 * e], s=size, marker=marker, color=colour, zorder=5,
                   edgecolor="white", linewidth=0.6)
    a, _ = perf["absolute"]
    ax.scatter([a], [FLOOR], s=46, marker="*", color=INK, zorder=6, clip_on=False,
               edgecolor="white", linewidth=0.5)


def draw(data: dict, path: str | Path):
    small, tick = plt.rcParams["legend.fontsize"], plt.rcParams["xtick.labelsize"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.05), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.985, top=0.9, bottom=0.15, wspace=0.07)

    # ---- a: random order ------------------------------------------------------------
    ax = axes[0]
    _axes(ax)
    front = data["random frontier"]
    keep = 100 * front[:, 1] >= FLOOR * 0.5
    ax.fill_between(front[keep, 0], FLOOR * 0.5, 100 * front[keep, 1], color=REACH, lw=0, zorder=0)
    ax.fill_betweenx([FLOOR * 0.5, 40], 0, front[keep, 0].min(), color=REACH, lw=0, zorder=0)
    perf = data["random"]
    line = data["random"]["fixed line"]
    ax.plot(line[:, 0], 100 * line[:, 1], color=FIXED, lw=1.0, ls=(0, (4, 2)), zorder=2)
    _curve(ax, front, color=INK, lw=2.0, solid_capstyle="round", zorder=4)
    for q in ("30", "50"):                       # the fixed quorum without its waste
        a0, e0 = perf[f"fixed {q}"]
        a1, _ = perf[f"early {q}"]
        ax.annotate("", (a1, 100 * e0), (a0 - 1.2, 100 * e0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=SOFT, shrinkA=0, shrinkB=0,
                                    mutation_scale=6))
    _points(ax, perf, labels=True)
    ax.set_ylabel("wrong calls (%)")
    ax.set_title("Votes arrive in random order", loc="left", color=INK)
    ax.text(4, 0.02, "out of reach", color=SOFT, fontsize=small, style="italic", va="center")
    ax.text(15.5, 0.55, "frontier", color=INK, fontsize=small, fontweight="bold", rotation=-52,
            ha="center", va="center")
    ax.text(51.5, 100 * perf["fixed 50"][1] * 1.25, "fixed quorums", color=SOFT, fontsize=small,
            va="bottom", ha="left")
    ax.text(31.5, 9.3, "30%", color=SOFT, fontsize=tick, va="bottom", ha="center")
    ax.text(50, 2.25, "50%", color=SOFT, fontsize=tick, va="top", ha="center")
    ax.text(perf["sample"][0] + 2, 100 * perf["sample"][1] * 1.9, "random-\nsample rule", color="#8A6212",
            fontsize=small, va="bottom", ha="left", linespacing=1.05)
    ax.text(perf["audit"][0] - 2.5, 100 * perf["audit"][1] * 0.62, "audit\nrule", color="#4E5A66",
            fontsize=small, va="top", ha="right", linespacing=1.05)
    ax.text(perf["ours"][0] + 2.2, 100 * perf["ours"][1], "our rule", color=OURS, fontsize=small,
            fontweight="bold", va="center", ha="left")
    ax.text(73.5, FLOOR * 1.5, "absolute majority:\nnever wrong", color=INK, fontsize=tick,
            va="bottom", ha="right", linespacing=1.1)
    a, e = perf["ours"]                          # how far inside the frontier our rule sits
    on_frontier = fr.frontier_votes_at(np.column_stack([front[:, 0] * 0, front]), e)
    ax.plot([on_frontier + 1.6, a - 2.2], [100 * e, 100 * e], color=OURS, lw=0.7, zorder=3)
    ax.text((on_frontier + a) / 2 + 1.5, 100 * e * 1.3, f"{a - on_frontier:.0f} votes", color=OURS,
            fontsize=tick, va="bottom", ha="center")

    # ---- b: one side more eager -----------------------------------------------------
    ax = axes[1]
    _axes(ax)
    found, known = data["selection found"], data["selection known"]
    keep = 100 * known[:, 1] >= FLOOR * 0.5
    ax.fill_between(known[keep, 0], FLOOR * 0.5, 100 * known[keep, 1], color=REACH, lw=0, zorder=0)
    perf = data["selection"]
    line = perf["fixed line"]
    ax.plot(line[:, 0], 100 * line[:, 1], color=FIXED, lw=1.0, ls=(0, (4, 2)), zorder=2)
    _curve(ax, known, color=INK, lw=1.1, ls=(0, (1, 1.6)), zorder=3)
    _curve(ax, found, color=INK, lw=2.0, solid_capstyle="round", zorder=4)
    _points(ax, perf, labels=False)
    ax.set_title("One side votes up to twice as early", loc="left", color=INK)
    ax.text(43.5, 0.5, "best rules\nfound", color=INK, fontsize=small, fontweight="bold",
            va="center", ha="left", linespacing=1.05)
    ax.text(13, 0.05, "told which\nside is early", color=INK, fontsize=small, va="center", ha="center",
            linespacing=1.05)
    y = 0.13
    x0 = float(np.interp(y, 100 * found[::-1, 1], found[::-1, 0]))
    x1 = float(np.interp(y, 100 * known[::-1, 1], known[::-1, 0]))
    ax.annotate("", (x1 + 0.8, y), (x0 - 0.8, y),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=OURS, shrinkA=0, shrinkB=0, mutation_scale=7))
    ax.text(x0 + 1.5, y, "knowing more\nabout the silent", color=OURS, fontsize=small, va="center",
            ha="left", linespacing=1.05)
    for a, letter, dx in zip(axes, "ab", (-0.2, -0.05)):
        a.text(dx, 1.04, letter, transform=a.transAxes, fontweight="bold",
               fontsize=plt.rcParams["font.size"] + 1, va="bottom", ha="left", color=INK)
    fig.savefig(path)
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 400})
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    out = folder / "frontier.png"
    plt.close(draw(compute(), out))
    print(out)
