"""The storyboard figures of the paper.

Each figure states one sentence of the story:

1. the idea        a partial vote is a statement about the people who have not voted
2. the framework   every quorum rule is a curve, and every curve is an assumption
3. live watching   calling early is cheap when voters are typical and wrong when not
4. time            opposition arrives late, and a rule that knows it stops erring
5. attention       the same votes, spent where the evidence is thin
6. the frontier    three ways to do better: stop wasting votes, choose a price, learn more

``compute()`` returns every number the figures draw (exact, by dynamic programming,
except the Wikipedia tables, read from ``paper/tables/arrivals``, and the frontier,
read from ``paper/tables/frontier/closing_figure.csv``, which ``frontier_closing_data.py``
writes).  ``draw_all(folder)`` writes the PNG files.  Run ``python fig_story.py [folder]``.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from scipy.stats import hypergeom

import paper_tables as pt
import statquorum as sq

N = 100            # community size in every toy example
LEVEL = 0.90       # probability required for a call
C = 10.0           # the rule's parameter
WIDTH = 5.5        # printed width in inches (single column, EC style)

# One colour per assumption, kept across all five figures.
OURS = "#0F6E84"       # our rule: non-voters may differ from voters
TYPICAL = "#C0871F"    # voters are a random sample of the community
NOTHING = "#2E3440"    # nothing is assumed about non-voters
AUDIT = "#6C7A89"      # the audit rule (random order, every community)
FIXED = "#9A9A9A"      # fixed participation quorum
ALARM = "#C8452B"      # wrong calls only
SILENT = "#DADDE1"     # members who have not voted
INK = "#2E3440"
SOFT = "#6B6B6B"

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "paper" / "tables" / "arrivals"
FRONTIER_TABLE = HERE.parent / "paper" / "tables" / "frontier" / "closing_figure.csv"


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

def _share_needed(credibility, n: int) -> float:
    """Yes share of n votes at which credibility(yes, n - yes) crosses LEVEL.

    Tallies are whole numbers; the crossing is interpolated between the last tally
    that falls short and the first that suffices, so the curve is smooth.  Every
    whole tally above the curve suffices and every one below falls short.
    """
    previous = None
    for yes in range(n // 2, n + 1):
        value = credibility(yes, n - yes)
        if value >= LEVEL:
            if previous is None:
                return yes / n
            return (yes - 1 + (LEVEL - previous) / (value - previous)) / n
        previous = value
    return float("nan")


def map_curves() -> dict[str, np.ndarray]:
    """Yes share of the votes cast needed at each number of votes cast, N = 100."""
    cast = np.arange(1, N)
    ours = np.array([_share_needed(lambda y, z: sq.rule_credibility(y, z, N, c=C), n) for n in cast])
    typical = np.array([_share_needed(
        lambda y, z: sq.random_arrival_credibility(y, z, N, leading=False), n) for n in cast])
    nothing = (N / 2 + 0.5) / cast                # between 50 and 51 yes votes of 100 members
    nothing = np.where(nothing <= 1.0, nothing, np.nan)
    smooth_ours, smooth_typical = _smooth(ours), _smooth(typical)
    # an absolute majority always suffices, so no rule needs more than that
    with np.errstate(invalid="ignore"):
        smooth_ours = np.where(nothing < smooth_ours, nothing, smooth_ours)
        smooth_typical = np.where(smooth_ours < smooth_typical, smooth_ours, smooth_typical)
    return {"cast": cast, "ours": smooth_ours, "typical": smooth_typical, "nothing": nothing,
            "ours_exact": ours, "typical_exact": typical}


def _smooth(values: np.ndarray) -> np.ndarray:
    """Average each point with its neighbours, weights 1-2-1.

    With whole votes the share needed zigzags by a point or two between odd and even
    numbers of votes cast; the average removes that and nothing else.
    """
    out = values.copy()
    for i in range(len(values)):
        window = [(values[j], w) for j, w in ((i - 1, 1), (i, 2), (i + 1, 1))
                  if 0 <= j < len(values) and not np.isnan(values[j])]
        if not np.isnan(values[i]):
            out[i] = sum(v * w for v, w in window) / sum(w for _, w in window)
    return out


def live() -> dict[str, np.ndarray]:
    """Wrong-call probability and mean votes at the call for every split of 100."""
    tables = pt.decision_tables(N, 1 - LEVEL, c=C)
    names = {"typical": "random arrival", "ours": "rule", "audit": "every population"}
    out: dict[str, np.ndarray] = {"members": np.arange(N + 1)}
    for eager, tag in ((1.0, "random"), (2.0, "early")):
        for key, name in names.items():
            rows = [pt.live_watching(N, m, tables[name], eagerness=eager) for m in range(N + 1)]
            out[f"{key}_{tag}_wrong"] = np.array([r["wrong"] for r in rows])
            out[f"{key}_{tag}_votes"] = np.array([r["votes"] for r in rows])
    return out


def fixed_quorum(quorum_votes: int = 50) -> dict[str, np.ndarray]:
    """A fixed quorum deciding by the majority of its first ``quorum_votes`` random votes."""
    members = np.arange(N + 1)
    truth_pass = members > N / 2
    # the quorum accepts when yes votes exceed half of the votes cast
    need = quorum_votes // 2 + 1
    p_accept = np.array([hypergeom.sf(need - 1, N, m, quorum_votes) for m in members])
    wrong = np.where(truth_pass, 1 - p_accept, p_accept)
    return {"members": members, "wrong": wrong, "votes": np.full(N + 1, float(quorum_votes))}


def wikipedia() -> dict[str, np.ndarray]:
    """Arrival of support and oppose votes, and early calls at a 70% threshold."""
    with open(TABLES / "rfa_side_curves.csv") as fh:
        side = [r for r in csv.DictReader(fh) if r["period"] == "train"]
    with open(TABLES / "rfa_early_calls.csv") as fh:
        calls = [r for r in csv.DictReader(fh) if float(r["tau"]) == 0.7]
    out = {"day": np.array([0.0] + [float(r["day"]) for r in side] + [7.0]),
           "support": np.array([0.0] + [float(r["g_support"]) for r in side] + [1.0]),
           "oppose": np.array([0.0] + [float(r["g_oppose"]) for r in side] + [1.0]),
           "call_day": np.arange(1, 7)}
    for rule in ("one", "two", "any"):
        rows = sorted((r for r in calls if r["rule"] == rule), key=lambda r: float(r["day"]))
        out[f"{rule}_calls"] = np.array([int(r["calls"]) for r in rows])
        out[f"{rule}_wrong"] = np.array([int(r["wrong"]) for r in rows])
        out["candidacies"] = int(rows[0]["n"])
    # Wrong calls that each rule's own stated credibilities imply: the sum of
    # (1 - credibility) over the calls it makes at the level, by day.
    expected = {rule: np.zeros(6) for rule in ("one", "two", "any")}
    with open(TABLES / "rfa_call_credibilities.csv") as fh:
        for r in csv.DictReader(fh):
            if float(r["tau"]) != 0.7:
                continue
            for rule in expected:
                credibility = float(r[rule])
                if credibility >= LEVEL:
                    expected[rule][int(float(r["day"])) - 1] += 1 - credibility
    for rule in expected:
        out[f"{rule}_expected_wrong"] = expected[rule]
    return out


def frontier() -> dict[str, dict[str, np.ndarray]]:
    """Votes before the call against wrong calls, in a community of 100 at simple majority.

    Two worlds: votes in random order, and one side up to twice as eager to vote.  Each
    series is returned as arrays ``votes``, ``wrong`` and ``parameter`` (the level, or the
    quorum in votes), sorted by votes for the frontiers and by parameter otherwise.
    """
    short = {"random order": "random", "one side up to twice as eager": "eager"}
    rows: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    with open(FRONTIER_TABLE, newline="") as f:
        for r in csv.DictReader(f):
            par = float(r["parameter"]) if r["parameter"] else math.nan
            rows.setdefault((short[r["world"]], r["series"]), []).append((par, float(r["votes"]), float(r["wrong"])))
    out: dict[str, dict[str, np.ndarray]] = {}
    for (world, series), values in rows.items():
        a = np.array(values)
        a = a[np.argsort(a[:, 1] if series.startswith("frontier") else a[:, 0], kind="stable")]
        out[f"{world}: {series}"] = {"parameter": a[:, 0], "votes": a[:, 1], "wrong": a[:, 2]}
    return out


def frontier_wrong(curve: dict[str, np.ndarray], votes: float) -> float:
    """Wrong calls on a frontier at a given mean number of votes (straight lines between points)."""
    v, i = np.unique(curve["votes"], return_index=True)
    return float(np.interp(votes, v, curve["wrong"][i]))


def idea() -> dict[str, dict]:
    """The two tallies of Figure 1 and what would overturn each."""
    out = {}
    for name, yes, no in (("lopsided", 35, 0), ("close", 18, 17)):
        silent = N - yes - no
        need = N // 2 + 1 - yes                 # yes votes needed from the silent to pass
        out[name] = {"yes": yes, "no": no, "silent": silent, "need": need,
                     "tipping_share": (need - 1) / silent,
                     "probability": sq.rule_credibility(yes, no, N, c=C)}
    return out


def compute() -> dict[str, dict]:
    return {"idea": idea(), "map": map_curves(), "live": live(),
            "fixed": fixed_quorum(), "wikipedia": wikipedia(), "frontier": frontier()}


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _clean(ax, left=True, bottom=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    ax.tick_params(length=2.5, color=SOFT)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SOFT)
        ax.spines[side].set_linewidth(0.6)


def _letter(ax, letter, dx=-0.16, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=plt.rcParams["font.size"] + 1, va="bottom", ha="left", color=INK)


def draw_idea(data: dict, path: str | Path):
    """Figure 1: two tallies with the same turnout, and what would overturn each."""
    fig = plt.figure(figsize=(WIDTH, 2.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[2.6, 0.8], hspace=0.62, wspace=0.14,
                            left=0.035, right=0.965, top=0.92, bottom=0.175)
    titles = {"lopsided": "35 in favour, none against", "close": "18 in favour, 17 against"}
    small, tick = plt.rcParams["legend.fontsize"], plt.rcParams["xtick.labelsize"]
    for col, key in enumerate(("lopsided", "close")):
        d = data[key]
        ax = fig.add_subplot(grid[0, col])
        kinds = ["yes"] * d["yes"] + ["no"] * d["no"] + ["silent"] * d["silent"]
        xs = np.array([i % 20 for i in range(N)]); ys = np.array([-(i // 20) for i in range(N)])
        pick = lambda kind: np.array([k == kind for k in kinds])
        ax.scatter(xs[pick("silent")], ys[pick("silent")], s=40, color=SILENT, linewidths=0)
        ax.scatter(xs[pick("yes")], ys[pick("yes")], s=40, color=NOTHING, linewidths=0)
        ax.scatter(xs[pick("no")], ys[pick("no")], s=31, facecolors="white", edgecolors=NOTHING,
                   linewidths=1.2)
        ax.set_xlim(-0.8, 19.8); ax.set_ylim(-4.8, 0.8); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(titles[key], loc="left", color=INK, pad=6)
        ax.text(19.5, -5.2, f"{d['silent']} of 100 members have not voted", ha="right", va="top",
                fontsize=tick, color=SOFT)

        bar = fig.add_subplot(grid[1, col])
        tip = 100 * d["tipping_share"]
        bar.barh(0, tip, color=ALARM, alpha=0.85, height=0.56, linewidth=0)
        bar.barh(0, 100 - tip, left=tip, color=OURS, alpha=0.9, height=0.56, linewidth=0)
        bar.text(tip / 2, 0, "flips", ha="center", va="center", color="white", fontsize=small)
        bar.text(tip + (100 - tip) / 2, 0, "result stands", ha="center", va="center",
                 color="white", fontsize=small)
        bar.set_xlim(0, 100); bar.set_ylim(-0.4, 0.4)
        bar.set_yticks([]); bar.set_xticks([0, 25, 50, 75, 100])
        bar.set_xticklabels(["0", "25", "50", "75", "100%"])
        bar.set_xlabel("share of the silent members in favour")
        _clean(bar, left=False)
        chance = 100 * d["probability"]
        bar.set_title(f"{chance:.1f}% chance the result holds" if chance > 99.5
                      else f"{chance:.0f}% chance the result holds",
                      loc="left", color=OURS, pad=4, fontsize=plt.rcParams["font.size"],
                      fontweight="bold")
    fig.savefig(path)
    return fig


def draw_map(data: dict, path: str | Path):
    """Figure 2: the yes share a proposal needs at each turnout under each assumption."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.7))
    fig.subplots_adjust(left=0.105, right=0.965, top=0.965, bottom=0.125)
    turnout = 100 * data["cast"] / N
    typical, ours, nothing = 100 * data["typical"], 100 * data["ours"], 100 * data["nothing"]
    have = ~np.isnan(ours)

    ax.fill_between(turnout[have], ours[have], 100, color=OURS, alpha=0.11, lw=0)
    ax.plot([30, 30], [50, 100], color=FIXED, lw=1.4, ls=(0, (4, 2)))
    ax.plot(turnout, nothing, color=NOTHING, lw=1.4)
    ax.plot(turnout, typical, color=TYPICAL, lw=1.4)
    ax.plot(turnout, ours, color=OURS, lw=2.6, solid_capstyle="round")

    ax.set_xlim(0, 100); ax.set_ylim(50, 100.8)
    ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_xticklabels(["0", "20", "40", "60", "80", "100%"])
    ax.set_yticks([50, 60, 70, 80, 90, 100]); ax.set_yticklabels(["50", "60", "70", "80", "90", "100%"])
    ax.set_xlabel("turnout: share of members who have voted")
    ax.set_ylabel("share of the votes cast that are in favour")
    _clean(ax)

    small, tick = plt.rcParams["legend.fontsize"], plt.rcParams["xtick.labelsize"]
    ax.text(77, 84, "assume nothing:\nthe silent may\nall be against", color=NOTHING, fontsize=small,
            ha="left", va="center", linespacing=1.2)
    ax.text(35.5, 85.5, "our rule", color=OURS, fontsize=plt.rcParams["font.size"], ha="left",
            va="bottom", fontweight="bold")
    ax.text(35.5, 85, "the silent may differ\nfrom the voters,\nwithin limits", color=OURS,
            fontsize=small, ha="left", va="top", linespacing=1.2)
    ax.text(45, 55.3, "random-sample rule:\nvoters are typical", color=_darker(TYPICAL), fontsize=small,
            ha="left", va="top", linespacing=1.2)
    ax.text(32, 97.5, "fixed 30% quorum:\nignores the tally", color=SOFT, fontsize=small,
            ha="left", va="top", linespacing=1.2)

    # the two tallies of Figure 1 and one national vote
    points = [("35–0", 35, 100.0, (7, -1), "left"), ("18–17", 35, 100 * 18 / 35, (6, 0), "left"),
              ("UK 2016", 100 * (17410742 + 16141241) / 46500001,
               100 * 17410742 / (17410742 + 16141241), (6, 0), "left")]
    for label, x, y, (dx, dy), ha in points:
        real = label == "UK 2016"
        ax.scatter(x, y, s=24, marker="D" if real else "o", zorder=6, color=INK, clip_on=False,
                   linewidths=0)
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=tick,
                    color=INK, ha=ha, va="center")

    # a vote against carries a tally across a fixed quorum
    start, end = (24, 100 * 19 / 24), (30, 100 * 19 / 30)
    ax.scatter(*start, s=22, zorder=6, facecolors="white", edgecolors=ALARM, linewidths=1.1)
    ax.scatter(*end, s=24, zorder=6, color=ALARM, linewidths=0)
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, lw=1.0, color=ALARM,
                                 shrinkA=3, shrinkB=3, zorder=5))
    ax.text(2, 59.5, "19–5 becomes 19–11:\nsix votes against meet\nthe fixed quorum", color=ALARM,
            fontsize=tick, ha="left", va="top", linespacing=1.2)
    fig.savefig(path)
    return fig


def _darker(colour: str, factor: float = 0.72) -> str:
    rgb = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{int(v * factor):02x}" for v in rgb)


def draw_live(data: dict, path: str | Path):
    """Figure 3: wrong calls and votes needed, with typical and with early supporters."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.9), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.105, right=0.975, top=0.925, bottom=0.115, hspace=0.16, wspace=0.07)
    m = data["members"]
    keep = (m >= 25) & (m <= 75)
    rules = (("typical", "random-sample rule", TYPICAL, 1.4, "-"),
             ("audit", "audit rule", AUDIT, 1.4, (0, (4, 1.5))),
             ("ours", "our rule", OURS, 2.4, "-"))
    for col, tag in enumerate(("random", "early")):
        top, bottom = axes[0, col], axes[1, col]
        top.axhline(10, color=SOFT, lw=0.6, ls=(0, (1, 2)))
        for key, name, colour, lw, ls in rules:
            top.plot(m[keep], 100 * data[f"{key}_{tag}_wrong"][keep], color=colour, lw=lw, ls=ls,
                     solid_capstyle="round", label=name)
            bottom.plot(m[keep], data[f"{key}_{tag}_votes"][keep], color=colour, lw=lw, ls=ls,
                        solid_capstyle="round")
        for ax in (top, bottom):
            ax.axvline(50, color=SOFT, lw=0.5, alpha=0.45, zorder=0)
            _clean(ax)
        top.set_ylim(0, 100); top.set_yticks([0, 25, 50, 75, 100])
        bottom.set_ylim(0, 100); bottom.set_yticks([0, 25, 50, 75, 100])
        bottom.set_xlim(25, 75); bottom.set_xticks([30, 40, 50, 60, 70])
        bottom.set_xlabel("members in favour, of 100")
    axes[0, 0].set_ylabel("wrong calls (%)")
    axes[1, 0].set_ylabel("votes before the call")
    axes[0, 0].set_title("Votes arrive in random order", loc="left", color=INK)
    axes[0, 1].set_title("Supporters vote twice as early", loc="left", color=INK)
    tick = plt.rcParams["xtick.labelsize"]
    axes[0, 0].text(74.5, 12, "10% allowed", color=SOFT, fontsize=tick, va="bottom", ha="right")
    legend = axes[0, 0].legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=2.0,
                               borderaxespad=0.2, labelspacing=0.35)
    for text, (_, _, colour, _, _) in zip(legend.get_texts(), rules):
        text.set_color(_darker(colour, 0.8) if colour != OURS else OURS)
    legend.get_texts()[2].set_fontweight("bold")
    axes[0, 1].text(74.5, 60, "close votes defeat\nevery rule that sees\nonly the tally",
                    color=SOFT, fontsize=tick, ha="right", va="center", linespacing=1.2)
    _letter(axes[0, 0], "a", dx=-0.17, dy=1.03); _letter(axes[0, 1], "b", dx=-0.07, dy=1.03)
    fig.savefig(path)
    return fig


def draw_time(data: dict, path: str | Path, stated: bool = True):
    """Figure 4: late opposition on Wikipedia and what it does to early calls.

    With ``stated`` the third panel sets the wrong calls each rule's credibilities stated beside those it made.
    """
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.4))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.2, wspace=0.5)
    tick = plt.rcParams["xtick.labelsize"]

    ax = axes[0]
    ax.fill_between(data["day"], 100 * data["oppose"], 100 * data["support"], color=ALARM, alpha=0.12, lw=0)
    ax.plot(data["day"], 100 * data["support"], color=INK, lw=1.8)
    ax.plot(data["day"], 100 * data["oppose"], color=INK, lw=1.8, ls=(0, (3, 1.5)))
    ax.set_xlim(0, 7); ax.set_ylim(0, 100); ax.set_xticks(range(0, 8)); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("day of the vote"); ax.set_ylabel("votes already cast (%)")
    ax.text(0.35, 80, "support", color=INK, fontsize=tick, ha="left", va="center")
    ax.text(3.1, 44, "opposition", color=INK, fontsize=tick, ha="left", va="center")
    ax.set_title("Late opposition", loc="left", color=INK)

    styles = {"one": ("one clock", TYPICAL, "-", 1.4), "two": ("two clocks", OURS, "-", 2.2),
              "any": ("no assumption", NOTHING, (0, (4, 1.5)), 1.4)}
    n = data["candidacies"]
    ax = axes[1]
    for rule, (label, colour, ls, lw) in styles.items():
        ax.plot(data["call_day"], 100 * data[f"{rule}_calls"] / n, color=colour, lw=lw, ls=ls,
                marker="o", ms=2.6, solid_capstyle="round", clip_on=False)
    ax.set_xlim(0.7, 6.3); ax.set_ylim(0, 100); ax.set_xticks(range(1, 7)); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("day of the call"); ax.set_ylabel("results called (%)")
    ax.set_title("Results called", loc="left", color=INK)
    ax.text(0.85, 82.5, "one clock", color=_darker(TYPICAL), fontsize=tick, ha="left", va="center")
    ax.text(2.2, 53, "two clocks", color=OURS, fontsize=tick, ha="left", va="center", fontweight="bold")
    ax.text(3.95, 19, "no assumption", color=NOTHING, fontsize=tick, ha="right", va="center")

    if stated:
        # Panel c: wrong calls that each rule's own credibilities stated (open) and made (filled).
        ax = axes[2]
        for rule, shift in (("one", -0.13), ("two", 0.13)):
            label, colour, ls, lw = styles[rule]
            x = data["call_day"] + shift
            made = 100 * data[f"{rule}_wrong"] / data[f"{rule}_calls"]
            said = 100 * data[f"{rule}_expected_wrong"] / data[f"{rule}_calls"]
            ax.vlines(x, said, made, color=colour, lw=1.0, zorder=2)
            ax.plot(x, said, ls="none", marker="o", ms=3.4, mfc="white", mec=colour, mew=0.9, zorder=3)
            ax.plot(x, made, ls="none", marker="o", ms=3.4, mfc=colour, mec=colour, mew=0.9, zorder=3,
                    clip_on=False)
        ax.set_xlim(0.5, 6.5); ax.set_ylim(0, 5); ax.set_xticks(range(1, 7)); ax.set_yticks([0, 1, 2, 3, 4, 5])
        ax.set_xlabel("day of the call"); ax.set_ylabel("wrong calls (% of calls)")
        ax.set_title("Stated and made", loc="left", color=INK)
        ax.text(1.12, 4.62, "one clock", color=_darker(TYPICAL), fontsize=tick, ha="left", va="center")
        ax.text(3.95, 3.5, "two clocks", color=OURS, fontsize=tick, ha="right", va="center", fontweight="bold")
        ax.plot([4.75], [4.62], ls="none", marker="o", ms=3.4, mfc="white", mec=SOFT, mew=0.9)
        ax.text(5.0, 4.62, "stated", color=SOFT, fontsize=tick, ha="left", va="center")
        ax.plot([4.75], [4.1], ls="none", marker="o", ms=3.4, mfc=SOFT, mec=SOFT, mew=0.9)
        ax.text(5.0, 4.1, "made", color=SOFT, fontsize=tick, ha="left", va="center")
    else:  # the earlier panel: wrong calls made, as lines
        ax = axes[2]
        for rule in ("one", "two"):
            label, colour, ls, lw = styles[rule]
            ax.plot(data["call_day"], 100 * data[f"{rule}_wrong"] / data[f"{rule}_calls"], color=colour,
                    lw=lw, ls=ls, marker="o", ms=2.6, solid_capstyle="round")
        ax.set_xlim(0.7, 6.3); ax.set_ylim(0, 5); ax.set_xticks(range(1, 7)); ax.set_yticks([0, 1, 2, 3, 4, 5])
        ax.set_xlabel("day of the call"); ax.set_ylabel("calls that were wrong (%)")
        ax.set_title("Wrong calls", loc="left", color=INK)
        ax.text(2.35, 3.45, "one clock", color=_darker(TYPICAL), fontsize=tick, ha="left", va="center")
        ax.text(1.0, 1.3, "two clocks", color=OURS, fontsize=tick, ha="left", va="center", fontweight="bold")
    for a, letter in zip(axes, "abc"):
        _clean(a); _letter(a, letter, dx=-0.36, dy=1.05)
    fig.savefig(path)
    return fig


def draw_attention(live_data: dict, fixed: dict, path: str | Path):
    """Figure 5: votes spent on a proposal, fixed quorum against early closing."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.86, bottom=0.18, wspace=0.3)
    m = live_data["members"]
    votes, wrong = live_data["ours_random_votes"], live_data["ours_random_wrong"]
    small = plt.rcParams["legend.fontsize"]

    ax = axes[0]
    ax.fill_between(m, votes, fixed["votes"], where=votes <= fixed["votes"], color=OURS, alpha=0.16, lw=0,
                    interpolate=True)
    ax.fill_between(m, votes, fixed["votes"], where=votes >= fixed["votes"], color=OURS, alpha=0.55, lw=0,
                    interpolate=True)
    ax.plot(m, fixed["votes"], color=FIXED, lw=1.4, ls=(0, (4, 2)))
    ax.plot(m, votes, color=OURS, lw=2.2, solid_capstyle="round")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("members in favour, of 100"); ax.set_ylabel("votes spent on the proposal")
    ax.set_title("Where the votes go", loc="left", color=INK)
    ax.text(2, 55, "fixed 50% quorum", color=SOFT, fontsize=small, va="bottom")
    ax.text(11, 36, "saved", color=OURS, fontsize=small, ha="center", va="center")
    ax.text(89, 36, "saved", color=OURS, fontsize=small, ha="center", va="center")
    ax.annotate("spent on\nclose votes", (50, 78), xytext=(77, 88), fontsize=small, color=OURS,
                ha="center", va="center", linespacing=1.1,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=OURS, shrinkA=1, shrinkB=1))

    ax = axes[1]
    ax.plot(m, 100 * fixed["wrong"], color=FIXED, lw=1.4, ls=(0, (4, 2)))
    ax.plot(m, 100 * wrong, color=OURS, lw=2.2, solid_capstyle="round")
    ax.set_xlim(25, 75); ax.set_ylim(0, 60); ax.set_xticks([30, 40, 50, 60, 70]); ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("members in favour, of 100"); ax.set_ylabel("wrong decisions (%)")
    ax.set_title("How often the decision is wrong", loc="left", color=INK)
    ax.text(57.5, 34, "fixed 50%\nquorum", color=SOFT, fontsize=small, va="center", linespacing=1.15)
    ax.text(53.2, 9, "our rule", color=OURS, fontsize=small, fontweight="bold", va="center")
    for a, letter in zip(axes, "ab"):
        _clean(a); _letter(a, letter, dx=-0.2, dy=1.06)
    fig.savefig(path)
    return fig


def draw_frontier(data: dict, path: str | Path):
    """Figure 6: the frontier of votes against wrong calls, and the three ways to do better."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.86, bottom=0.17, wspace=0.12)
    small = plt.rcParams["legend.fontsize"]
    arrow = dict(arrowstyle="-|>", mutation_scale=7, lw=0.9, shrinkA=0, shrinkB=0)

    def region(ax, curve):
        v, i = np.unique(curve["votes"], return_index=True)
        ax.fill_between(np.append(v, 72.0), np.append(100 * curve["wrong"][i], 0.0), 12, color=SILENT,
                        alpha=0.35, lw=0, zorder=0)
        ax.plot(v, 100 * curve["wrong"][i], color=INK, lw=2.2, solid_capstyle="round", zorder=4)

    # Panel a: random order.  Fixed quorums, the same without their waste, the frontier, our rule.
    ax = axes[0]
    region(ax, data["random: frontier"])
    quorum, lean = data["random: fixed quorum"], data["random: fixed quorum without waste"]
    even = quorum["parameter"] % 2 == 0
    ax.plot(quorum["votes"][even], 100 * quorum["wrong"][even], color=FIXED, lw=1.4, ls=(0, (4, 2)), zorder=2)
    for q in (30, 50):
        k = int(np.flatnonzero(quorum["parameter"] == q)[0])
        x0, x1, y = quorum["votes"][k], lean["votes"][k], 100 * quorum["wrong"][k]
        ax.plot([x0], [y], marker="D", ms=4, color=FIXED, mec="white", mew=0.5, zorder=5)
        ax.plot([x1], [y], marker="D", ms=4, mfc="white", mec=_darker(FIXED), mew=0.9, zorder=5)
        ax.add_patch(FancyArrowPatch((x0 - 1.4, y), (x1 + 1.6, y), color=_darker(FIXED), zorder=3, **arrow))
        ax.text(x0 - 0.5, y - 0.4, f"{q}%", color=SOFT, fontsize=small, ha="right", va="top")
    ours = data["random: current rule"]
    ax.plot(ours["votes"], 100 * ours["wrong"], color=OURS, lw=1.4, zorder=3)
    k = int(np.flatnonzero(np.isclose(ours["parameter"], LEVEL))[0])
    ax.plot([ours["votes"][k]], [100 * ours["wrong"][k]], marker="o", ms=4, color=OURS, zorder=5)
    ax.text(41.5, 1.0, "our rule", color=OURS, fontsize=small, ha="left", va="bottom", fontweight="bold")
    majority = data["random: absolute majority"]
    ax.plot(majority["votes"], 100 * majority["wrong"], marker="s", ms=4, color=NOTHING, zorder=5, clip_on=False)
    ax.text(69.5, 0.55, "absolute\nmajority", color=SOFT, fontsize=small, ha="center", va="bottom", linespacing=1.0)
    ax.text(32.5, 6.15, "1  drop wasted votes", color=INK, fontsize=small, ha="left", va="bottom")
    ax.text(71, 4.25, "fixed quorums", color=SOFT, fontsize=small, ha="right", va="bottom")
    ax.add_patch(FancyArrowPatch((4.6, 7.6), (14.6, 2.3), connectionstyle="arc3,rad=0.2", color=INK, zorder=6,
                                 arrowstyle="<|-|>", mutation_scale=7, lw=0.9, shrinkA=0, shrinkB=0))
    ax.text(1.2, 0.3, "2  price\nof a vote", color=INK, fontsize=small, ha="left", va="bottom",
            linespacing=1.05)
    ax.text(71, 9.6, "achievable", color=SOFT, fontsize=small, ha="right", va="top", style="italic")
    ax.set_title("Onto the frontier, and along it", loc="left", color=INK)
    ax.set_ylabel("wrong calls (%)")

    # Panel b: one side up to twice as eager.  The frontier from the tally alone, and with better information.
    ax = axes[1]
    region(ax, data["eager: frontier, best rules found"])
    known = data["eager: frontier with better information"]
    v, i = np.unique(known["votes"], return_index=True)
    ax.plot(v, 100 * known["wrong"][i], color=INK, lw=1.6, ls=(0, (1, 1.6)), dash_capstyle="round", zorder=4)
    for x in (16.0, 22.0, 28.0):
        y0 = 100 * frontier_wrong(data["eager: frontier, best rules found"], x)
        y1 = 100 * frontier_wrong(known, x)
        ax.add_patch(FancyArrowPatch((x, y0 - 0.25), (x, y1 + 0.3), color=INK, zorder=6, **arrow))
    ax.text(31.5, 3.0, "3  better information", color=INK, fontsize=small, ha="left", va="bottom")
    ax.text(25, 6.9, "frontier from\nthe tally alone", color=SOFT, fontsize=small, ha="left", va="bottom",
            linespacing=1.05)
    ax.add_patch(FancyArrowPatch((24.5, 7.2), (16.6, 6.6), color=SOFT, arrowstyle="-", lw=0.5, shrinkA=0, shrinkB=0))
    ax.text(1.2, 0.3, "told which\nside is\neager", color=SOFT, fontsize=small, ha="left", va="bottom",
            linespacing=1.05)
    ax.text(71, 9.6, "achievable", color=SOFT, fontsize=small, ha="right", va="top", style="italic")
    ax.set_title("Outward", loc="left", color=INK)
    for a, letter in zip(axes, "ab"):
        a.set_xlim(0, 72); a.set_ylim(0, 10); a.set_xticks([0, 20, 40, 60]); a.set_yticks([0, 2, 4, 6, 8, 10])
        a.set_xlabel("votes before the call, of 100")
        _clean(a)
    _letter(axes[0], "a", dx=-0.2, dy=1.05); _letter(axes[1], "b", dx=-0.06, dy=1.05)
    fig.savefig(path)
    return fig


def draw_all(folder: str | Path = ".") -> list[Path]:
    folder = Path(folder)
    data = compute()
    jobs = [("story_1_idea.png", lambda p: draw_idea(data["idea"], p)),
            ("story_2_map.png", lambda p: draw_map(data["map"], p)),
            ("story_3_live.png", lambda p: draw_live(data["live"], p)),
            ("story_4_time.png", lambda p: draw_time(data["wikipedia"], p, stated=False)),
            ("story_4_time_stated.png", lambda p: draw_time(data["wikipedia"], p)),
            ("story_5_attention.png", lambda p: draw_attention(data["live"], data["fixed"], p)),
            ("story_6_frontier.png", lambda p: draw_frontier(data["frontier"], p))]
    paths = []
    for name, job in jobs:
        plt.close(job(folder / name))
        paths.append(folder / name)
    return paths


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 400})
    for written in draw_all(sys.argv[1] if len(sys.argv) > 1 else "."):
        print(written)
