"""The storyboard figures of the paper for its main rule: every vote counts in full.

The same six sentences as ``fig_story`` (which draws them for the rule that discounts
votes, now in the appendix), with the whole-vote rule of ``whole_rule``:

1. the idea        a partial vote is a statement about the people who have not voted
2. the framework   every quorum rule is a curve, and every curve is an assumption
3. live watching   calling early is cheap when voters are typical and wrong when not
4. the evidence    early voters are not typical, and a rule that ignores it is overconfident
5. attention       the same votes, spent where the evidence is thin
6. the frontier    three ways to do better: stop wasting votes, choose a price, learn more

``compute()`` returns every number the figures draw.  The rule at 100 members is exact
(dynamic programming); the real-vote numbers are read from ``paper/tables/whole``, which
``whole_rule.py`` writes, and the frontier from ``paper/tables/frontier``.
``draw_all(folder)`` writes the PNG files.  Run ``python fig_whole.py [folder]``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

import fig_story as fs
import frontier as fr
import frontier_calibrated as fc
import paper_tables as pt
import whole_rule as wv
from fig_story import (ALARM, AUDIT, FIXED, INK, LEVEL, N, NOTHING, OURS, SILENT, SOFT, TYPICAL, WIDTH,
                       _clean, _darker, _letter)

K = wv.EXAMPLE             # the allowance of the worked examples
MID = "#5D9AA8"            # a smaller allowance: the same hue as OURS, lighter
WHOLE = fs.HERE.parent / "paper" / "tables" / "whole"


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

def idea() -> dict[str, dict]:
    """The two tallies of Figure 1, what would overturn each, and their credibility."""
    out = {}
    for name, yes, no in (("lopsided", 35, 0), ("close", 18, 17)):
        silent = N - yes - no
        need = N // 2 + 1 - yes
        out[name] = {"yes": yes, "no": no, "silent": silent, "need": need,
                     "tipping_share": (need - 1) / silent,
                     "probability": wv.clean_credibility(yes, no, N),
                     "probability_with_allowance": float(wv.credibility(K)[yes, no])}
    return out


def map_curves() -> dict[str, np.ndarray]:
    """Share of the votes cast that must be in favour at each number of votes cast."""
    cast = np.arange(1, N)

    def curve(k):
        C = wv.credibility(k)
        return np.array([fs._share_needed(lambda y, z: C[y, z], n) for n in cast])

    exact = {k: curve(k) for k in (1, 2, K)}
    nothing = (N / 2 + 0.5) / cast
    nothing = np.where(nothing <= 1.0, nothing, np.nan)
    smooth = {k: fs._smooth(v) for k, v in exact.items()}
    with np.errstate(invalid="ignore"):          # an absolute majority always suffices
        for k in smooth:
            smooth[k] = np.where(nothing < smooth[k], nothing, smooth[k])
    return {"cast": cast, "nothing": nothing, "clean": smooth[1], "mid": smooth[2], "ours": smooth[K],
            "clean_exact": exact[1], "mid_exact": exact[2], "ours_exact": exact[K]}


def live() -> dict[str, np.ndarray]:
    """Wrong calls and mean votes at the call for every split of 100, under random order
    and when each supporter is twice as likely as each opponent to cast the next vote."""
    tables = {"clean": wv.table(1, 1 - LEVEL), "mid": wv.table(2, 1 - LEVEL), "ours": wv.table(K, 1 - LEVEL),
              "audit": pt.decision_tables(N, 1 - LEVEL)["every population"]}
    out: dict[str, np.ndarray] = {"members": np.arange(N + 1)}
    for key, table in tables.items():
        wrong, votes = fr.evaluate(table, (1.0, 2.0))
        for i, tag in enumerate(("random", "early")):
            out[f"{key}_{tag}_wrong"] = wrong[i]
            out[f"{key}_{tag}_votes"] = votes[i]
    return out


def _read(name: str) -> list[dict]:
    with open(WHOLE / name, newline="") as f:
        return list(csv.DictReader(f))


def allowances() -> dict[tuple[int, float], dict[str, float]]:
    """The rule at each allowance and level (``whole_rule.summary``), keyed (k, level)."""
    return {(int(r["allowance"]), round(float(r["level"]), 2)):
            {k: (v == "True" if v in ("True", "False") else float(v)) for k, v in r.items()}
            for r in _read("allowances.csv")}


def evidence() -> dict:
    """Real votes: how eager supporters are by position, and wrong calls stated and made."""
    real: dict[str, dict] = {}
    for r in _read("real_votes.csv"):
        entry = real.setdefault(r["community"], {"votes": int(r["votes"]), "threshold": float(r["threshold"])})
        entry[(r["rule"], round(float(r["level"]), 2))] = {
            "calls": float(r["calls"]), "used": float(r["share_of_votes_used"]),
            "stated": float(r["stated_wrong"]), "made": float(r["made_wrong"]), "sd": float(r["sd_of_stated"]),
            "least": int(r["made_least"]), "most": int(r["made_most"]),
            "over": int(r["thinnings_over_two_sd"]), "thinnings": int(r["thinnings"])}
    eager: dict[str, list] = {}
    for r in _read("eagerness_by_position.csv"):
        eager.setdefault(r["community"], []).append(
            (int(r["first_position"]), r["last_position"], float(r["eagerness_of_supporters"]),
             float(r["low"]), float(r["high"])))
    return {"real": real, "eagerness": eager}


def rule_curves(levels=fc.LEVELS) -> dict[str, dict[str, np.ndarray]]:
    """Votes, wrong calls stated and wrong calls made as the level moves, for the clean
    rule and two allowances, under random order and with one side up to twice as eager."""
    out = {}
    for k in (1, 2, K):
        C = wv.credibility(k)
        for world, eager in (("random", (1.0,)), ("eager", fr.SELECTION)):
            rows = np.array([(1 - a,) + fc.stated_and_made(fc.calibrated_table(C, a), C, eager) for a in levels])
            out[f"{world}: whole votes, allowance {k}"] = {
                "parameter": rows[:, 0], "votes": rows[:, 1], "stated": rows[:, 2], "wrong": rows[:, 3]}
    return out


def at_level(curve: dict[str, np.ndarray], level: float = LEVEL) -> tuple[float, float]:
    """(votes, wrong calls) of a rule's curve at a level."""
    i = int(np.flatnonzero(np.isclose(curve["parameter"], level))[0])
    return float(curve["votes"][i]), float(curve["wrong"][i])


def frontier_votes(curve: dict[str, np.ndarray], wrong: float) -> float:
    """Mean votes on a frontier at a given probability of a wrong call."""
    w, i = np.unique(curve["wrong"], return_index=True)
    return float(np.interp(np.log(wrong), np.log(w[w > 0]), curve["votes"][i][w > 0]))


def compute() -> dict[str, dict]:
    front = fs.frontier()
    front.update(rule_curves())
    return {"idea": idea(), "map": map_curves(), "live": live(), "fixed": fs.fixed_quorum(),
            "allowances": allowances(), "evidence": evidence(), "wikipedia": fs.wikipedia(), "frontier": front}


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _percent(p: float) -> str:
    return "over 99.9%" if p > 0.999 else f"{100 * p:.0f}%"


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
        ax.scatter(xs[pick("no")], ys[pick("no")], s=31, facecolors="white", edgecolors=NOTHING, linewidths=1.2)
        ax.set_xlim(-0.8, 19.8); ax.set_ylim(-4.8, 0.8); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(titles[key], loc="left", color=INK, pad=6)
        ax.text(19.5, -5.2, f"{d['silent']} of 100 members have not voted", ha="right", va="top",
                fontsize=tick, color=SOFT)

        bar = fig.add_subplot(grid[1, col])
        tip = 100 * d["tipping_share"]
        bar.barh(0, tip, color=ALARM, alpha=0.85, height=0.56, linewidth=0)
        bar.barh(0, 100 - tip, left=tip, color=OURS, alpha=0.9, height=0.56, linewidth=0)
        bar.text(tip / 2, 0, "flips", ha="center", va="center", color="white", fontsize=small)
        bar.text(tip + (100 - tip) / 2, 0, "result stands", ha="center", va="center", color="white", fontsize=small)
        bar.set_xlim(0, 100); bar.set_ylim(-0.4, 0.4)
        bar.set_yticks([]); bar.set_xticks([0, 25, 50, 75, 100])
        bar.set_xticklabels(["0", "25", "50", "75", "100%"])
        bar.set_xlabel("share of the silent members in favour")
        _clean(bar, left=False)
        bar.set_title(f"{_percent(d['probability'])} chance the result holds", loc="left", color=OURS, pad=4,
                      fontsize=plt.rcParams["font.size"], fontweight="bold")
    fig.savefig(path)
    return fig


def draw_map(data: dict, path: str | Path):
    """Figure 2: the share in favour a proposal needs at each turnout under each assumption."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.7))
    fig.subplots_adjust(left=0.105, right=0.965, top=0.965, bottom=0.125)
    turnout = 100 * data["cast"] / N
    clean, mid, ours, nothing = (100 * data[k] for k in ("clean", "mid", "ours", "nothing"))
    have = ~np.isnan(ours)

    ax.fill_between(turnout[have], ours[have], 100, color=OURS, alpha=0.11, lw=0)
    ax.plot([30, 30], [50, 100], color=FIXED, lw=1.4, ls=(0, (4, 2)))
    ax.plot(turnout, nothing, color=NOTHING, lw=1.4)
    ax.plot(turnout, clean, color=TYPICAL, lw=1.4)
    ax.plot(turnout, mid, color=MID, lw=1.4)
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
    ax.text(16, 96.3, f"allowance {K}", color=OURS, fontsize=plt.rcParams["font.size"], ha="left", va="bottom",
            fontweight="bold")
    from matplotlib.colors import to_rgb
    tint = tuple(1 - 0.11 * (1 - c) for c in to_rgb(OURS))   # the shaded region's colour, to break the dashed line
    ax.text(16, 95.8, f"one side may be up to {K} times\nas eager to vote as the other", color=OURS, fontsize=small,
            ha="left", va="top", linespacing=1.2, zorder=4,
            bbox=dict(facecolor=tint, edgecolor="none", pad=1.5))
    ax.text(47, 64.5, "allowance 2", color=_darker(MID, 0.8), fontsize=small, ha="left", va="bottom")
    ax.text(37.5, 55.6, "clean rule", color=_darker(TYPICAL), fontsize=small, ha="left", va="center")
    ax.text(31.5, 76.3, "fixed 30% quorum:\nignores the tally", color=SOFT, fontsize=small, ha="left", va="top",
            linespacing=1.2)

    points = [("35–0", 35, 100.0, (6, 0), "left"), ("18–17", 35, 100 * 18 / 35, (6, 0), "left"),
              ("UK 2016", 100 * (17410742 + 16141241) / 46500001,
               100 * 17410742 / (17410742 + 16141241), (6, 0), "left")]
    for label, x, y, (dx, dy), ha in points:
        real = label == "UK 2016"
        ax.scatter(x, y, s=24, marker="D" if real else "o", zorder=6, color=INK, clip_on=False, linewidths=0)
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=tick, color=INK,
                    ha=ha, va="center")

    start, end = (24, 100 * 19 / 24), (30, 100 * 19 / 30)
    ax.scatter(*start, s=22, zorder=6, facecolors="white", edgecolors=ALARM, linewidths=1.1)
    ax.scatter(*end, s=24, zorder=6, color=ALARM, linewidths=0)
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, lw=1.0, color=ALARM,
                                 shrinkA=3, shrinkB=3, zorder=5))
    ax.text(2, 59.5, "19–5 becomes 19–11:\nsix votes against meet\nthe fixed quorum", color=ALARM,
            fontsize=tick, ha="left", va="top", linespacing=1.2)
    fig.savefig(path)
    return fig


def draw_live(data: dict, path: str | Path):
    """Figure 3: wrong calls and votes needed, with typical and with early supporters."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.6), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.105, right=0.975, top=0.925, bottom=0.115, hspace=0.16, wspace=0.07)
    m = data["members"]
    keep = (m >= 25) & (m <= 75)
    rules = (("clean", "clean rule", TYPICAL, 1.4, "-"),
             ("audit", "audit rule", AUDIT, 1.4, (0, (4, 1.5))),
             ("mid", "allowance 2", MID, 1.4, "-"),
             ("ours", f"allowance {K}", OURS, 2.4, "-"))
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
    axes[0, 1].set_title("Supporters are twice as eager", loc="left", color=INK)
    tick = plt.rcParams["xtick.labelsize"]
    axes[0, 1].text(74.5, 12, "10% allowed", color=SOFT, fontsize=tick, va="bottom", ha="right")
    legend = axes[0, 0].legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=2.0,
                               borderaxespad=0.2, labelspacing=0.35)
    for text, (_, _, colour, _, _) in zip(legend.get_texts(), rules):
        text.set_color(_darker(colour, 0.8) if colour != OURS else OURS)
    legend.get_texts()[3].set_fontweight("bold")
    _letter(axes[0, 0], "a", dx=-0.17, dy=1.03); _letter(axes[0, 1], "b", dx=-0.07, dy=1.03)
    fig.savefig(path)
    return fig


def draw_evidence(data: dict, path: str | Path):
    """Figure 4: early voters are not typical, and what that does to stated confidence."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.4), gridspec_kw={"width_ratios": [1.7, 1, 1]})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.2, wspace=0.5)
    tick = plt.rcParams["xtick.labelsize"]

    ax = axes[0]
    ax.axhline(1, color=SOFT, lw=0.6, ls=(0, (1, 2)))
    for community, ls in (("Wikipedia", "-"), ("Polkadot", (0, (3, 1.5)))):
        rows = data["eagerness"][community]
        x = np.arange(len(rows))
        ax.vlines(x, [r[3] for r in rows], [r[4] for r in rows], color=INK, lw=0.8, zorder=2)
        ax.plot(x, [r[2] for r in rows], color=INK, lw=1.8, ls=ls, marker="o", ms=3.2, clip_on=False)
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels([f"{r[0]}–{r[1]}" if r[1] else f"{r[0]}+" for r in rows])
    ax.set_xlim(-0.4, len(rows) - 0.6); ax.set_ylim(0.4, 2.6)
    ax.set_yticks([0.5, 1, 2]); ax.set_yticklabels(["½", "1", "2"]); ax.minorticks_off()
    ax.set_xlabel("position in the vote"); ax.set_ylabel("eagerness of supporters")
    ax.text(1.2, 1.9, "Wikipedia", color=INK, fontsize=tick, ha="left", va="center")
    ax.text(1.2, 0.62, "Polkadot", color=INK, fontsize=tick, ha="left", va="center")
    ax.set_title("Who votes early", loc="left", color=INK)

    for ax, community in zip(axes[1:], ("Wikipedia", "Polkadot")):
        real = data["real"][community]
        for i, k in enumerate(wv.ALLOWANCES):
            r = real[(f"allowance {k}", LEVEL)]
            said, made = 100 * r["stated"] / r["calls"], 100 * r["made"] / r["calls"]
            colour = ALARM if 2 * r["over"] > r["thinnings"] else OURS    # over two sd in most thinnings
            ax.vlines(i, said, made, color=colour, lw=1.0, zorder=2)
            ax.plot([i], [said], ls="none", marker="o", ms=3.6, mfc="white", mec=colour, mew=0.9, zorder=3)
            ax.plot([i], [made], ls="none", marker="o", ms=3.6, mfc=colour, mec=colour, mew=0.9, zorder=3)
        ax.set_xticks(range(len(wv.ALLOWANCES))); ax.set_xticklabels([str(k) for k in wv.ALLOWANCES])
        ax.set_xlim(-0.5, len(wv.ALLOWANCES) - 0.5); ax.set_ylim(0, 22); ax.set_yticks([0, 5, 10, 15, 20])
        ax.set_xlabel("allowance")
        ax.set_title(community, loc="left", color=INK)
    axes[1].set_ylabel("wrong calls (% of calls)")
    axes[1].plot([1.65], [20.3], ls="none", marker="o", ms=3.6, mfc="white", mec=SOFT, mew=0.9)
    axes[1].text(1.9, 20.3, "stated", color=SOFT, fontsize=tick, ha="left", va="center")
    axes[1].plot([1.65], [17.9], ls="none", marker="o", ms=3.6, mfc=SOFT, mec=SOFT, mew=0.9)
    axes[1].text(1.9, 17.9, "made", color=SOFT, fontsize=tick, ha="left", va="center")
    for a, letter, dx in zip(axes, "abc", (-0.2, -0.4, -0.4)):
        _clean(a); _letter(a, letter, dx=dx, dy=1.05)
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
    ax.plot(m, live_data["clean_random_votes"], color=TYPICAL, lw=1.4)
    ax.plot(m, votes, color=OURS, lw=2.2, solid_capstyle="round")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("members in favour, of 100"); ax.set_ylabel("votes spent on the proposal")
    ax.set_title("Where the votes go", loc="left", color=INK)
    ax.text(0.5, 55, "fixed 50%\nquorum", color=SOFT, fontsize=small, va="bottom", linespacing=1.1)
    ax.text(10, 30, "saved", color=OURS, fontsize=small, ha="center", va="center")
    ax.text(90, 30, "saved", color=OURS, fontsize=small, ha="center", va="center")
    ax.text(50, 70, "spent on\nclose votes", color="white", fontsize=small, ha="center", va="center", linespacing=1.1)
    ax.text(50, 8, "clean rule", color=_darker(TYPICAL), fontsize=small, ha="center", va="center")

    ax = axes[1]
    ax.plot(m, 100 * fixed["wrong"], color=FIXED, lw=1.4, ls=(0, (4, 2)))
    ax.plot(m, 100 * live_data["clean_random_wrong"], color=TYPICAL, lw=1.4)
    ax.plot(m, 100 * wrong, color=OURS, lw=2.2, solid_capstyle="round")
    ax.set_xlim(25, 75); ax.set_ylim(0, 60); ax.set_xticks([30, 40, 50, 60, 70]); ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("members in favour, of 100"); ax.set_ylabel("wrong decisions (%)")
    ax.set_title("How often the decision is wrong", loc="left", color=INK)
    ax.text(58.5, 30, "fixed 50%\nquorum", color=SOFT, fontsize=small, va="center", linespacing=1.15)
    ax.text(26, 30, "clean\nrule", color=_darker(TYPICAL), fontsize=small, va="center", linespacing=1.15)
    ax.annotate(f"allowance {K}", (68, 0.9), xytext=(74.5, 15), color=OURS, fontsize=small, fontweight="bold",
                ha="right", va="bottom", arrowprops=dict(arrowstyle="-", color=OURS, lw=0.7, shrinkA=1, shrinkB=1))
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
        ax.fill_between(np.append(v, 72.0), np.append(100 * curve["wrong"][i], 0.0), 14, color=SILENT,
                        alpha=0.35, lw=0, zorder=0)
        ax.plot(v, 100 * curve["wrong"][i], color=INK, lw=2.2, solid_capstyle="round", zorder=4)

    def dot(ax, curve, colour):
        v, w = at_level(curve)
        ax.plot([v], [100 * w], marker="o", ms=4.4, color=colour, mec="white", mew=0.6, zorder=7)
        return v, 100 * w

    # Panel a: random order.  Fixed quorums, the same without their waste, the frontier, the rule.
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
    ours = data[f"random: whole votes, allowance {K}"]
    x, y = dot(ax, data["random: whole votes, allowance 1"], TYPICAL)
    ax.annotate("clean rule", (x, y), xytext=(25, 10.6), fontsize=small, color=_darker(TYPICAL),
                ha="left", va="center", arrowprops=dict(arrowstyle="-", color=_darker(TYPICAL), lw=0.7,
                                                        shrinkA=1, shrinkB=3))
    x, y = dot(ax, ours, OURS)
    ax.annotate(f"allowance {K}", (x, y), xytext=(x - 1, y + 0.75), fontsize=small, color=OURS, ha="center",
                va="bottom", fontweight="bold")
    majority = data["random: absolute majority"]
    ax.plot(majority["votes"], 100 * majority["wrong"], marker="s", ms=4, color=NOTHING, zorder=5, clip_on=False)
    ax.text(69.5, 0.55, "absolute\nmajority", color=SOFT, fontsize=small, ha="center", va="bottom", linespacing=1.0)
    ax.text(32.5, 6.3, "1  drop wasted votes", color=INK, fontsize=small, ha="left", va="bottom")
    ax.text(71, 4.25, "fixed quorums", color=SOFT, fontsize=small, ha="right", va="bottom")
    ax.add_patch(FancyArrowPatch((4.6, 5.6), (13.6, 1.9), connectionstyle="arc3,rad=0.2", color=INK, zorder=6,
                                 arrowstyle="<|-|>", mutation_scale=7, lw=0.9, shrinkA=0, shrinkB=0))
    ax.text(1.2, 0.3, "2  price\nof a vote", color=INK, fontsize=small, ha="left", va="bottom", linespacing=1.05)
    ax.text(71, 11.5, "achievable", color=SOFT, fontsize=small, ha="right", va="top", style="italic")
    ax.set_title("Toward the frontier, and along it", loc="left", color=INK)
    ax.set_ylabel("wrong calls (%)")

    # Panel b: one side up to twice as eager.  The frontier from the tally alone, and with better information.
    ax = axes[1]
    region(ax, data["eager: frontier, best rules found"])
    known = data["eager: frontier with better information"]
    v, i = np.unique(known["votes"], return_index=True)
    ax.plot(v, 100 * known["wrong"][i], color=INK, lw=1.6, ls=(0, (1, 1.6)), dash_capstyle="round", zorder=4)
    for x in (22.0, 28.0):
        y0 = 100 * fs.frontier_wrong(data["eager: frontier, best rules found"], x)
        y1 = 100 * fs.frontier_wrong(known, x)
        ax.add_patch(FancyArrowPatch((x, y0 - 0.25), (x, y1 + 0.3), color=INK, zorder=6, **arrow))
    x, y = dot(ax, data["eager: whole votes, allowance 1"], TYPICAL)
    ax.annotate("clean rule", (x, y), xytext=(x + 2.2, y), fontsize=small, color=_darker(TYPICAL), ha="left",
                va="center")
    x, y = dot(ax, data["eager: whole votes, allowance 2"], MID)
    ax.annotate("allowance 2", (x, y), xytext=(x + 2.2, y + 0.5), fontsize=small, color=_darker(MID, 0.8),
                ha="left", va="center")
    x, y = dot(ax, data[f"eager: whole votes, allowance {K}"], OURS)
    ax.annotate(f"allowance {K}", (x, y), xytext=(x + 2.2, y + 0.5), fontsize=small, color=OURS, ha="left",
                va="center", fontweight="bold")
    ax.text(31.5, 3.0, "3  better information:\ntold which side is eager", color=INK, fontsize=small, ha="left",
            va="bottom", linespacing=1.15)
    ax.text(71, 11.5, "achievable", color=SOFT, fontsize=small, ha="right", va="top", style="italic")
    ax.set_title("Outward", loc="left", color=INK)
    for a, letter in zip(axes, "ab"):
        a.set_xlim(0, 72); a.set_ylim(0, 12); a.set_xticks([0, 20, 40, 60]); a.set_yticks([0, 4, 8, 12])
        a.set_xlabel("votes before the call, of 100")
        _clean(a)
    _letter(axes[0], "a", dx=-0.2, dy=1.05); _letter(axes[1], "b", dx=-0.06, dy=1.05)
    fig.savefig(path)
    return fig


def draw_all(folder: str | Path = ".") -> list[Path]:
    folder = Path(folder)
    data = compute()
    jobs = [("whole_1_idea.png", lambda p: draw_idea(data["idea"], p)),
            ("whole_2_map.png", lambda p: draw_map(data["map"], p)),
            ("whole_3_live.png", lambda p: draw_live(data["live"], p)),
            ("whole_4_evidence.png", lambda p: draw_evidence(data["evidence"], p)),
            ("whole_5_attention.png", lambda p: draw_attention(data["live"], data["fixed"], p)),
            ("whole_6_frontier.png", lambda p: draw_frontier(data["frontier"], p))]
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
