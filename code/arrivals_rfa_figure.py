"""Figure for the arrival section: Wikipedia Requests for Adminship.

Usage:  python arrivals_rfa_figure.py /path/to/wiki-RfA.txt.gz rfa_credibilities.csv out.png

Panel a: share of each side's seven-day votes cast by each day, averaged over
candidacies from 2007 or earlier with at least ten votes on each side; bands
are 95% bootstrap intervals of the mean over candidacies.
Panel b: stated credibility of the current leader after one day against how
often that leader held at the deadline (candidacies from 2008 onwards,
threshold 0.7), with 95% Wilson intervals.  ``rfa_credibilities.csv`` is
written by ``arrivals_rfa.py``.
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arrivals_rfa as rfa  # noqa: E402

SUPPORT, OPPOSE = "#1B5E9E", "#C4570B"
ONE, TWO = "#6B6B6B", "#111111"
BINS = [0.0, 0.5, 0.7, 0.9, 0.99, 1.0000001]


def side_curves(votes, grid, min_side=10, reps=2000, seed=7):
    """Mean share of each side's votes in by each grid day, with bootstrap bands."""
    gy, gz = [], []
    for e in votes:
        y, t = e["yes"], e["days"]
        if y.sum() < min_side or (~y).sum() < min_side:
            continue
        gy.append((t[y][:, None] <= grid).mean(axis=0))
        gz.append((t[~y][:, None] <= grid).mean(axis=0))
    gy, gz = np.array(gy), np.array(gz)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gy), size=(reps, len(gy)))
    out = {}
    for name, g in (("support", gy), ("oppose", gz)):
        boot = g[idx].mean(axis=1)
        out[name] = (g.mean(axis=0), np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0))
    return out, len(gy)


def calibration_points(cred: pd.DataFrame, day: float = 1.0) -> pd.DataFrame:
    d = cred[cred.day == day]
    rows = []
    for rule in ("one", "two"):
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            b = d[(d[rule] >= lo) & (d[rule] < hi)]
            if len(b) == 0:
                continue
            k = int(b.held.sum())
            ci = stats.binomtest(k, len(b)).proportion_ci(method="wilson")
            rows.append(dict(rule=rule, n=len(b), stated=b[rule].mean(), held=k / len(b), lo=ci.low, hi=ci.high))
    return pd.DataFrame(rows)


def draw(data_path: str, cred_path: str):
    E = rfa.load(data_path)
    train = [e for e in E if e["year"] <= 2007]
    grid = np.linspace(0, rfa.DEADLINE, 57)
    curves, n_side = side_curves(train, grid)
    cal = calibration_points(pd.read_csv(cred_path))

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.38, 2.9), layout="constrained")

    for name, color, style in (("support", SUPPORT, "-"), ("oppose", OPPOSE, "--")):
        mean, lo, hi = curves[name]
        a.fill_between(grid, lo, hi, color=color, alpha=0.25, linewidth=0)
        a.plot(grid, mean, style, color=color, linewidth=1.6)
    i, j = np.searchsorted(grid, 1.5), np.searchsorted(grid, 3.0)
    a.annotate("support", (grid[i], curves["support"][0][i]), xytext=(-6, 8), textcoords="offset points",
               ha="right", color=SUPPORT)
    a.annotate("oppose", (grid[j], curves["oppose"][0][j]), xytext=(8, -12), textcoords="offset points",
               ha="left", color=OPPOSE)
    a.set_xlabel("Days since the first vote")
    a.set_ylabel("Share of the side's votes cast")
    a.set_xticks(range(0, 8))
    a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a.set_xlim(-0.15, 7.15)
    a.set_ylim(-0.03, 1.03)

    b.plot([0.37, 1.0], [0.37, 1.0], color="#8A8A8A", linewidth=0.8, zorder=1, label="stated = realised")
    for rule, color, marker, face, label, dx in (("one", ONE, "o", "white", "one arrival curve", -0.006),
                                                 ("two", TWO, "s", TWO, "one curve per side", 0.006)):
        d = cal[cal.rule == rule]
        b.errorbar(d.stated + dx, d.held, yerr=[d.held - d.lo, d.hi - d.held], fmt=marker, color=color,
                   markerfacecolor=face, markersize=4.5, linewidth=0.9, capsize=2, label=label, zorder=3)
    b.set_xlabel("Stated credibility of the current leader")
    b.set_ylabel("Share of leaders that held")
    b.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    b.set_xlim(0.36, 1.03)
    b.set_ylim(-0.04, 1.04)
    b.legend(loc="lower right", frameon=False, handletextpad=0.3)

    for ax, letter in ((a, "a"), (b, "b")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.2, 1.04, letter, transform=ax.transAxes, fontweight="bold",
                fontsize=plt.rcParams["axes.labelsize"] + 1, va="bottom")
    return fig, curves, n_side, cal


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 400})
    fig, _, _, _ = draw(sys.argv[1], sys.argv[2])
    fig.savefig(sys.argv[3], bbox_inches="tight")
