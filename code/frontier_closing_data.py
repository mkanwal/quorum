"""Data for a closing figure of the frontier: votes against wrong calls in a community of
100, simple majority, every number of members in favour equally likely.

Writes paper/tables/frontier/closing_figure.csv with columns
    world      "random order" or "one side up to twice as eager"
    series     which curve or point
    parameter  the level, the quorum in votes, or blank
    votes      mean number of votes before the call
    wrong      probability of a wrong call
Series: the frontier (exact under random order; the best rules found by search among
rules that see only the tally when one side is more eager); the frontier with better
information (the rule is told which side is eager and by how much); fixed quorums of 3 to
70 votes and the same without their waste; the current rule (c = 10), the random-sample
rule and the audit rule at levels from 60% to 99.9%; the absolute majority.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import frontier as fr

N = 100
OUT = Path(__file__).resolve().parent.parent / "paper" / "tables" / "frontier"
LEVELS = (0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001)
WORLDS = {"random order": (1.0,), "one side up to twice as eager": fr.SELECTION}


def rows() -> list[tuple]:
    saved = np.load(OUT / "frontier_curves.npz")
    random = saved["random"][:, 1:]
    out = [("random order", "frontier", "", v, e) for v, e in random[np.argsort(random[:, 0])]]
    out += [("one side up to twice as eager", "frontier, best rules found", "", v, e) for v, e in saved["selection"]]
    out += [("one side up to twice as eager", "frontier with better information", "", v, e) for v, e in saved["known"]]
    C_ours, C_sample = fr.credibility(N, 10.0), fr.credibility(N, N)
    for world, eagerness in WORLDS.items():
        for q in range(3, 71):
            out.append((world, "fixed quorum", q, *fr.performance(fr.fixed_quorum_table(N, q), eagerness)))
            out.append((world, "fixed quorum without waste", q, *fr.performance(fr.early_closing_table(N, q), eagerness)))
        for a in LEVELS:
            out.append((world, "current rule", 1 - a, *fr.performance(fr.level_table(C_ours, a), eagerness)))
            out.append((world, "random-sample rule", 1 - a, *fr.performance(fr.level_table(C_sample, a), eagerness)))
            out.append((world, "audit rule", 1 - a, *fr.performance(fr.audit_table(N, a), eagerness)))
        out.append((world, "absolute majority", "", *fr.performance(fr.absolute_majority_table(N), eagerness)))
    return out


def main() -> None:
    with open(OUT / "closing_figure.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("world", "series", "parameter", "votes", "wrong"))
        for world, series, par, votes, wrong in rows():
            w.writerow((world, series, par, f"{votes:.4f}", f"{wrong:.6g}"))


if __name__ == "__main__":
    main()
