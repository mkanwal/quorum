"""How the whole-vote rule and the paper's current rule behave outside the world they
were set for: other beliefs about how communities split, stronger eagerness, and a bloc
that votes first.

Run ``python frontier_robust.py`` from this folder; it writes
``paper/tables/frontier/robust_N100.txt``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import frontier as fr
import frontier_calibrated as fc

OUT = Path(__file__).resolve().parent.parent / "paper" / "tables" / "frontier"
N = 100
EAGER = {"random": (1.0,), "<=2x": fc.BELIEFS["2x"], "<=4x": fc.BELIEFS["4x"], "supp 2x": (2.0,),
         "supp 4x": (4.0,)}


def splits(N: int = N) -> dict:
    return {"uniform": fc.split_prior(N, 1.0), "s=3": fc.split_prior(N, 3.0), "s=10": fc.split_prior(N, 10.0),
            "coins": fc.split_prior(N, np.inf)}


def votes_for_winner(table: np.ndarray, m: int, tau: float = 0.5) -> np.ndarray:
    """The same rule, but no call for a side that has fewer than m votes, unless the
    result is already certain. A vote against never adds to the winner's count, so this
    keeps participation monotonicity."""
    N = table.shape[0] - 1
    t = table.copy()
    certain = fr.absolute_majority_table(N, tau)
    Y, Z = np.meshgrid(np.arange(N + 1), np.arange(N + 1), indexing="ij")
    t[(t == fr.ACCEPT) & (Y < m) & (certain == fr.WAIT)] = fr.WAIT
    t[(t == fr.REJECT) & (Z < m) & (certain == fr.WAIT)] = fr.WAIT
    return t


def votes_cast_first(table: np.ndarray, m: int) -> np.ndarray:
    """The same rule, but no call before m votes are cast (a minimum turnout)."""
    t = table.copy()
    for n in range(1, m):
        y = np.arange(n + 1)
        t[y, n - y] = fr.WAIT
    return t


def unanimous(table: np.ndarray):
    """Number of unanimous first votes in favour at which the rule accepts."""
    N = table.shape[0] - 1
    return next((n for n in range(1, N + 1) if table[n, 0] == fr.ACCEPT), None)


def bloc(table: np.ndarray, B: int, tau: float = 0.5) -> tuple[float, float]:
    """(P(wrong call), mean votes) when a bloc of B members votes in favour first and the
    other N - B members, with every number of them in favour equally likely, follow in
    random order."""
    N = table.shape[0] - 1
    R = N - B
    Mp = np.arange(R + 1)
    passes = (B + Mp) > tau * N + fr.EPS
    for n in range(1, B + 1):
        if table[n, 0] == fr.ACCEPT:
            return float((~passes).mean()), float(n)
    reach = np.zeros((R + 1, 1))
    reach[:, 0] = 1.0                                   # [M', y'] after n' of the others' votes
    wrong = votes = 0.0
    for n in range(R):
        y = np.arange(n + 1)
        call = table[B + y, n - y]
        stop = reach * (call != fr.WAIT)
        votes += (B + n) * stop.sum() / (R + 1)
        wrong += (stop[:, call == fr.ACCEPT].sum(1) * ~passes + stop[:, call == fr.REJECT].sum(1) * passes).sum() / (R + 1)
        cont = reach * (call == fr.WAIT)
        yes_left = np.clip(Mp[:, None] - y[None, :], 0, None)
        no_left = np.clip(R - Mp[:, None] - (n - y[None, :]), 0, None)
        left = yes_left + no_left
        p_yes = np.where(left > 0, yes_left / np.where(left > 0, left, 1), 0.0)
        new = np.zeros((R + 1, n + 2))
        new[:, 1:] += cont * p_yes
        new[:, :-1] += cont * (1 - p_yes)
        reach = new
    votes += N * reach.sum() / (R + 1)
    return float(wrong), float(votes)


def made(table: np.ndarray, eagerness, prior) -> tuple[float, float]:
    votes, _, wrong = fc.stated_and_made(table, np.zeros_like(table, dtype=float), eagerness, prior=prior)
    return votes, wrong


def matched(C: np.ndarray, target: float, guard: int = 0) -> tuple[np.ndarray, float]:
    """The level at which the rule makes ``target`` wrong calls in the base world (every
    split equally likely, one side up to twice as eager), and the rule at that level."""
    base = fc.split_prior(C.shape[0] - 1, 1.0)
    build = lambda a: votes_for_winner(fc.calibrated_table(C, a), guard) if guard else fc.calibrated_table(C, a)
    lo, hi = 1e-7, 0.45
    for _ in range(45):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if made(build(mid), EAGER["<=2x"], base)[1] < target else (lo, mid)
    return build(lo), lo


def compute() -> dict:
    current = fr.level_table(fr.credibility(N, 10.0), 0.10)
    target = made(current, EAGER["<=2x"], fc.split_prior(N, 1.0))[1]
    C2 = fc.selection_credibility(N, fc.BELIEFS["2x"])
    rules = {"current rule (90%)": (current, 0.10)}
    rules["whole votes k=2"] = matched(C2, target)
    rules["whole votes k=2, 17 for the winner"] = matched(C2, target, guard=17)
    for s in (3.0, 10.0):
        rules[f"whole votes k=2 s={s:g}"] = matched(fc.selection_credibility(N, fc.BELIEFS["2x"], prior=fc.split_prior(N, s)), target)
    for s in (10.0, 30.0):
        rules[f"whole votes k=1 s={s:g}"] = matched(fc.selection_credibility(N, (1.0,), prior=fc.split_prior(N, s)), target)
    fair = {}
    for name, (table, level) in rules.items():
        fair[name] = {"level": 1 - level, "unanimous": unanimous(table),
                      "monotone": fr.is_participation_monotone(table),
                      "cells": {(sp, e): made(table, ws, prior) for sp, prior in splits().items()
                                for e, ws in EAGER.items()}}
    at90 = fc.calibrated_table(C2, 0.10)
    C2s10 = fc.selection_credibility(N, fc.BELIEFS["2x"], prior=fc.split_prior(N, 10.0))
    guards = {"current rule": current, "whole votes k=2": at90,
              "no call before 10 votes cast": votes_cast_first(at90, 10),
              "10 votes for the winner": votes_for_winner(at90, 10),
              "20 votes for the winner": votes_for_winner(at90, 20),
              "10 imaginary votes a side": fc.calibrated_table(C2s10, 0.10)}
    blocs = {}
    for name, table in guards.items():
        blocs[name] = {"base": made(table, EAGER["<=2x"], fc.split_prior(N, 1.0)), "unanimous": unanimous(table),
                       "monotone": fr.is_participation_monotone(table), "wasted": fr.wasted(table),
                       "bloc": {B: bloc(table, B) for B in (3, 5, 10, 20)}}
    return {"fair": fair, "blocs": blocs, "target": target}


def report(data: dict) -> list[str]:
    lines = [f"Community of {N}. Rules set to {100 * data['target']:.2f}% wrong calls in the base world",
             "(every split equally likely, one side up to twice as eager), then moved to other worlds.",
             "Cells: wrong calls % (votes). Columns: split / eagerness.", ""]
    keys = [(sp, e) for sp in splits() for e in EAGER]
    lines.append(f"{'rule (level, unanimous)':46s}" + " ".join(f"{sp + '/' + e:>14s}" for sp, e in keys))
    for name, row in data["fair"].items():
        label = f"{name} ({100 * row['level']:.4g}%, {row['unanimous']})"
        lines.append(f"{label:46s}" + " ".join(f"{100 * row['cells'][k][1]:6.2f} ({row['cells'][k][0]:4.1f})" for k in keys)
                     + f"  monotone={row['monotone']}")
    lines += ["", "A bloc votes in favour first (others uniform, random order). All rules at the 90% level.",
              f"{'rule':32s} {'base votes':>10s} {'wrong %':>8s} {'unan':>5s} {'monotone':>9s}  bloc 3, 5, 10, 20: wrong % (votes)"]
    for name, row in data["blocs"].items():
        cells = " ".join(f"{100 * w:5.1f} ({v:3.0f})" for w, v in row["bloc"].values())
        lines.append(f"{name:32s} {row['base'][0]:10.1f} {100 * row['base'][1]:8.2f} {row['unanimous']:5d} "
                     f"{str(row['monotone']):>9s}  {cells}")
    return lines


if __name__ == "__main__":
    text = report(compute())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"robust_N{N}.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
