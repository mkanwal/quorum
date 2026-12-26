"""A calibrated rule: every vote counts in full, and how much more eager one side is to
vote is an explicit uncertain quantity.

The belief is one distribution over worlds. Every number of members in favour is equally
likely. One side may be more eager: each member in favour is ``w`` times as likely as each
member against to cast the next vote, and ``w`` has a prior (for example one of
1/2, 1/sqrt 2, 1, sqrt 2, 2 with equal chances: "one side up to twice as eager, we do not
know which"). The credibility of a tally is the probability, under this belief, that the
proposal passes in full given that tally. With ``w = 1`` for sure this is the random-sample
rule. Nothing is discounted: the caution comes from the prior on ``w`` alone.

This module computes that credibility exactly, the rule that stops at a level of it, how
well the stated confidence matches the wrong calls made (calibration) in the assumed world
and in others, and the rule's attention and wrong calls as the level moves.

Run ``python frontier_calibrated.py [N]`` from this folder; it writes
``paper/tables/frontier/calibrated_N<N>.txt`` and ``calibrated_N<N>.npz``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import frontier as fr

OUT = Path(__file__).resolve().parent.parent / "paper" / "tables" / "frontier"
BELIEFS = {"2x": (0.5, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0), "4x": (0.25, 0.5, 1.0, 2.0, 4.0),
           "8x": (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)}
WORLDS = {"random order": (1.0,), "one side up to 2x": BELIEFS["2x"], "one side up to 4x": BELIEFS["4x"],
          "one side up to 8x": BELIEFS["8x"], "supporters 1.4x": (2 ** 0.5,), "supporters 2x": (2.0,),
          "supporters 4x": (4.0,)}
LEVELS = (0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002,
          0.0001, 0.00003, 0.00001)


def eagerness_grid(k: float, values: int = 41) -> tuple:
    """Eagerness ratios evenly spaced in the logarithm between 1/k and k: the belief
    "one side may be up to k times as eager" on a grid fine enough to stand for an even
    spread. The tables of the note use the five- and seven-value grids in ``BELIEFS``."""
    return tuple(float(x) for x in np.exp(np.linspace(-np.log(k), np.log(k), values)))


def credibility_is_monotone(C: np.ndarray, tol: float = 1e-12) -> bool:
    """A vote against never raises the credibility and a vote in favour never lowers it."""
    N = C.shape[0] - 1
    for n in range(N - 1):
        y = np.arange(n + 1)
        here = C[y, n - y]
        if np.nanmax(C[y, n - y + 1] - here) > tol or np.nanmax(here - C[y + 1, n - y]) > tol:
            return False
    return True


def _walk(table: np.ndarray, eagerness):
    """Yield (n, reach[w, M, Y]) for n = 0..N-1: the probability of arriving at each tally
    after n votes without an earlier call, one vote at a time (nothing is stored)."""
    N = table.shape[0] - 1
    w = np.asarray(eagerness, dtype=float)[:, None, None]
    r = np.zeros((len(eagerness), N + 1, 1))
    r[:, :, 0] = 1.0
    for n in range(N):
        yield n, r
        y = np.arange(n + 1)
        cont = r * (table[y, n - y] == fr.WAIT)
        p_yes = fr._p_yes(N, n, w)
        new = np.zeros((len(eagerness), N + 1, n + 2))
        new[:, :, 1:] += cont * p_yes
        new[:, :, :-1] += cont * (1 - p_yes)
        r = new


def split_prior(N: int, s: float) -> np.ndarray:
    """Belief about how communities split: each member is in favour with a probability
    drawn from Beta(s, s). ``s = 1`` makes every number in favour equally likely; a larger
    ``s`` says votes are usually closer; ``s = inf`` is a fair coin for every member."""
    from scipy import stats
    M = np.arange(N + 1)
    return stats.binom.pmf(M, N, 0.5) if np.isinf(s) else stats.betabinom.pmf(M, N, s, s)


def band_prior(N: int, lo: int, hi: int) -> np.ndarray:
    """Members in favour uniform on lo..hi."""
    M = np.arange(N + 1)
    inside = (M >= lo) & (M <= hi)
    return inside / inside.sum()


def selection_credibility(N: int, eagerness, weights=None, tau: float = 0.5, prior=None) -> np.ndarray:
    """C[Y, Z]: probability that the proposal passes in full given the tally, when M has
    the given prior (uniform on 0..N if omitted) and the eagerness ratio has the given
    prior. Exact."""
    weights = np.full(len(eagerness), 1 / len(eagerness)) if weights is None else np.asarray(weights)
    prior = np.full(N + 1, 1 / (N + 1)) if prior is None else np.asarray(prior)
    passes = np.arange(N + 1) > tau * N + fr.EPS
    C = np.full((N + 1, N + 1), np.nan)
    for n, like in _walk(np.zeros((N + 1, N + 1), dtype=int), eagerness):
        joint = np.tensordot(weights, like, axes=1) * prior[:, None]   # [M, Y]
        total = joint.sum(0)
        y = np.arange(n + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            C[y, n - y] = np.where(total > 0, joint[passes].sum(0) / total, np.nan)
    y = np.arange(N + 1)
    C[y, N - y] = passes.astype(float)
    return C


def calibrated_table(C: np.ndarray, alpha: float, tau: float = 0.5) -> np.ndarray:
    """Stop when the credibility is at least 1 - alpha or at most alpha; calls that are
    already certain are always made."""
    N = C.shape[0] - 1
    table = fr.absolute_majority_table(N, tau)
    with np.errstate(invalid="ignore"):
        table[(table == fr.WAIT) & (C >= 1 - alpha)] = fr.ACCEPT
        table[(table == fr.WAIT) & (C <= alpha)] = fr.REJECT
    table[0, 0] = fr.WAIT
    return table


def stated_and_made(table: np.ndarray, C: np.ndarray, eagerness, weights=None, tau: float = 0.5, prior=None):
    """(mean votes, wrong calls the rule states it will make, wrong calls it makes) in the
    world with the given eagerness ratios and distribution of members in favour (uniform
    if omitted). The stated figure is the mean, over the calls made, of one minus the
    credibility of the side called."""
    N = table.shape[0] - 1
    weights = np.full(len(eagerness), 1 / len(eagerness)) if weights is None else np.asarray(weights)
    prior = np.full(N + 1, 1 / (N + 1)) if prior is None else np.asarray(prior)
    passes = np.arange(N + 1) > tau * N + fr.EPS
    stated = made = votes = 0.0
    open_mass = 1.0
    for n, reach in _walk(table, eagerness):
        y = np.arange(n + 1)
        call = table[y, n - y]
        by_m = np.tensordot(weights, reach, axes=1) * prior[:, None]   # [M, Y]
        stop = by_m.sum(0) * (call != fr.WAIT)
        risk = np.where(call == fr.ACCEPT, 1 - C[y, n - y], np.where(call == fr.REJECT, C[y, n - y], 0.0))
        stated += float((stop * np.nan_to_num(risk)).sum())
        made += float(by_m[~passes][:, call == fr.ACCEPT].sum() + by_m[passes][:, call == fr.REJECT].sum())
        votes += n * float(stop.sum())
        open_mass -= float(stop.sum())
    return votes + N * open_mass, stated, made


def compute(N: int = 100, beliefs=None, worlds=None, levels=LEVELS) -> dict:
    out = {}
    beliefs = BELIEFS if beliefs is None else {k: BELIEFS[k] for k in beliefs}
    worlds = WORLDS if worlds is None else {k: WORLDS[k] for k in worlds}
    cred = {name: selection_credibility(N, e) for name, e in beliefs.items()}
    cred["none"] = fr.credibility(N, N)
    cred["ours"] = fr.credibility(N, 10.0)
    for rule, C in cred.items():
        for world, e in worlds.items():
            rows = []
            for a in levels:
                table = fr.level_table(C, a) if rule == "ours" else calibrated_table(C, a)
                rows.append((a,) + stated_and_made(table, C, e))
            out[f"{rule}|{world}"] = np.array(rows)
    out["monotone"] = np.array([fr.is_participation_monotone(calibrated_table(cred[b], a))
                                for b in beliefs for a in levels])
    return out


def votes_at(rows: np.ndarray, target: float) -> float:
    keep = []
    for a, e in sorted(zip(rows[:, 1], rows[:, 3])):
        if e > 0 and (not keep or e < keep[-1][1]):
            keep.append((a, e))
    if len(keep) < 2 or not keep[-1][1] <= target <= keep[0][1]:
        return float("nan")
    es = np.array([e for _, e in keep])[::-1]
    vs = np.array([a for a, _ in keep])[::-1]
    return float(np.interp(np.log(target), np.log(es), vs))


def report(N: int, out: dict) -> list[str]:
    names = {"none": "whole votes, no allowance (random-sample rule)", "2x": "whole votes, one side up to 2x",
             "4x": "whole votes, one side up to 4x", "8x": "whole votes, one side up to 8x",
             "ours": "current rule (c = 10)"}
    lines = [f"Community of {N}, simple majority, members in favour uniform.",
             f"Participation-monotone at every belief and level tested: {bool(out['monotone'].all())}", "",
             "Calibration at the 90% and 99% levels: votes, wrong calls stated (%), wrong calls made (%)"]
    worlds = [w for w in WORLDS if f"none|{w}" in out]
    names = {k: v for k, v in names.items() if any(key.startswith(k + "|") for key in out)}
    for world in worlds:
        lines.append(f"  World: {world}")
        for rule, label in names.items():
            rows = out[f"{rule}|{world}"]
            cells = []
            for a in (0.1, 0.01):
                r = rows[np.isclose(rows[:, 0], a)][0]
                cells.append(f"{r[1]:6.1f} {100 * r[2]:6.2f} {100 * r[3]:7.3f}")
            lines.append(f"    {label:48s} 90%: {cells[0]}   99%: {cells[1]}")
    targets = (0.05, 0.02, 0.01, 0.005, 0.002, 0.001)
    lines += ["", "Votes needed for a given probability of a wrong call, moving the level"]
    for world in worlds:
        lines.append(f"  World: {world}" + "".join(f"{100 * t:>8.1f}%" for t in targets).rjust(70))
        for rule, label in names.items():
            row = [votes_at(out[f"{rule}|{world}"], t) for t in targets]
            lines.append(f"    {label:48s}" + "".join(f"{v:9.1f}" if v == v else f"{'-':>9s}" for v in row))
    return lines


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    if N <= 150:
        result = compute(N)
    else:                                   # larger communities: the cases that matter, fewer levels
        result = compute(N, beliefs=("2x", "4x"), worlds=("random order", "one side up to 2x",
                                                           "one side up to 4x", "supporters 2x"),
                         levels=(0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0001, 0.00001))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"calibrated_N{N}.npz", **result)
    text = report(N, result)
    (OUT / f"calibrated_N{N}.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
