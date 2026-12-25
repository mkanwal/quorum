"""Sweep of rule families for the note on the frontier: more community sizes, stronger
selection, and several settings of each rule's parameters.

For each rule the exact mean number of votes and probability of a wrong call are computed
for every eagerness ratio in ``RATIOS`` (members in favour uniform on 0..N), and written
to ``paper/tables/frontier/sweep_N<N>.csv``. ``frontier_sweep_report.py`` reads the files.

Run ``python frontier_sweep.py N [mode [part parts]]`` from this folder. Mode ``quick``
uses fewer rules and ratios; ``whole`` and ``wholequick`` compute the rules in which every
vote counts in full with an explicit limit on the silent members; ``part parts`` splits
the rules over several processes.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

import frontier as fr

RATIOS = (0.125, 0.25, 0.5, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0, 4.0, 8.0)
QUICK_RATIOS = (0.25, 0.5, 1.0, 2.0, 4.0)
ALPHAS = (0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01, 0.005,
          0.002, 0.001)
OUT = Path(__file__).resolve().parent.parent / "paper" / "tables" / "frontier"


def strict_sample_table(N: int, alpha: float, tau: float = 0.5) -> np.ndarray:
    """Random-sample rule at a level too close to one for ``1 - alpha`` in floating
    point: accept when the probability of failing is at most alpha, reject when the
    probability of passing is at most alpha."""
    from scipy import stats
    table = np.zeros((N + 1, N + 1), dtype=int)
    for n in range(1, N):
        y = np.arange(n + 1)
        z = n - y
        needed = np.floor(tau * N - y + fr.EPS)
        p_pass = stats.betabinom.sf(needed, N - n, 1 + y, 1 + z)
        p_fail = stats.betabinom.cdf(needed, N - n, 1 + y, 1 + z)
        table[y, z] = np.where(p_fail <= alpha, fr.ACCEPT, np.where(p_pass <= alpha, fr.REJECT, fr.WAIT))
    return table


def whole_vote_table(N: int, alpha: float, gap: float = 0.0, r: float = 0.0, tau: float = 0.5) -> np.ndarray:
    """Every vote counts in full, with an explicit limit on how different the silent
    members may be.

    The silent members are first predicted as a random sample would predict them (uniform
    prior, so the number S in favour among the K silent is beta-binomial). The rule then
    accepts if the proposal would still pass with probability at least ``1 - alpha`` after
    the silent members are made less favourable by the limit, and rejects if it would
    still fail after they are made more favourable by it. The limit is either a fixed
    difference ``gap`` between the share in favour among voters and among the silent
    (K * gap members), or the difference allowed by a correlation of at most ``r`` between
    having voted and being in favour (r * s * N * sqrt(K / n) members). With no limit this
    is the random-sample rule; with ``alpha = 1/2`` and large N the correlation version is
    the bounded-correlation curve. Calls that are already certain are always made."""
    from scipy import stats
    s = (tau * (1 - tau)) ** 0.5
    table = fr.absolute_majority_table(N, tau)
    for n in range(1, N):
        y = np.arange(n + 1)
        z = n - y
        K = N - n
        shift = gap * K + r * s * N * (K / n) ** 0.5
        p_fail = stats.betabinom.cdf(np.floor(tau * N - y + shift + fr.EPS), K, 1 + y, 1 + z)
        p_pass = stats.betabinom.sf(np.floor(tau * N - y - shift + fr.EPS), K, 1 + y, 1 + z)
        row = table[y, z]
        row = np.where((row == fr.WAIT) & (p_fail <= alpha), fr.ACCEPT, row)
        row = np.where((row == fr.WAIT) & (p_pass <= alpha), fr.REJECT, row)
        table[y, z] = row
    return table


GAPS = (0.02, 0.04, 0.06, 0.08, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
CORRS = (0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)


def whole_vote_rules(N: int, quick: bool):
    """The families asked for after the first sweep: full-weight votes with a limit."""
    gaps = (0.05, 0.1, 0.2, 0.3) if quick else GAPS
    corrs = (0.1, 0.2, 0.3) if quick else CORRS
    for level in ((0.1,) if quick else (0.1, 0.01)):
        for d in gaps:
            yield "gap", f"{100 * (1 - level):g}%", d, whole_vote_table(N, level, gap=d)
    for r in corrs:
        yield "corr", "90%", r, whole_vote_table(N, 0.1, r=r)
    if not quick:
        for a in ALPHAS[3:]:
            yield "gap", "d=0.15", a, whole_vote_table(N, a, gap=0.15)


def rules(N: int, quick: bool):
    cs = (10.0, 20.0, 50.0) if quick else (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
    alphas = (0.3, 0.1, 0.03, 0.01) if quick else ALPHAS
    rs = (0.1, 0.15, 0.2, 0.3) if quick else (0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2,
                                                    0.225, 0.25, 0.275, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)
    for c in cs:
        if c >= N and c != N:
            continue
        C = fr.credibility(N, c)
        for a in alphas:
            yield "ours", f"c={c:g}", a, fr.level_table(C, a)
    for r in rs:
        yield "curve", "", r, fr.curve_table(N, r)
    for e in ((6, 12, 20, 30) if quick else (0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 12, 16, 20, 25, 30)):
        yield "sample", "", 10.0 ** -e, strict_sample_table(N, 10.0 ** -e)
    if not quick:
        for e in (0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 12, 16, 20):
            yield "audit", "", 10.0 ** -e, fr.audit_table(N, 10.0 ** -e)
        for q in range(5, 100, 5):
            yield "fixed", "", q / 100, fr.fixed_quorum_table(N, int(round(q * N / 100)))


def main() -> int:
    N = int(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "full"
    quick = mode in ("quick", "wholequick")
    whole = mode in ("whole", "wholequick")
    part, parts = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    ratios = QUICK_RATIOS if quick else RATIOS
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (f"sweep_N{N}.csv" if parts == 1 else f"sweep_N{N}_part{part}.csv")
    if whole:
        path = OUT / f"sweep_N{N}_part_whole{part}.csv"
    start = time.time()
    with open(path, "w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["N", "family", "variant", "parameter", "ratio", "votes", "wrong"])
        for k, (family, variant, parameter, table) in enumerate((whole_vote_rules if whole else rules)(N, quick)):
            if k % parts != part:
                continue
            wrong, votes = fr.evaluate(table, ratios)
            for i, ratio in enumerate(ratios):
                out.writerow([N, family, variant, parameter, f"{ratio:.6g}", f"{votes[i].mean():.6f}",
                              f"{wrong[i].mean():.10f}"])
            handle.flush()
            print(f"{time.time() - start:7.1f}s {family} {variant} {parameter}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
