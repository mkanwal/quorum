"""The whole-vote rule: every vote counts as one person, with an optional allowance for
one side being more eager to vote early. Entry points for the paper's figures and tables.

The rule
--------
N members, threshold tau, tally (Y, Z), K = N - Y - Z silent members. Before any vote
every number M of members in favour is equally likely.

Base case (allowance 1): votes arrive in random order. Then the number S of silent
members in favour is BetaBin(K; 1 + Y, 1 + Z), and the credibility is
C(Y, Z) = P(Y + S > tau N). This is the paper's rule with w = 1 (the random-sample rule).

Allowance k > 1: each member in favour is w times as likely as each member against to
cast the next vote, and log w is spread evenly on [-log k, log k], independently of M
(it is not known which side is the eager one). The credibility is C_k(Y, Z) =
P(M > tau N | tally) under that belief, computed exactly over the members in favour and
over a grid of ``values`` eagerness ratios (41 by default; the five-value grid of the
first tables is too coarse for "a vote against never helps" in large communities).

The rule at level 1 - alpha accepts when C >= 1 - alpha and rejects when C <= alpha.

Usage:  python whole_vote.py [wiki-RfA.txt.gz polkadot_calls.pkl]
writes paper/tables/whole_vote/: numbers.txt, map_k*.csv, live_k*.csv.
"""
from __future__ import annotations

import csv
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

import frontier as fr
import frontier_calibrated as fc

OUT = Path(__file__).resolve().parent.parent / "paper" / "tables" / "whole_vote"
ALLOWANCES = (1, 2, 4, 8)
ACCEPT, REJECT, WAIT = fr.ACCEPT, fr.REJECT, fr.WAIT


# --------------------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=64)
def credibility(N: int, k: float = 1, tau: float = 0.5, values: int = 41) -> np.ndarray:
    """C[Y, Z], the probability that the proposal passes in full given the tally."""
    if k == 1:
        return fr.credibility(N, N, tau)
    return fc.selection_credibility(N, fc.eagerness_grid(k, values), tau=tau)


def tally_credibility(yes: int, no: int, N: int, k: float = 1, tau: float = 0.5) -> float:
    """Credibility of one tally (the number printed in Figure 1)."""
    return float(credibility(N, k, tau)[yes, no])


def rule_table(N: int, k: float = 1, level: float = 0.90, tau: float = 0.5) -> np.ndarray:
    """table[Y, Z] = +1 accept, -1 reject, 0 wait: the rule checked after every vote.
    Calls that are already certain are always made."""
    return fc.calibrated_table(credibility(N, k, tau), 1 - level, tau)


def share_needed(N: int, k: float = 1, level: float = 0.90, tau: float = 0.5) -> np.ndarray:
    """Rows (votes cast, fewest votes in favour that are accepted, the same as a share,
    the share at which the credibility crosses the level by straight line between whole
    tallies): the rule's curve on the map. nan where no tally of that size is accepted."""
    C = credibility(N, k, tau)
    rows = []
    for n in range(1, N):
        y = np.arange(n + 1)
        c = C[y, n - y]
        ok = np.nonzero(c >= level)[0]
        if len(ok) == 0:
            rows.append((n, np.nan, np.nan, np.nan))
            continue
        i = ok[0]
        cross = i / n if i == 0 else (i - 1 + (level - c[i - 1]) / (c[i] - c[i - 1])) / n
        rows.append((n, i, i / n, cross))
    return np.array(rows)


def unanimous(N: int, k: float = 1, level: float = 0.90, tau: float = 0.5):
    """Number of unanimous first votes in favour that settles a proposal."""
    C = credibility(N, k, tau)
    return next((n for n in range(1, N + 1) if C[n, 0] >= level), None)


# --------------------------------------------------------------------------------------
# How the rule performs
# --------------------------------------------------------------------------------------

def live(N: int, k: float = 1, level: float = 0.90, supporters: float = 1.0, tau: float = 0.5):
    """(wrong[M], votes[M]) for every number M of members in favour: probability of a
    wrong call and mean votes before the call when the rule is checked after every vote
    and each supporter is ``supporters`` times as likely as each opponent to vote next."""
    wrong, votes = fr.evaluate(rule_table(N, k, level, tau), (supporters,), tau)
    return wrong[0], votes[0]


def stated_and_made(N: int, k: float = 1, level: float = 0.90, world=(1.0,), tau: float = 0.5):
    """(mean votes, wrong calls stated, wrong calls made), averaged over every number of
    members in favour and over the eagerness ratios in ``world``."""
    C = credibility(N, k, tau)
    return fc.stated_and_made(rule_table(N, k, level, tau), C, world, tau=tau)


def own_world(k: float, values: int = 41) -> tuple:
    """The eagerness ratios the rule with allowance k assumes."""
    return (1.0,) if k == 1 else fc.eagerness_grid(k, values)


def is_monotone(N: int, k: float = 1, tau: float = 0.5) -> bool:
    """A vote against never raises the credibility and a vote in favour never lowers it."""
    return fc.credibility_is_monotone(credibility(N, k, tau))


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------

def _real_votes(pr, wiki_path: str, polkadot_path: str) -> None:
    import frontier_fitted as ff
    pr("Real votes (community = those who voted; a wrong call is one the final count overturns)")
    for name, votes, tau in (("Wikipedia admin votes, 70% threshold", ff.load_wikipedia(wiki_path), 0.7),
                             ("Polkadot referenda, accounts, simple majority", ff.load_polkadot(polkadot_path), 0.5)):
        tables = {}
        for N in sorted({len(v["yes"]) for v in votes}):
            tables[N] = {f"allowance {k}": credibility(N, k, tau) for k in ALLOWANCES}
            tables[N]["rule with c = 10"] = fr.credibility(N, 10.0, tau)
        res = ff.replay(votes, tables, tau)
        pr(f"  {name}: {len(votes)} votes. stated / made wrong calls at 90%, 99%; share of votes used (%) at 5, 2, 1% wrong")
        for rule, rows in res.items():
            r90, r99 = rows[np.argmin(np.abs(rows[:, 0] - 0.1))], rows[np.argmin(np.abs(rows[:, 0] - 0.01))]
            shares = [100 * ff.share_at(rows, t, len(votes)) for t in (0.05, 0.02, 0.01)]
            pr(f"    {rule:18s} 90%: {r90[3]:6.1f} / {int(r90[4]):4d} (used {100 * r90[2]:.1f}%)   99%: {r99[3]:5.1f} / {int(r99[4]):3d} "
               f"(used {100 * r99[2]:.1f}%)   shares {shares[0]:.1f}, {shares[1]:.1f}, {shares[2]:.1f}")


def _many(pr, N: int, reps: int) -> None:
    import attention as at
    pr(f"Many proposals: 20 proposals in a community of {N}, even attention with early closing, 90% level ({reps} draws)")
    for k in ALLOWANCES:
        table = rule_table(N, k)
        for q in (0.3, 0.5):
            r = at.illustration(np.random.default_rng(7), table, q=q, reps=reps)
            pr(f"  allowance {k}, budget of a {int(100 * q)}% quorum ({r['budget']} votes): decided {r['stat: decided']:.1f} of 20, "
               f"wrong {r['stat: wrong']:.2f}, votes used {r['stat: votes used']:.0f}; fixed quorum wrong {r['fixed: wrong']:.2f}; "
               f"votes to decide all 20: {r['votes to decide all']:.0f}")


def main(argv: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def pr(s=""):
        print(s, flush=True)
        lines.append(s)

    N = 100
    pr(f"Whole-vote rule, community of {N}, simple majority. Allowance 1 is the base case (random order).")
    pr("Figure 1: credibility of 35 to 0 and of 18 to 17")
    for k in ALLOWANCES:
        pr(f"  allowance {k}: {tally_credibility(35, 0, N, k):.6f} and {tally_credibility(18, 17, N, k):.4f}")
    pr("Unanimous first votes that settle a proposal, at 90% / 99%; votes needed at a two-to-one and a three-to-two split (90%)")
    for k in ALLOWANCES:
        C = credibility(N, k)
        splits = []
        for a, b in ((2, 1), (3, 2)):
            n = next((m * (a + b) for m in range(1, N) if m * (a + b) <= N and C[m * a, m * b] >= 0.9), None)
            splits.append(n)
        pr(f"  allowance {k}: {unanimous(N, k)} / {unanimous(N, k, 0.99)}; two to one {splits[0]}, three to two {splits[1]}; "
           f"credibility never rewards staying home: {is_monotone(N, k)}; rule participation-monotone at 90%: "
           f"{fr.is_participation_monotone(rule_table(N, k))}, at 99%: {fr.is_participation_monotone(rule_table(N, k, 0.99))}")
    worlds = {"random order": (1.0,), "supporters 2x as eager": (2.0,), "supporters 4x as eager": (4.0,)}
    for level in (0.90, 0.99):
        pr(f"Checked after every vote, {int(100 * level)}% level: mean votes, wrong calls stated %, made % (averaged over every split)")
        for k in ALLOWANCES:
            cells = []
            for name, world in {"its own belief": own_world(k), **worlds}.items():
                v, s, m = stated_and_made(N, k, level, world)
                cells.append(f"{name}: {v:.1f} votes, {100 * s:.2f}, {100 * m:.2f}")
            pr(f"  allowance {k}: " + " | ".join(cells))
    for k in ALLOWANCES:
        np.savetxt(OUT / f"map_k{k}.csv", share_needed(N, k), delimiter=",", fmt="%.6g",
                   header="votes_cast,fewest_yes_accepted,share,share_at_crossing", comments="")
        with open(OUT / f"live_k{k}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("members_in_favour", "wrong_random", "votes_random", "wrong_supporters_2x", "votes_supporters_2x"))
            a, b = live(N, k), live(N, k, supporters=2.0)
            for M in range(N + 1):
                w.writerow((M, f"{a[0][M]:.6g}", f"{a[1][M]:.4f}", f"{b[0][M]:.6g}", f"{b[1][M]:.4f}"))
    pr("Worst split for wrong calls at 90% (random order; supporters 2x as eager)")
    for k in ALLOWANCES:
        a, b = live(N, k), live(N, k, supporters=2.0)
        pr(f"  allowance {k}: {100 * a[0].max():.1f}% at {int(a[0].argmax())} in favour; {100 * b[0].max():.1f}% at {int(b[0].argmax())} in favour"
           f" (40 in favour: {100 * a[0][40]:.2f}% after {a[1][40]:.0f} votes; {100 * b[0][40]:.2f}% after {b[1][40]:.0f})")
    _many(pr, N, reps=4000)
    if len(argv) >= 2:
        _real_votes(pr, argv[0], argv[1])
    (OUT / "numbers.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
