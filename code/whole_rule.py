"""The paper's main rule: every vote counts in full, with one allowance for eager voters.

The clean rule.  Nothing is known beforehand about the silent members' rate of support:
Beta(1, 1).  Each vote in favour adds 1 to the first number and each vote against adds 1
to the second, the silent members then vote independently at that rate, and the
credibility is the probability that the proposal passes in full.  This is exact when every
number of members in favour is equally likely and votes arrive in random order.

The allowance.  One side may be keener to vote early.  Each member in favour who has not
voted is ``w`` times as likely to cast the next vote as each member against, and the
logarithm of ``w`` is spread evenly between ``-log k`` and ``log k``: either side may be
the eager one, by a factor of up to ``k``.  The credibility is again the probability that
the proposal passes in full given the tally.  ``k = 1`` is the clean rule.  The spread is
computed on ``GRID`` equally spaced values of ``log w`` (``frontier_calibrated``).

``python whole_rule.py wiki-RfA.txt.gz polkadot_calls.pkl`` writes the tables of
``paper/tables/whole``: ``allowances.csv`` (the rule at 100 members), ``real_votes.csv``
(stated and made wrong calls on Wikipedia and Polkadot votes, averaged over ``THINNINGS``
random thinnings; ``real_votes_by_thinning.csv`` has each one), ``eagerness_by_position.csv``
and ``many_proposals.txt``.  Without the two data files only the first and last are written.
"""

from __future__ import annotations

import csv
import functools
import math
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

import frontier as fr
import frontier_calibrated as fc

OUT = Path(__file__).resolve().parent.parent / "paper" / "tables" / "whole"
ALLOWANCES = (1, 2, 4, 8)      # 1 is the clean rule
EXAMPLE = 8                    # the allowance of the paper's worked examples
GRID = 41
BARS = (0.10, 0.01)
SEED = 20261226
THINNINGS = 20                 # random thinnings of the real votes that the tables average over
BOOTSTRAP = 500                # resamples of the votes behind the intervals for eagerness


def eagerness(k: float) -> tuple:
    """The values of the eagerness ratio that stand for "up to k times, either way"."""
    return (1.0,) if k == 1 else fc.eagerness_grid(k, GRID)


@functools.lru_cache(maxsize=None)
def credibility(k: float, N: int = 100, tau: float = 0.5) -> np.ndarray:
    """C[Y, Z]: probability that the proposal passes in full given the tally."""
    return fc.selection_credibility(N, eagerness(k), tau=tau)


def clean_credibility(yes: int, no: int, N: int, tau: float = 0.5) -> float:
    """The clean rule from its definition: rate ~ Beta(1 + yes, 1 + no), the silent
    members binomial at that rate (a beta-binomial count)."""
    from scipy import stats
    silent = N - yes - no
    need = math.floor(tau * N + fr.EPS) + 1 - yes        # votes in favour still needed
    if need <= 0:
        return 1.0
    return float(stats.betabinom.sf(need - 1, silent, 1 + yes, 1 + no)) if silent else 0.0


def table(k: float, alpha: float = 0.10, N: int = 100, tau: float = 0.5) -> np.ndarray:
    """The rule's call at every tally: stop when the credibility reaches 1 - alpha or alpha."""
    return fc.calibrated_table(credibility(k, N, tau), alpha, tau)


def unanimous(k: float, alpha: float, N: int = 100) -> int:
    """Unanimous first votes in favour at which a proposal is accepted (simple majority).

    Computed from the definition for a unanimous tally, so that large communities need
    no table: P(first n votes in favour | M, w) = prod_i w (M - i) / (w (M - i) + N - M).
    """
    M = np.arange(N + 1, dtype=float)[None, :]
    w = np.asarray(eagerness(k))[:, None]
    passes = np.arange(N + 1) > N / 2
    logp = np.zeros((len(w), N + 1))
    for n in range(1, N + 1):
        left = np.clip(M - (n - 1), 0, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            logp += np.log(w * left / (w * left + (N - M)))
        p = np.exp(logp).mean(0)
        if p[passes].sum() / p.sum() >= 1 - alpha:
            return n
    return N


def tipping_eagerness(a: float, b: float) -> float:
    """How many times as eager the winning side must have been for a large community's
    result to be overturned; a and b are the winner's and loser's votes as shares of the
    membership (infinite once the winner has an absolute majority)."""
    return math.inf if a >= 0.5 else math.log(1 - 2 * a) / math.log(1 - 2 * b)


def large_community_share(b: float, k: float) -> float:
    """Votes in favour, as a share of a large community, above which the proposal passes
    in full for every eagerness up to k when a share b has voted against."""
    return (1 - (1 - 2 * b) ** k) / 2


def summary(N: int = 100) -> list[dict]:
    """The rule at each allowance and bar: unanimous votes that settle, and votes, wrong
    calls stated and wrong calls made, averaged over the N + 1 communities, under random
    order and in the world the allowance assumes."""
    rows = []
    for k in ALLOWANCES:
        C = credibility(k, N)
        for alpha in BARS:
            t = table(k, alpha, N)
            wrong, votes = fr.evaluate(t, (1.0,))
            v0, s0, m0 = fc.stated_and_made(t, C, (1.0,))
            v1, s1, m1 = fc.stated_and_made(t, C, eagerness(k))
            v8, s8, m8 = fc.stated_and_made(t, C, eagerness(8))
            rows.append({"allowance": k, "level": 1 - alpha,
                         "unanimous_votes_100": unanimous(k, alpha, 100),
                         "unanimous_votes_100000": unanimous(k, alpha, 100_000),
                         "votes_random": v0, "stated_random": s0, "made_random": m0,
                         "worst_community_random": float(wrong[0].max()),
                         "votes_own_world": v1, "stated_own_world": s1, "made_own_world": m1,
                         "votes_up_to_8": v8, "stated_up_to_8": s8, "made_up_to_8": m8,
                         "vote_against_never_helps": bool(fc.credibility_is_monotone(C))})
    return rows


# --------------------------------------------------------------------------------------
# Real votes
# --------------------------------------------------------------------------------------

def replay(votes: list[dict], tau: float, discount_c: float = 10.0) -> list[dict]:
    """Stated and made wrong calls on real votes, at each allowance and bar.

    The community of a vote is those who voted in it, known in hindsight; a wrong call is
    one that the final count overturns.  The rule of the appendix that counts a vote as
    ``c / N`` of a draw is replayed beside the allowances.
    """
    import frontier_fitted as ff
    tables = {}
    for N in sorted({len(v["yes"]) for v in votes}):
        tables[N] = {f"allowance {k}": credibility(k, N, tau) for k in ALLOWANCES}
        tables[N][f"discount rule, c = {discount_c:g}"] = _discount_credibility(N, discount_c, tau)
    rows = []
    for rule, values in ff.replay(votes, tables, tau, levels=BARS).items():
        for alpha, calls, used, stated, made, sd in values:
            rows.append({"rule": rule, "level": 1 - alpha, "votes": len(votes), "calls": int(calls),
                         "share_of_votes_used": used, "stated_wrong": stated, "made_wrong": int(made),
                         "sd_of_stated": sd})
    return rows


@functools.lru_cache(maxsize=None)
def _discount_credibility(N: int, c: float, tau: float) -> np.ndarray:
    return fr.credibility(N, c, tau)


def replay_thinnings(wiki_path: str, polkadot_path: str, thinnings: int = THINNINGS) -> list[dict]:
    """``replay`` on each of ``thinnings`` random thinnings of the two records (seeds
    ``SEED``, ``SEED + 1``, ...): one row per community, thinning, rule and level."""
    import frontier_fitted as ff
    seed, rows = ff.SEED, []
    try:
        for i in range(thinnings):
            ff.SEED = SEED + i
            for name, (votes, tau) in load_real_votes(wiki_path, polkadot_path).items():
                rows += [{"community": name, "threshold": tau, "thinning": i, **r} for r in replay(votes, tau)]
    finally:
        ff.SEED = seed
    return rows


def average_over_thinnings(rows: list[dict]) -> list[dict]:
    """Means over the thinnings, the least and most wrong calls made in any of them, and
    in how many the wrong calls made exceed the wrong calls stated by over two standard
    deviations of the stated count."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["community"], r["threshold"], r["rule"], r["level"]), []).append(r)
    out = []
    for (community, tau, rule, level), g in groups.items():
        mean = lambda key: float(np.mean([r[key] for r in g]))
        out.append({"community": community, "threshold": tau, "rule": rule, "level": level,
                    "votes": g[0]["votes"], "thinnings": len(g), "calls": mean("calls"),
                    "share_of_votes_used": mean("share_of_votes_used"), "stated_wrong": mean("stated_wrong"),
                    "made_wrong": mean("made_wrong"), "sd_of_stated": mean("sd_of_stated"),
                    "made_least": min(r["made_wrong"] for r in g), "made_most": max(r["made_wrong"] for r in g),
                    "thinnings_over_two_sd": sum(r["made_wrong"] > r["stated_wrong"] + 2 * r["sd_of_stated"] for r in g)})
    return out


def eagerness_by_position(votes: list[dict], blocks=((0, 5), (5, 10), (10, 20), (20, 40), (40, None)),
                          resamples: int = BOOTSTRAP) -> list[dict]:
    """How many times as likely a supporter was to cast the next vote as an opponent, by
    position in the vote: the value of w that makes the observed order most likely, for
    the votes cast at each range of positions, over all given votes.  The interval is the
    2.5th to 97.5th percentile over ``resamples`` resamples of whole votes."""
    rng = np.random.default_rng(SEED)
    rows = []
    for lo, hi in blocks:
        yl, nl, y, which = [], [], [], []
        for j, v in enumerate(votes):
            yes = v["yes"].astype(int)
            done = np.concatenate([[0], np.cumsum(yes)[:-1]])
            pos = np.arange(len(yes))
            yes_left = yes.sum() - done
            no_left = (len(yes) - yes.sum()) - (pos - done)
            keep = (pos >= lo) & (pos < (hi if hi is not None else len(yes))) & (yes_left > 0) & (no_left > 0)
            yl.append(yes_left[keep]); nl.append(no_left[keep]); y.append(yes[keep]); which.append(np.full(keep.sum(), j))
        yl, nl, y = (np.concatenate(x).astype(float) for x in (yl, nl, y))
        which = np.concatenate(which)

        def estimate(weight):
            def negative(logw):
                p = np.exp(logw) * yl / (np.exp(logw) * yl + nl)
                return -(weight * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum()
            return float(math.exp(optimize.minimize_scalar(negative, bounds=(-3, 3), method="bounded").x))

        draws = [estimate(rng.multinomial(len(votes), np.full(len(votes), 1 / len(votes)))[which].astype(float))
                 for _ in range(resamples)]
        low, high = (float(x) for x in np.percentile(draws, [2.5, 97.5])) if resamples else (math.nan, math.nan)
        rows.append({"first_position": lo + 1, "last_position": hi if hi is not None else "", "votes_used": int(len(y)),
                     "eagerness_of_supporters": estimate(np.ones(len(y))), "low": low, "high": high})
    return rows


def load_real_votes(wiki_path: str, polkadot_path: str, thin: bool = True) -> dict:
    """{community: (votes, threshold)} as in ``frontier_fitted`` (thinned to a few
    community sizes, or whole)."""
    import frontier_fitted as ff
    sizes = ff.SIZES
    try:
        if not thin:
            ff.SIZES = tuple(range(sizes[0], 5000))
        return {"Wikipedia": (ff.load_wikipedia(wiki_path), 0.7), "Polkadot": (ff.load_polkadot(polkadot_path), 0.5)}
    finally:
        ff.SIZES = sizes


# --------------------------------------------------------------------------------------
# Many proposals
# --------------------------------------------------------------------------------------

def many_proposals(k: float = EXAMPLE, alpha: float = 0.10, reps: int = 10000, steering_reps: int = 1500) -> dict:
    """Twenty proposals in a community of 100 under the rule: exact costs, the same votes
    as a fixed quorum, steering policies, and how many are decided at each bar."""
    import attention as at
    t = table(k, alpha)
    rng = np.random.default_rng(SEED)
    out = {"rule": f"allowance {k}, level {1 - alpha:g}", "exact": at.exact_rule_cost(t)}
    for q in (0.3, 0.5):
        out[f"fixed quorum {q:g}, exact"] = at.exact_fixed_quorum(t, q)
        out[f"same votes as a {q:g} quorum, simulated"] = at.illustration(rng, t, q=q, reps=reps)
    out["steering"] = at.steering(rng, t, reps=steering_reps, budgets=(600, 1000))
    out["decided by level, 600 votes"] = fr.decided_by_level(C=credibility(k), alphas=(0.01, 0.05, 0.10, 0.20, 0.30),
                                                             reps=reps, table_of=fc.calibrated_table)
    hearing = fr.decided_against_hearing(t, 600, reps=reps, shares=np.array([0.0, 0.5, 1.0]))
    out["decided against a guaranteed hearing, 600 votes (share of the even level, decided, floor)"] = hearing.tolist()
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(wiki_path: str | None = None, polkadot_path: str | None = None) -> None:
    write_csv(summary(), OUT / "allowances.csv")
    if wiki_path and polkadot_path:
        rows = replay_thinnings(wiki_path, polkadot_path)
        write_csv(rows, OUT / "real_votes_by_thinning.csv")
        write_csv(average_over_thinnings(rows), OUT / "real_votes.csv")
        rows = []
        for name, (votes, tau) in load_real_votes(wiki_path, polkadot_path, thin=False).items():
            rows += [{"community": name, "votes": len(votes), **r} for r in eagerness_by_position(votes)]
        write_csv(rows, OUT / "eagerness_by_position.csv")
    result = many_proposals()
    (OUT / "many_proposals.txt").write_text("\n".join(f"{key}: {value}" for key, value in result.items()) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
