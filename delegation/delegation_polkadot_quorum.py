"""The quorum rule on Polkadot referenda, watched vote by vote, with and without delegation.

Usage:  python delegation_polkadot_quorum.py vote_calls.csv final_votes_sample.csv

Everything counts accounts (one account one vote), threshold one half, level 0.9, c = 10.
After every direct vote, in time order, the rule gives the credibility that the full
result is above one half; the vote is "called" the first time the credibility is at least
0.9 (accept) or at most 0.1 (reject). Reported: how many referenda are called before the
last direct vote, how early, and how often the call is on the wrong side.

Part A, real votes only (learned links). The members of a referendum are the accounts that
voted directly in it; the full result is their final head count. The rule without
delegation treats every member still to vote alike. The rule with learned links gives each
of them the prediction of the note, d_i + (1 - s_i) theta, with weights learned from
referenda that had ended before this one began (delegation_learned.replay's estimator),
multiplied by a strength rho; rho = 0 is the rule without delegation. The number of
members is the final number of direct voters, which a live rule would not know.

Part B, declared delegations (the 250 sampled referenda, which list the delegating
accounts). The members are the direct voters and the delegating accounts. Direct votes
arrive as they did. A delegating account never votes, so its own vote is not in the data:
it is simulated from the model, with probability gamma_true the delegate's final vote and
otherwise a draw at the direct voters' final aye share. gamma_true = 1 is Polkadot's own
rule (the delegate's vote counts in full). The rule is run with trust gamma_rule: 0 (no
delegation), fixed values, 1 (delegated votes counted as cast once the delegate votes),
and the value learned from earlier referenda only (agreement beyond chance between members
and their chosen delegates in referenda that ended before this one began, shrunk towards
zero by SHRINK cases). A delegate who has not voted yet makes their followers move
together; the rule adds the variance of that, theta (1 - theta) gamma m (2 + gamma (m - 1))
for a silent delegate with m followers (the note's proposition on shared delegates).

Not shown by either part: how accounts that never take part would vote.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import delegation as dg
import delegation_learned as dl
import delegation_polkadot as pk

LEVEL = 0.9
C = 10.0
POINTS = 100
SHRINK = 20.0
TRUTH_DRAWS = 400


LEVELS = (0.7, 0.8, 0.9, 0.95, 0.99)


def first_call(creds: np.ndarray, level: float = LEVEL) -> tuple[int, bool] | None:
    """Index (number of votes in) of the first call and whether it says accept."""
    hit = np.flatnonzero((creds >= level) | (creds <= 1 - level))
    if len(hit) == 0:
        return None
    return int(hit[0]) + 1, bool(creds[hit[0]] >= level)


def credibility_shifted(yes, no, population, d, s, shift) -> float:
    """As delegation.credibility_normal, with the uncovered part of member i predicted by
    theta + shift_i (the member's lean) and every probability kept in [0, 1]."""
    theta = dg._theta_grid(yes, no, population, C, POINTS)[:, None]
    P = np.clip(d[None, :] + (1 - s[None, :]) * (theta + shift[None, :]), 0.0, 1.0)
    mean, var = P.sum(axis=1), (P * (1 - P)).sum(axis=1)
    need = np.floor(0.5 * population - yes) + 1
    sd = np.sqrt(var)
    z = (need - 0.5 - mean) / np.where(sd > 0, sd, 1.0)
    tail = np.where(sd > 0, dg.stats.norm.sf(z), (mean >= need - 0.5).astype(float))
    return float(tail.mean())


def summarise(label: str, calls: list, sizes: np.ndarray, wrong_prob: list) -> None:
    called = np.array([c is not None for c in calls])
    frac = np.array([c[0] / n for c, n in zip(calls, sizes) if c is not None])
    wp = np.array([w for c, w in zip(calls, wrong_prob) if c is not None])
    print(f"  {label}: called {int(called.sum())} of {len(calls)}; direct votes in at the call: mean share {frac.mean():.3f}, "
          f"median {np.median(frac):.3f}; wrong calls {wp.sum():.1f} ({wp.mean():.3f} of calls)")


def part_a(els: list[dict], n_active: int, rhos=(0.0, 0.5, 1.0), lam=dl.LAMBDA, m=dl.M) -> None:
    num = np.zeros((n_active, n_active), dtype=np.float32)
    den = np.zeros((n_active, n_active), dtype=np.float32)
    lean_sum, lean_n = np.zeros(n_active), np.zeros(n_active)
    pending: list[dict] = []
    names = ["exact rule, no delegation"] + [f"links x {r}" for r in rhos] + ["lean only", "links x 1.0 with lean"]
    calls = {k: [] for k in names}
    wrong = {k: [] for k in names}
    paths = {k: [] for k in names}
    sizes = []
    for e in els:
        still = []
        for p in pending:
            if p["end"] < e["start"]:
                a = p["idx"] >= 0
                ids, y = p["idx"][a], p["yes"][a]
                pi = p["yes"].mean()
                agree = (y[:, None] == y[None, :]).astype(np.float32)
                chance = np.where(y == 1, pi, 1 - pi).astype(np.float32)[None, :]
                num[np.ix_(ids, ids)] += agree - chance
                den[np.ix_(ids, ids)] += 1 - chance
                lean_sum[ids] += y - pi
                lean_n[ids] += 1
            else:
                still.append(p)
        pending = still + [e]
        if not e["start"].year >= pk.TEST_FROM:
            continue
        x, idx = e["yes"], e["idx"]
        n = len(x)
        truth = x.sum() > 0.5 * n
        has = idx >= 0
        K = np.zeros((n, n))
        K[np.ix_(has, has)] = np.maximum(num[np.ix_(idx[has], idx[has])], 0) / (den[np.ix_(idx[has], idx[has])] + lam)
        lean = np.zeros(n)
        lean[has] = lean_sum[idx[has]] / (lean_n[idx[has]] + dl.LEAN_PRIOR)
        sizes.append(n)
        creds = {k: np.full(n - 1, np.nan) for k in names}
        w, wy = np.zeros(n), np.zeros(n)
        Y = 0.0
        for k in range(1, n):                      # k votes are in, members k.. are still to vote
            j = k - 1
            Y += x[j]
            w += K[:, j]
            wy += K[:, j] * x[j]
            creds["exact rule, no delegation"][j] = dg.rule_credibility(Y, k - Y, n, C)
            for r in rhos:
                d = r * wy[k:] / (r * w[k:] + m)
                s = r * w[k:] / (r * w[k:] + m)
                creds[f"links x {r}"][j] = dg.credibility_normal(Y, k - Y, n, d, s, C, points=POINTS)
            d = wy[k:] / (w[k:] + m)
            s = w[k:] / (w[k:] + m)
            creds["links x 1.0 with lean"][j] = credibility_shifted(Y, k - Y, n, d, s, lean[k:])
            zero = np.zeros(n - k)
            creds["lean only"][j] = credibility_shifted(Y, k - Y, n, zero, zero, lean[k:])
        for name in names:
            c = first_call(creds[name])
            calls[name].append(c)
            wrong[name].append(0.0 if c is None else float(c[1] != truth))
            paths[name].append((creds[name], truth))
    sizes = np.array(sizes)
    print(f"== A. real votes, learned links: {len(sizes)} referenda from {pk.TEST_FROM}, members = final direct voters "
          f"(median {np.median(sizes):.0f}) ==")
    for name in names:
        summarise(name, calls[name], sizes, wrong[name])
    base, best = calls["links x 0.0"], calls["links x 1.0"]
    both = [(a[0] / n, b[0] / n) for a, b, n in zip(base, best, sizes) if a is not None and b is not None]
    diff = np.array([b - a for a, b in both])
    print(f"  referenda called by both 'links x 0.0' and 'links x 1.0': {len(both)}; share of direct votes at the call changes by "
          f"{diff.mean():+.3f} on average; earlier with links in {int((diff < 0).sum())}, later in {int((diff > 0).sum())}")
    print("  other levels (mean share of direct votes in at the call, wrong calls as a share of calls):")
    for name in names[1:]:
        parts = []
        for level in LEVELS:
            cs = [(first_call(cr, level), tr) for cr, tr in paths[name]]
            frac = np.mean([c[0] / n for (c, _), n in zip(cs, sizes) if c is not None])
            wr = np.mean([c[1] != tr for c, tr in cs if c is not None])
            parts.append(f"{level}: {frac:.3f}, {wr:.3f}")
        print(f"    {name}: " + "; ".join(parts))


def learned_trust(cases: pd.DataFrame, ends: pd.Series, start: pd.Timestamp) -> float:
    past = cases[ends.reindex(cases.referendum).to_numpy() < start]
    return float(max(0.0, (past.agree - past.q).sum()) / ((1 - past.q).sum() + SHRINK))


SHIFTS = (-0.1, 0.1)      # delegating members less or more supportive than direct voters, at true trust 0.35


def part_b(v: pd.DataFrame, sample: pd.DataFrame, cases: pd.DataFrame, rng,
           rule_trusts=(0.0, 0.2, 0.35, 0.5, 1.0), true_trusts=(0.13, 0.35, 1.0)) -> None:
    rng_shift = np.random.default_rng(20261226)
    shifted = {k: {sh: [] for sh in SHIFTS} for k in
               [f"rule trust {g}" for g in rule_trusts] + ["rule trust learned from earlier referenda"]}
    ends = v.groupby("referendum").t.max()
    names = [f"rule trust {g}" for g in rule_trusts] + ["rule trust learned from earlier referenda"]
    calls = {k: [] for k in names}
    wrong = {k: {g: [] for g in true_trusts} for k in names}
    paths = {k: [] for k in names}
    sizes, n_deleg, learned, dropped = [], [], [], 0
    for ref, d in v[v.referendum.isin(sample.referendum.unique())].groupby("referendum", sort=True):
        if len(d) < dl.MIN_SIZE:
            continue
        acc, x = d.account.to_numpy(), d.yes.to_numpy()
        pos = {a: k for k, a in enumerate(acc)}                 # arrival position of each direct voter
        fol = sample[(sample.referendum == ref) & (sample.is_delegating == 1)]
        tgt = np.array([pos.get(t, -1) for t in fol.delegate])
        dropped += int((tgt < 0).sum())
        tgt = tgt[tgt >= 0]
        n, F = len(x), len(tgt)
        N = n + F
        m = np.bincount(tgt, minlength=n).astype(float)        # followers of each direct voter
        pi = x.mean()
        g_learned = learned_trust(cases, ends, d.t.iloc[0])
        learned.append(g_learned)
        sizes.append(n)
        n_deleg.append(F)
        # simulated own votes of the delegating accounts, for each true trust
        truth = {}
        for gt in true_trusts:
            copy = rng.random((TRUTH_DRAWS, F)) < gt
            own = np.where(copy, x[tgt][None, :], rng.random((TRUTH_DRAWS, F)) < pi)
            truth[gt] = (x.sum() + own.sum(axis=1)) > 0.5 * N
        truth_shift = {}
        for sh in SHIFTS:                                        # delegating members not typical of direct voters
            copy = rng_shift.random((TRUTH_DRAWS, F)) < 0.35
            own = np.where(copy, x[tgt][None, :], rng_shift.random((TRUTH_DRAWS, F)) < np.clip(pi + sh, 0, 1))
            truth_shift[sh] = (x.sum() + own.sum(axis=1)) > 0.5 * N
        for name, g in list(zip(names, rule_trusts)) + [(names[-1], g_learned)]:
            creds = np.full(n, np.nan)
            Y = 0.0
            yes_f = no_f = 0.0                                   # followers of delegates who voted yes / no
            for k in range(1, n + 1):
                j = k - 1
                Y += x[j]
                yes_f += m[j] * x[j]
                no_f += m[j] * (1 - x[j])
                silent = m[k:]
                silent = silent[silent > 0]
                if g == 0.0:
                    creds[j] = dg.rule_credibility(Y, k - Y, N, C)
                    continue
                # outstanding: direct voters still to come and followers of silent delegates (common belief),
                # followers of delegates who voted (gamma times the delegate's vote, the rest common belief)
                d_vec = np.concatenate([np.zeros(n - k + int(silent.sum())), np.full(int(yes_f), g), np.zeros(int(no_f))])
                s_vec = np.concatenate([np.zeros(n - k + int(silent.sum())), np.full(int(yes_f + no_f), g)])
                extra = float((g * silent * (2 + g * (silent - 1))).sum())
                creds[j] = dg.credibility_normal(Y, k - Y, N, d_vec, s_vec, C, points=POINTS,
                                                 extra_variance=lambda th: extra * th * (1 - th))
            c = first_call(creds)
            calls[name].append(c)
            paths[name].append((creds, truth))
            for sh in SHIFTS:
                shifted[name][sh].append(np.nan if c is None else float((truth_shift[sh] != c[1]).mean()))
            for gt in true_trusts:
                wrong[name][gt].append(0.0 if c is None else float((truth[gt] != c[1]).mean()))
    sizes, n_deleg = np.array(sizes), np.array(n_deleg)
    print(f"== B. declared delegations: {len(sizes)} sampled referenda; direct voters median {np.median(sizes):.0f}, delegating "
          f"accounts median {np.median(n_deleg):.0f} ({n_deleg.sum() / (n_deleg.sum() + sizes.sum()):.3f} of members); "
          f"delegating accounts left out because their delegate has no timed vote: {dropped} ==")
    print(f"  trust learned from earlier referenda: median {np.median(learned):.3f}, range {min(learned):.3f} to {max(learned):.3f}")
    for name in names:
        called = np.array([c is not None for c in calls[name]])
        frac = np.array([c[0] / n for c, n in zip(calls[name], sizes) if c is not None])
        parts = []
        for gt in true_trusts:
            wp = np.array(wrong[name][gt])[called]
            parts.append(f"true trust {gt}: {wp.sum():.1f} ({wp.mean():.3f})")
        print(f"  {name}: called {int(called.sum())} of {len(called)}; direct votes in at the call: mean share {frac.mean():.3f}, "
              f"median {np.median(frac):.3f}; wrong calls, " + "; ".join(parts))

    print("  wrong calls under the model with true trust 0.35 when the delegating members' own draws are at the direct voters' "
          "final share shifted by " + " or ".join(f"{sh:+.1f}" for sh in SHIFTS) + ":")
    for name in names:
        print(f"    {name}: " + "; ".join(f"shift {sh:+.1f}: {np.nansum(shifted[name][sh]):.1f} ({np.nanmean(shifted[name][sh]):.3f})"
                                           for sh in SHIFTS))
    mid = true_trusts[1]
    print(f"  other levels (referenda called, mean share of direct votes in at the call, wrong calls as a share of calls if the true trust is {mid}):")
    for name in names:
        parts = []
        for level in LEVELS:
            cs = [(first_call(cr, level), tr[mid]) for cr, tr in paths[name]]
            frac = np.mean([c[0] / n for (c, _), n in zip(cs, sizes) if c is not None])
            wr = np.mean([float((tr != c[1]).mean()) for c, tr in cs if c is not None])
            parts.append(f"{level}: {sum(c is not None for c, _ in cs)}, {frac:.3f}, {wr:.3f}")
        print(f"    {name}: " + "; ".join(parts))


def check_silent_variance(rng, runs=200000) -> None:
    """The variance used for a silent delegate with m followers, against simulation."""
    theta, g, m = 0.4, 0.35, 12
    xj = rng.random(runs) < theta
    copy = rng.random((runs, m)) < g
    fol = np.where(copy, xj[:, None], rng.random((runs, m)) < theta)
    total = xj + fol.sum(axis=1)
    formula = theta * (1 - theta) * ((1 + m) + g * m * (2 + g * (m - 1)))
    print(f"check, silent delegate with {m} followers, trust {g}: variance {formula:.3f} by the formula, {total.var():.3f} simulated")


if __name__ == "__main__":
    calls_path, sample_path = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(20261225)
    dl.TEST_FROM = pk.TEST_FROM
    check_silent_variance(rng)
    v = pk.load_calls(calls_path)
    sample = pd.read_csv(sample_path)
    links = sample[sample.is_delegating == 1][["account", "delegate"]].drop_duplicates()
    cases = pk.trust_cases(v, links)
    els, n_active = pk.elections(v)
    part_a(els, n_active)
    part_b(v, sample, cases, rng)
