"""Can a community calibrate the whole-vote rule from its own past votes?

The claim under test: the frontier is defined by a community's belief about its silent
members, and a community can read that belief off its own past votes (how its votes
usually end, how different early voters are from late ones), with no separate minimum.

The fitted rule (fixed before the test was run)
-----------------------------------------------
Every vote counts in full. The belief has two parts, both fitted by maximum likelihood to
past votes and to nothing else:
  split      each member is in favour with a probability drawn from Beta(a, b), fitted to
             the final counts of past votes (two numbers: the usual share in favour and
             how much it varies from vote to vote);
  eagerness  each supporter is w times as likely as each opponent to cast the next vote,
             log w drawn from Normal(mu, sigma), fitted to the order of past votes (two
             numbers: which side tends to come early, and how much that varies).
The credibility is P(pass | tally) under that belief, exact; the rule stops at a bar.
A simpler variant with mu = 0 (one number for eagerness) is reported beside it.

Criteria (fixed before the test was run; all on votes not used for fitting)
---------------------------------------------------------------------------
The past votes of each community are ordered by date; the earlier half is used for
fitting and the later half for testing.
C1 calibration   At the 90% and 99% bars, in both communities, the wrong calls made lie
                 within two standard deviations of the number the rule stated.
C2 frontier      At 5%, 2% and 1% wrong calls made, the fitted rule uses at most 2 votes
                 in 100 more than the best of: the same rule fitted in hindsight to the
                 test votes themselves, whole votes with a fixed allowance of 2 or 4, and
                 the current rule.
C3 early group   For a belief fitted to a community whose votes are usually close (nine
                 final results in ten within 10 points of the threshold, Beta(34, 34),
                 simple majority, random order), at the 90% bar and at 100 and at 400
                 members: (i) ten unanimous first votes do not settle a proposal, and
                 (ii) a bloc of ten voting first raises the wrong calls by at most 2
                 points. The same numbers are reported for the Wikipedia and Polkadot
                 fits and for larger blocs, without a criterion, because whether those
                 communities' votes are "usually close" is itself an outcome.
"Holds" means C1, C2 and C3 all pass. Known in advance from earlier runs and said here so
that C3 is not read as a blind test: with a symmetric Beta(s, s) and an allowance of 2 the
number of unanimous votes that settles a proposal was 3, 5, 8, 12 for s = 1, 3, 10, 30.

Second recipe: one number set by a backtest (added 26 Dec 2026, 01:25 UTC)
---------------------------------------------------------------------------
Added after the first recipe had failed C1 on Wikipedia and before any Polkadot vote had
been replayed. So it is a blind test on Polkadot only; on Wikipedia the testing half had
already been seen with allowances of 2 and 4, and its result there is exploratory.
  backtested allowance   whole votes, every number in favour equally likely, log w spread
                         evenly on [-log k, log k]; k is the value in ALLOWANCES for which,
                         on the fitting half, the wrong calls made are closest to the wrong
                         calls stated at the 90% and 99% bars together (least z90^2 + z99^2,
                         z = (made - stated) / sd).
  the same with the fitted split Beta(a, b) in place of "equally likely".
  backtested weight      the current rule, its constant c chosen from CS the same way.
Criteria: C1 and C2 as above, for the backtested allowance, on the testing half; in C2 the
hindsight rival is the allowance backtested on the testing half itself.

Data
----
Wikipedia requests for adminship (SNAP wiki-RfA): support and oppose votes with a
timestamp, in order; candidacies with at least 30 such votes; passes if more than 70% of
those who voted are in favour. Polkadot OpenGov (Subsquare): accounts that cast a standard
vote, ordered by their first vote, direction of their last vote; referenda with at least
30 such accounts; passes if more than half of the accounts are in favour. Neither has a
fixed electorate, so the community of a vote is those who voted in it, and a wrong call is
one that the final count overturns. Each vote is thinned at random (order kept) to the
largest size in SIZES that it reaches, so that only a few community sizes are computed.

Usage:  python frontier_fitted.py wiki-RfA.txt.gz polkadot_calls.pkl
"""
from __future__ import annotations

import gzip
import math
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import optimize, stats

import frontier as fr
import frontier_calibrated as fc

OUT = Path(__file__).resolve().parent.parent / "paper" / "tables" / "frontier"
SIZES = (30, 40, 50, 60, 80, 100, 125, 150, 200, 250)
LOGW = np.log(16.0) * np.linspace(-1, 1, 33)          # grid of log eagerness; step = log(2)/4
BARS = (0.1, 0.01)
LEVELS = (0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0003, 0.0001)
TARGETS = (0.05, 0.02, 0.01)
ALLOWANCES = tuple(float(k) for k in np.exp(LOGW[16:]))     # 1 to 16 in steps of 2 ** 0.25
CS = (2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0)
SEED = 20261226


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def _thin(yes: np.ndarray, rng) -> np.ndarray:
    size = max(s for s in SIZES if s <= len(yes))
    keep = np.sort(rng.choice(len(yes), size=size, replace=False))
    return yes[keep]


def load_wikipedia(path: str, full_term: bool = False) -> list[dict]:
    """Candidacies as dict(start, yes): votes in favour or against in order of arrival.
    ``full_term`` keeps only candidacies whose last vote came 6 to 10 days after the first,
    and their votes of the first 7 days (the selection of the arrivals section)."""
    events, cur = {}, {}

    def flush():
        if not cur or cur.get("VOT") not in ("1", "-1"):
            return
        t = None
        for fmt in ("%H:%M, %d %B %Y", "%H:%M, %d %b %Y"):
            try:
                t = datetime.strptime(cur.get("DAT", "").strip(), fmt)
                break
            except ValueError:
                pass
        key = (cur.get("TGT"), cur.get("YEA"), cur.get("RES"))
        events.setdefault(key, []).append((t, cur["VOT"] == "1"))

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                flush()
                cur = {}
                continue
            k, _, v = line.partition(":")
            if k in ("TGT", "VOT", "RES", "YEA", "DAT"):
                cur[k] = v
    flush()
    rng = np.random.default_rng(SEED)
    out = []
    for key in sorted(events, key=str):
        timed = sorted((v for v in events[key] if v[0] is not None), key=lambda v: v[0])
        if len(timed) < 0.95 * len(events[key]):
            continue
        if full_term:
            days = [(v[0] - timed[0][0]).total_seconds() / 86400 for v in timed]
            if not 6.0 <= days[-1] <= 10.0:
                continue
            timed = [v for v, d in zip(timed, days) if d <= 7.0]
        if len(timed) < SIZES[0]:
            continue
        out.append(dict(start=timed[0][0].timestamp(), yes=_thin(np.array([v[1] for v in timed]), rng)))
    return sorted(out, key=lambda e: e["start"])


def load_polkadot(path: str) -> list[dict]:
    """Referenda as dict(start, yes): accounts in order of their first vote, with the
    direction of their last vote."""
    dot = pickle.load(open(path, "rb"))
    rng = np.random.default_rng(SEED)
    out = []
    for i in sorted(dot):
        first, last = {}, {}
        for c in sorted(dot[i]["calls"], key=lambda c: c["t"]):
            first.setdefault(c["voter"], c["t"])
            last[c["voter"]] = c
        voters = [v for v in first if last[v]["std"] and last[v]["aye"] is not None]
        if len(voters) < SIZES[0]:
            continue
        voters.sort(key=lambda v: first[v])
        out.append(dict(start=dot[i]["t0"], yes=_thin(np.array([bool(last[v]["aye"]) for v in voters]), rng)))
    return sorted(out, key=lambda e: e["start"])


# --------------------------------------------------------------------------------------
# Fitting the belief to past votes
# --------------------------------------------------------------------------------------

def fit_split(votes: list[dict]) -> tuple[float, float]:
    """Beta(a, b) for a member's probability of being in favour, by maximum likelihood on
    the final counts."""
    Y = np.array([v["yes"].sum() for v in votes])
    N = np.array([len(v["yes"]) for v in votes])

    def nll(p):
        a, b = np.exp(p)
        return -stats.betabinom.logpmf(Y, N, a, b).sum()

    res = optimize.minimize(nll, np.zeros(2), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6))
    a, b = np.exp(res.x)
    return float(a), float(b)


def order_loglik(yes: np.ndarray) -> np.ndarray:
    """Log likelihood of the order of one complete vote at each log eagerness in LOGW:
    each remaining supporter is e^beta times as likely as each remaining opponent to cast
    the next vote."""
    yes = np.asarray(yes).astype(float)
    Y = yes.sum()
    yes_left = Y - np.concatenate([[0], np.cumsum(yes)[:-1]])
    no_left = (len(yes) - Y) - np.concatenate([[0], np.cumsum(1 - yes)[:-1]])
    return LOGW * Y - np.log(np.exp(LOGW)[:, None] * yes_left + no_left).sum(1)


def normal_weights(mu: float, sigma: float) -> np.ndarray:
    """Normal(mu, sigma) for log eagerness, on the grid LOGW (sigma = 0: nearest value)."""
    if sigma < 1e-6:
        w = np.zeros(len(LOGW))
        w[np.argmin(np.abs(LOGW - mu))] = 1.0
        return w
    w = stats.norm.pdf(LOGW, mu, sigma)
    return w / w.sum()


def uniform_weights(k: float) -> np.ndarray:
    """Log eagerness spread evenly on [-log k, log k], on the grid LOGW."""
    w = (np.abs(LOGW) <= np.log(k) + 1e-9).astype(float)
    return w / w.sum()


def fit_eagerness(votes: list[dict], centred: bool = False) -> tuple[float, float]:
    """(mu, sigma) of log eagerness by marginal maximum likelihood on the order of past
    votes; ``centred`` holds mu at 0."""
    L = np.array([order_loglik(v["yes"]) for v in votes])
    L = L - L.max(1, keepdims=True)

    def nll(p):
        mu, sigma = (0.0, math.exp(p[0])) if centred else (p[0], math.exp(p[1]))
        return -np.log(np.exp(L) @ normal_weights(mu, sigma) + 1e-300).sum()

    starts = [[-1.0], [-2.5]] if centred else [[0.0, -1.0], [0.3, -2.0], [-0.3, -2.0]]
    best = min((optimize.minimize(nll, s, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6))
                for s in starts), key=lambda r: r.fun)
    return (0.0, float(math.exp(best.x[0]))) if centred else (float(best.x[0]), float(math.exp(best.x[1])))


# --------------------------------------------------------------------------------------
# Credibilities for several beliefs at once
# --------------------------------------------------------------------------------------

def beta_prior(N: int, a: float, b: float) -> np.ndarray:
    return stats.betabinom.pmf(np.arange(N + 1), N, a, b)


def credibilities(N: int, beliefs: dict, tau: float) -> dict:
    """{name: C[Y, Z]} for beliefs {name: (weights over LOGW, prior over members in
    favour)}, with one pass over the tallies."""
    passes = np.arange(N + 1) > tau * N + fr.EPS
    used = np.nonzero(sum(np.asarray(w) > 0 for w, _ in beliefs.values()))[0]
    out = {name: np.full((N + 1, N + 1), np.nan) for name in beliefs}
    for n, like in fc._walk(np.zeros((N + 1, N + 1), dtype=int), np.exp(LOGW[used])):
        y = np.arange(n + 1)
        for name, (w, prior) in beliefs.items():
            joint = np.tensordot(np.asarray(w)[used], like, axes=1) * prior[:, None]
            total = joint.sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[name][y, n - y] = np.where(total > 0, joint[passes].sum(0) / total, np.nan)
    y = np.arange(N + 1)
    for C in out.values():
        C[y, N - y] = passes.astype(float)
    return out


# --------------------------------------------------------------------------------------
# Replaying real votes
# --------------------------------------------------------------------------------------

def replay(votes: list[dict], tables: dict, tau: float, levels=LEVELS) -> dict:
    """{rule: rows [level, calls, share of votes used, stated wrong, made wrong, sd of the
    stated count]} over the given votes; tables[N][rule] is the credibility."""
    out = {}
    for rule in next(iter(tables.values())):
        rows = []
        for a in levels:
            calls = stated = made = var = used = 0.0
            for v in votes:
                yes = v["yes"].astype(int)
                N = len(yes)
                final = yes.sum() > tau * N + fr.EPS
                cy = np.cumsum(yes)[:-1]
                cz = np.arange(1, N) - cy
                c = tables[N][rule][cy, cz]
                hit = np.nonzero((c >= 1 - a) | (c <= a))[0]
                if len(hit) == 0:
                    used += 1.0
                    continue
                i = hit[0]
                accept = c[i] >= 1 - a
                risk = 1 - c[i] if accept else c[i]
                calls += 1
                stated += risk
                var += risk * (1 - risk)
                made += float(accept != final)
                used += (i + 1) / N
            rows.append((a, calls, used / len(votes), stated, made, math.sqrt(var)))
        out[rule] = np.array(rows)
    return out


def share_at(rows: np.ndarray, target: float, n: int) -> float:
    """Share of votes used at a given rate of wrong calls made, by a straight line
    between neighbouring levels (nan if the rule never gets that low or that high)."""
    err, used = rows[:, 4] / n, rows[:, 2]
    order = np.argsort(used)
    err, used = np.minimum.accumulate(err[order]), used[order]     # more votes never counted as worse
    if target > err[0] or target < err[-1]:
        return float("nan")
    return float(np.interp(-target, -err, used))


# --------------------------------------------------------------------------------------
# A small early group
# --------------------------------------------------------------------------------------

def unanimous(C: np.ndarray, alpha: float, accept: bool = True):
    """Number of unanimous first votes (in favour, or against) that settles a proposal."""
    N = C.shape[0] - 1
    for n in range(1, N + 1):
        c = C[n, 0] if accept else C[0, n]
        if (accept and c >= 1 - alpha) or (not accept and c <= alpha):
            return n
    return None


def bloc(C: np.ndarray, alpha: float, B: int, prior_rest, tau: float) -> tuple[float, float]:
    """(P(wrong call), mean votes) when a bloc of B members votes in favour first and the
    other N - B members, whose number in favour has the given distribution, follow in
    random order."""
    N = C.shape[0] - 1
    table = fc.calibrated_table(C, alpha, tau)
    R = N - B
    Mp = np.arange(R + 1)
    pr = np.asarray(prior_rest)
    passes = (B + Mp) > tau * N + fr.EPS
    for n in range(1, B + 1):
        if table[n, 0] == fr.ACCEPT:
            return float(pr[~passes].sum()), float(n)
        if table[n, 0] == fr.REJECT:
            return float(pr[passes].sum()), float(n)
    reach = np.zeros((R + 1, 1))
    reach[:, 0] = 1.0
    wrong = votes = 0.0
    for n in range(R):
        y = np.arange(n + 1)
        call = table[B + y, n - y]
        stop = reach * (call != fr.WAIT)
        votes += (B + n) * (stop.sum(1) * pr).sum()
        wrong += ((stop[:, call == fr.ACCEPT].sum(1) * ~passes + stop[:, call == fr.REJECT].sum(1) * passes) * pr).sum()
        cont = reach * (call == fr.WAIT)
        yes_left = np.clip(Mp[:, None] - y[None, :], 0, None)
        no_left = np.clip(R - Mp[:, None] - (n - y[None, :]), 0, None)
        left = yes_left + no_left
        p_yes = np.where(left > 0, yes_left / np.where(left > 0, left, 1), 0.0)
        new = np.zeros((R + 1, n + 2))
        new[:, 1:] += cont * p_yes
        new[:, :-1] += cont * (1 - p_yes)
        reach = new
    votes += N * (reach.sum(1) * pr).sum()
    return float(wrong), float(votes)


def first_votes_record(votes: list[dict], n: int, tau: float) -> tuple[int, int]:
    """(votes whose first n votes were all in favour, how many of those failed)."""
    hit = [v for v in votes if len(v["yes"]) > n and v["yes"][:n].all()]
    return len(hit), sum(not (v["yes"].sum() > tau * len(v["yes"]) + fr.EPS) for v in hit)


# --------------------------------------------------------------------------------------
# The test
# --------------------------------------------------------------------------------------

def describe(votes: list[dict], tau: float) -> str:
    share = np.array([v["yes"].mean() for v in votes])
    return (f"{len(votes)} votes, {int((share > tau).sum())} pass, median size {int(np.median([len(v['yes']) for v in votes]))}, "
            f"median share in favour {100 * np.median(share):.0f}%, within 10 points of the threshold "
            f"{100 * np.mean(np.abs(share - tau) <= 0.10):.0f}%")


def beliefs_for(N: int, fits: dict) -> dict:
    """The beliefs compared, for a community of N."""
    uni = np.full(N + 1, 1 / (N + 1))
    out = {"whole votes, allowance 2": (uniform_weights(2), uni), "whole votes, allowance 4": (uniform_weights(4), uni)}
    for name, (a, b, mu, sigma) in fits.items():
        out[name] = (normal_weights(mu, sigma), beta_prior(N, a, b))
    return out


def run_community(name: str, votes: list[dict], tau: float, pr) -> dict:
    half = len(votes) // 2
    train, test = votes[:half], votes[half:]
    pr("=" * 100)
    pr(f"{name}: threshold {100 * tau:.0f}%")
    pr(f"  fitting half: {describe(train, tau)}")
    pr(f"  testing half: {describe(test, tau)}")
    fits = {}
    for label, part in (("fitted", train), ("hindsight", test)):
        a, b = fit_split(part)
        mu, sigma = fit_eagerness(part)
        _, sigma0 = fit_eagerness(part, centred=True)
        fits[label] = (a, b, mu, sigma)
        fits[label + ", no direction"] = (a, b, 0.0, sigma0)
        fits[label + " split only"] = (a, b, 0.0, 0.0)
        pr(f"  {label}: split Beta({a:.2f}, {b:.2f}) (mean {100 * a / (a + b):.0f}% in favour, sd "
           f"{100 * math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1))):.0f} points); eagerness of supporters: typical "
           f"{math.exp(mu):.2f}x, spread sigma {sigma:.2f} (95% between {math.exp(mu - 1.96 * sigma):.2f}x and "
           f"{math.exp(mu + 1.96 * sigma):.2f}x); without direction sigma {sigma0:.2f}")
    sizes = sorted({len(v["yes"]) for v in test})
    tables = {}
    for N in sizes:
        tables[N] = credibilities(N, beliefs_for(N, fits), tau)
        tables[N]["current rule"] = fr.credibility(N, 10.0, tau)
    res = replay(test, tables, tau)
    n = len(test)
    pr(f"  on the {n} testing votes. rule: at each bar, calls, share of votes used, wrong calls stated, made, sd, z")
    verdict = {}
    for rule, rows in res.items():
        cells = []
        for bar in BARS:
            r = rows[np.argmin(np.abs(rows[:, 0] - bar))]
            z = (r[4] - r[3]) / r[5] if r[5] > 0 else float("nan")
            cells.append(f"{int(100 * (1 - bar))}%: calls {int(r[1])}, used {100 * r[2]:.1f}%, stated {r[3]:.1f}, made {int(r[4])}, sd {r[5]:.1f}, z {z:+.1f}")
            verdict[(rule, bar)] = z
        pr(f"    {rule:28s} " + " | ".join(cells))
    pr("  share of votes used (%) at equal wrong calls made:   " + "".join(f"{100 * t:>8.0f}%" for t in TARGETS))
    shares = {}
    for rule, rows in res.items():
        shares[rule] = [share_at(rows, t, n) for t in TARGETS]
        pr(f"    {rule:28s}                        " + "".join(f"{100 * s:>9.1f}" for s in shares[rule]))
    c1 = all(abs(verdict[("fitted", bar)]) <= 2 for bar in BARS)
    rivals = ("hindsight", "whole votes, allowance 2", "whole votes, allowance 4", "current rule")
    gaps = [shares["fitted"][j] - np.nanmin([shares[r][j] for r in rivals]) for j in range(len(TARGETS))]
    c2 = all(g <= 0.02 for g in gaps)
    pr(f"  C1 calibration (fitted rule, both bars within 2 sd): {'PASS' if c1 else 'FAIL'}")
    pr(f"  C2 frontier (gap to the best rival, votes in 100: " + ", ".join(f"{100 * g:+.1f}" for g in gaps) + f"): {'PASS' if c2 else 'FAIL'}")
    a, b, mu, sigma = fits["fitted"]
    for rule in ("fitted", "whole votes, allowance 2", "current rule"):
        k90 = {N: unanimous(tables[N][rule], 0.1) for N in (100,) if N in tables}
        for N, k in k90.items():
            if k:
                hit, failed = first_votes_record(test, k, tau)
                pr(f"  record: {rule} accepts after {k} unanimous first votes (community of {N}); testing votes whose first {k} "
                   f"votes were all in favour: {hit}, of which failed {failed}")
    return dict(fits=fits, c1=c1, c2=c2, res=res, shares=shares, n=n)


def _mismatch(rows: np.ndarray) -> float:
    total = 0.0
    for bar in BARS:
        r = rows[np.argmin(np.abs(rows[:, 0] - bar))]
        total += ((r[4] - r[3]) / r[5]) ** 2 if r[5] > 0 else 0.0
    return total


def _bar_line(rows: np.ndarray) -> tuple[str, list]:
    cells, zs = [], []
    for bar in BARS:
        r = rows[np.argmin(np.abs(rows[:, 0] - bar))]
        z = (r[4] - r[3]) / r[5] if r[5] > 0 else float("nan")
        zs.append(z)
        cells.append(f"{int(100 * (1 - bar))}%: calls {int(r[1])}, used {100 * r[2]:.1f}%, stated {r[3]:.1f}, made {int(r[4])}, sd {r[5]:.1f}, z {z:+.1f}")
    return " | ".join(cells), zs


def backtest_tables(votes: list[dict], tau: float, split=None) -> dict:
    """tables[N][rule] for every allowance in ALLOWANCES (uniform split, and the given
    Beta split if any) and every constant in CS of the current rule."""
    tables = {}
    for N in sorted({len(v["yes"]) for v in votes}):
        beliefs = {f"allowance {k:.2f}": (uniform_weights(k), np.full(N + 1, 1 / (N + 1))) for k in ALLOWANCES}
        if split is not None:
            beliefs.update({f"fitted split, allowance {k:.2f}": (uniform_weights(k), beta_prior(N, *split)) for k in ALLOWANCES})
        tables[N] = credibilities(N, beliefs, tau)
        for c in CS:
            tables[N][f"current rule, c = {c:g}"] = fr.credibility(N, c, tau)
    return tables


def run_backtest(name: str, votes: list[dict], tau: float, pr) -> dict:
    half = len(votes) // 2
    train, test = votes[:half], votes[half:]
    split = fit_split(train)
    pr("=" * 100)
    pr(f"{name}: second recipe, one number set by a backtest on the fitting half")
    res_train = replay(train, backtest_tables(train, tau, split), tau, levels=BARS)
    res_test = replay(test, backtest_tables(test, tau, split), tau)
    families = {"backtested allowance": "allowance ", "fitted split, backtested allowance": "fitted split, allowance ",
                "backtested weight": "current rule, c = "}
    chosen, hind = {}, {}
    for fam, prefix in families.items():
        names = [r for r in res_train if r.startswith(prefix)]
        chosen[fam] = min(names, key=lambda r: _mismatch(res_train[r]))
        hind[fam] = min(names, key=lambda r: _mismatch(res_test[r]))
        pr(f"  {fam}: chosen on the fitting half: {chosen[fam]} (there: {_bar_line(res_train[chosen[fam]])[0]}); "
           f"in hindsight on the testing half: {hind[fam]}")
    n = len(test)
    pr(f"  on the {n} testing votes")
    shown = {fam: chosen[fam] for fam in families}
    shown.update({f"{fam}, hindsight": hind[fam] for fam in families})
    shown.update({"whole votes, allowance 2": "allowance 2.00", "whole votes, allowance 4": "allowance 4.00",
                  "current rule": "current rule, c = 10"})
    zs, shares = {}, {}
    for label, rule in shown.items():
        line, zs[label] = _bar_line(res_test[rule])
        shares[label] = [share_at(res_test[rule], t, n) for t in TARGETS]
        pr(f"    {label:46s} {line}")
    pr("  share of votes used (%) at equal wrong calls made:                 " + "".join(f"{100 * t:>8.0f}%" for t in TARGETS))
    for label in shown:
        pr(f"    {label:46s}                    " + "".join(f"{100 * s:>9.1f}" for s in shares[label]))
    c1 = all(abs(z) <= 2 for z in zs["backtested allowance"])
    rivals = ("backtested allowance, hindsight", "whole votes, allowance 2", "whole votes, allowance 4", "current rule")
    gaps = [shares["backtested allowance"][j] - np.nanmin([shares[r][j] for r in rivals]) for j in range(len(TARGETS))]
    c2 = all(g <= 0.02 for g in gaps)
    pr(f"  C1 calibration (backtested allowance, both bars within 2 sd): {'PASS' if c1 else 'FAIL'}")
    pr("  C2 frontier (gap to the best rival, votes in 100: " + ", ".join(f"{100 * g:+.1f}" for g in gaps) + f"): {'PASS' if c2 else 'FAIL'}")
    k = float(chosen["backtested allowance"].split()[-1])
    for N in (100, 400):
        C = credibilities(N, {"x": (uniform_weights(k), np.full(N + 1, 1 / (N + 1)))}, tau)["x"]
        line = f"  unanimous first votes that settle (in favour / against), allowance {k:.2f}, community of {N}:"
        for alpha in BARS:
            u = unanimous(C, alpha)
            line += f" {int(100 * (1 - alpha))}%: {u} / {unanimous(C, alpha, accept=False)}"
            if N == 100 and u:
                hit, failed = first_votes_record(test, u, tau)
                line += f" (testing votes whose first {u} were all in favour: {hit}, failed {failed})"
        pr(line)
    return dict(c1=c1, c2=c2, chosen=chosen, hind=hind)


def early_group(pr, fits_by_name: dict) -> bool:
    """C3 and the reported numbers: unanimous first votes and blocs, at 100 and 400."""
    pr("=" * 100)
    pr("A small early group: unanimous first votes that settle a proposal (in favour / against) and wrong calls with a bloc")
    ok = True
    cases = [("usually close, random order", 34.0, 34.0, 0.0, 0.0, 0.5, True)]
    for name, (fits, tau) in fits_by_name.items():
        a, b, mu, sigma = fits["fitted"]
        cases.append((f"{name} fit", a, b, mu, sigma, tau, False))
        cases.append((f"{name} fit, split only", a, b, 0.0, 0.0, tau, False))
        a0, b0, _, sigma0 = fits["fitted, no direction"]
        cases.append((f"{name} fit, no direction", a0, b0, 0.0, sigma0, tau, False))
    wiki = next((f for n, (f, t) in fits_by_name.items() if "Wikipedia" in n), None)
    if wiki:
        _, _, mu, sigma = wiki["fitted"]
        cases.append(("usually close, Wikipedia's eagerness without direction", 34.0, 34.0, 0.0, wiki["fitted, no direction"][3], 0.5, False))
    for N in (100, 400):
        pr(f"  community of {N}")
        beliefs = {c[0]: (normal_weights(c[3], c[4]), beta_prior(N, c[1], c[2])) for c in cases}
        for tau in sorted({c[5] for c in cases}):
            group = {k: v for k, v in beliefs.items() if next(c for c in cases if c[0] == k)[5] == tau}
            Cs = credibilities(N, group, tau)
            Cs[f"current rule, threshold {100 * tau:.0f}%"] = fr.credibility(N, 10.0, tau)
            for label, C in Cs.items():
                case = next((c for c in cases if c[0] == label), None)
                a, b = (case[1], case[2]) if case else (1.0, 1.0)
                line = f"    {label:58s}"
                for alpha in BARS:
                    line += f" {int(100 * (1 - alpha))}%: {unanimous(C, alpha)} / {unanimous(C, alpha, accept=False)}"
                base = bloc(C, 0.1, 0, beta_prior(N, a, b), tau)
                line += f" | 90% bar, wrong calls %: no bloc {100 * base[0]:.1f}"
                rises = {}
                for B in (5, 10, 20, 40):
                    if B >= N:
                        continue
                    wrong, _ = bloc(C, 0.1, B, beta_prior(N - B, a, b), tau)
                    rises[B] = wrong - base[0]
                    line += f", bloc {B}: {100 * wrong:.1f}"
                pr(line)
                if case and case[6]:
                    part = unanimous(C, 0.1) > 10 and rises[10] <= 0.02
                    pr(f"      C3 at {N} members (more than ten unanimous votes needed, bloc of ten adds at most 2 points): "
                       f"{'PASS' if part else 'FAIL'}")
                    ok = ok and part
    return ok


def main(wiki_path: str, polkadot_path: str) -> None:
    lines = []

    def pr(s=""):
        print(s, flush=True)
        lines.append(s)

    pr("Can a community calibrate the whole-vote rule from its own past votes? (criteria in frontier_fitted.py)")
    communities = {"Wikipedia admin votes": (load_wikipedia(wiki_path), 0.7),
                   "Polkadot referenda (accounts)": (load_polkadot(polkadot_path), 0.5)}
    results = {name: run_community(name, votes, tau, pr) for name, (votes, tau) in communities.items()}
    c3 = early_group(pr, {name: (results[name]["fits"], communities[name][1]) for name in results})
    c1 = all(r["c1"] for r in results.values())
    c2 = all(r["c2"] for r in results.values())
    pr("=" * 100)
    pr(f"First recipe (fitted belief). C1 calibration: {'PASS' if c1 else 'FAIL'}   C2 frontier: {'PASS' if c2 else 'FAIL'}"
       f"   C3 early group: {'PASS' if c3 else 'FAIL'}")
    pr(f"The claim {'HOLDS' if c1 and c2 and c3 else 'DOES NOT HOLD as stated'}.")
    second = {name: run_backtest(name, votes, tau, pr) for name, (votes, tau) in communities.items()}
    pr("=" * 100)
    for name, r in second.items():
        pr(f"Second recipe (one number by backtest), {name}: C1 {'PASS' if r['c1'] else 'FAIL'}, C2 {'PASS' if r['c2'] else 'FAIL'}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fitted_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
