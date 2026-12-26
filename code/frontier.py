"""The trade-off frontier of quorum rules.

A quorum rule watched after every vote spends attention (votes cast before the call) and
makes wrong calls (calls that the full membership would overturn). This module computes,
for a community of ``N`` members,

* the exact frontier between the two when votes arrive in random order and the number of
  members in favour is uniform beforehand (``bayes_table`` and ``frontier``): the rules
  that minimise ``wrong calls + price * votes`` by backward induction over the tallies;
* the exact position of every rule of the paper on the same axes (``evaluate``), under
  random order and when one side is more eager to vote than the other;
* an improved rule for a world with selection, found by coordinate descent over the
  tallies (``local_search``). It is a rule that exists, so it shows where the frontier is
  at least as good; it is not a proof of where the frontier is;
* the waste of a rule whose own eventual call is already determined
  (``early_closing_table``, ``wasted``) and the property that excludes it
  (``is_participation_monotone``);
* with many proposals and one budget, the most proposals that can be decided when every
  open proposal is promised a floor of votes (``most_decided``).

Everything except ``decided_against_hearing`` is exact (no random sampling).

Run ``python frontier.py [output_folder]`` from this folder.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import gammaln

ACCEPT, REJECT, WAIT = 1, -1, 0
EPS = 1e-9


# --------------------------------------------------------------------------------------
# Credibilities and rules as tables of calls
# --------------------------------------------------------------------------------------


def credibility(N: int, c: float, tau: float = 0.5) -> np.ndarray:
    """C[Y, Z]: probability of acceptance in full under the rule of the paper, where every
    vote counts as c/N of a random draw from the silent members. ``c = N`` is the
    random-sample rule, the exact posterior under random order and a uniform prior."""
    C = np.full((N + 1, N + 1), np.nan)
    w = c / N
    for n in range(N):
        y = np.arange(n + 1)
        z = n - y
        needed = np.floor(tau * N - y + EPS)
        C[y, z] = stats.betabinom.sf(needed, N - n, 1 + w * y, 1 + w * z)
    y = np.arange(N + 1)
    C[y, N - y] = (y > tau * N + EPS).astype(float)
    return C


def level_table(C: np.ndarray, alpha: float) -> np.ndarray:
    """Call accept where the credibility is at least 1 - alpha and reject where it is at
    most alpha. No call is made before the first vote."""
    N = C.shape[0] - 1
    table = np.zeros((N + 1, N + 1), dtype=int)
    with np.errstate(invalid="ignore"):
        table[C >= 1 - alpha] = ACCEPT
        table[C <= alpha] = REJECT
    table[0, 0] = WAIT
    return table


def audit_table(N: int, alpha: float, tau: float = 0.5) -> np.ndarray:
    """The audit rule: call a side once every community on the other side has a posterior
    below alpha times its prior (uniform prior, random order)."""
    table = np.zeros((N + 1, N + 1), dtype=int)
    m = np.arange(N + 1)
    passing = m > tau * N + EPS
    for yes in range(N + 1):
        for no in range(N + 1 - yes):
            if yes + no in (0, N):
                continue
            with np.errstate(invalid="ignore"):
                logp = (gammaln(m + 1) - gammaln(m - yes + 1) + gammaln(N - m + 1)
                        - gammaln(N - m - no + 1))
            logp[(m < yes) | (m > N - no)] = -np.inf
            logp -= np.logaddexp.reduce(logp[np.isfinite(logp)])
            alive = logp > math.log(alpha / (N + 1))
            if not alive[~passing].any():
                table[yes, no] = ACCEPT
            elif not alive[passing].any():
                table[yes, no] = REJECT
    return table


def fixed_quorum_table(N: int, quorum_votes: int, tau: float = 0.5) -> np.ndarray:
    """Wait for ``quorum_votes`` votes, then call the side that the votes cast favour."""
    table = np.zeros((N + 1, N + 1), dtype=int)
    y = np.arange(quorum_votes + 1)
    table[y, quorum_votes - y] = np.where(y > tau * quorum_votes + EPS, ACCEPT, REJECT)
    return table


def early_closing_table(N: int, quorum_votes: int, tau: float = 0.5) -> np.ndarray:
    """The fixed quorum without its waste: call as soon as the call that the fixed quorum
    will make is already determined by the votes cast."""
    table = np.zeros((N + 1, N + 1), dtype=int)
    for n in range(1, quorum_votes + 1):
        y = np.arange(n + 1)
        accept = y > tau * quorum_votes + EPS
        reject = y + (quorum_votes - n) <= tau * quorum_votes + EPS
        table[y, n - y] = np.where(accept, ACCEPT, np.where(reject, REJECT, WAIT))
    return table


def absolute_majority_table(N: int, tau: float = 0.5) -> np.ndarray:
    """Call only when the full result is certain."""
    table = np.zeros((N + 1, N + 1), dtype=int)
    for n in range(1, N):
        y = np.arange(n + 1)
        table[y, n - y] = np.where(y > tau * N + EPS, ACCEPT,
                                   np.where(y + (N - n) <= tau * N + EPS, REJECT, WAIT))
    return table


def curve_table(N: int, r: float, tau: float = 0.5) -> np.ndarray:
    """Bounded-correlation rule in both directions, with the absolute clauses."""
    s = math.sqrt(tau * (1 - tau))
    table = absolute_majority_table(N, tau)
    for n in range(1, N):
        y = np.arange(n + 1)
        curve = r * s * math.sqrt(n * (N - n))
        row = table[y, n - y]
        row = np.where((row == WAIT) & (y - tau * n > curve + EPS), ACCEPT, row)
        row = np.where((row == WAIT) & (tau * n - y > curve + EPS), REJECT, row)
        table[y, n - y] = row
    return table


# --------------------------------------------------------------------------------------
# Exact attention and wrong calls of a rule
# --------------------------------------------------------------------------------------


def evaluate(table: np.ndarray, eagerness=(1.0,), tau: float = 0.5):
    """Probability of a wrong call and mean number of votes at the call, for every number
    M of members in favour and every eagerness ratio.

    ``eagerness`` is how many times more likely a member in favour is to cast the next
    vote than a member against (1 = random order). If the rule never calls, the full
    count decides at the last vote and is correct. Returns ``(wrong, votes)``, each of
    shape ``(len(eagerness), N + 1)``.
    """
    N = table.shape[0] - 1
    M = np.arange(N + 1)
    passes = M > tau * N + EPS
    w = np.asarray(eagerness, dtype=float)[:, None, None]
    reach = np.zeros((len(eagerness), N + 1, N + 2))
    reach[:, :, 0] = 1.0
    wrong = np.zeros((len(eagerness), N + 1))
    votes = np.zeros((len(eagerness), N + 1))
    for n in range(N):
        y = np.arange(n + 1)
        call = table[y, n - y]
        r = reach[:, :, :n + 1]
        votes += n * r[:, :, call != WAIT].sum(-1)
        wrong += r[:, :, call == ACCEPT].sum(-1) * ~passes + r[:, :, call == REJECT].sum(-1) * passes
        cont = r * (call == WAIT)
        p_yes = _p_yes(N, n, w)
        new = np.zeros_like(reach)
        new[:, :, 1:n + 2] += cont * p_yes
        new[:, :, :n + 1] += cont * (1 - p_yes)
        reach = new
    votes += N * reach.sum(-1)
    return wrong, votes


def _p_yes(N: int, n: int, w: np.ndarray) -> np.ndarray:
    """Probability that the next vote is in favour, shape (len(w), N + 1, n + 1), indexed
    by eagerness, members in favour M and votes in favour so far."""
    M = np.arange(N + 1)[:, None]
    y = np.arange(n + 1)[None, :]
    yes_left = np.clip(M - y, 0, None)
    no_left = np.clip(N - M - (n - y), 0, None)
    denom = w * yes_left + no_left
    return np.where(denom > 0, w * yes_left / np.where(denom > 0, denom, 1.0), 0.0)


def performance(table: np.ndarray, eagerness=(1.0,), weights=None, tau: float = 0.5) -> tuple[float, float]:
    """(mean votes, probability of a wrong call) when M is uniform on 0..N and the
    eagerness ratio is drawn with the given weights (uniform if omitted)."""
    wrong, votes = evaluate(table, eagerness, tau)
    weights = np.full(len(eagerness), 1 / len(eagerness)) if weights is None else np.asarray(weights)
    return float(weights @ votes.mean(1)), float(weights @ wrong.mean(1))


# --------------------------------------------------------------------------------------
# The frontier under random order
# --------------------------------------------------------------------------------------


def bayes_table(N: int, price: float, tau: float = 0.5, C: np.ndarray | None = None):
    """The rule that minimises ``P(wrong call) + price * E[votes]`` when M is uniform and
    votes arrive in random order, by backward induction over the tallies.

    Returns the table of calls and ``level[Y, Z]``: the largest risk of a wrong call at
    which the rule stops at that tally, equal to the price of one more vote plus the
    expected loss after it. The rule stops exactly where ``min(C, 1 - C) <= level``.
    """
    C = credibility(N, N, tau) if C is None else C
    table = np.zeros((N + 1, N + 1), dtype=int)
    level = np.full((N + 1, N + 1), np.nan)
    V = np.zeros(N + 1)                               # value at n = N: the count is known
    for n in range(N - 1, -1, -1):
        y = np.arange(n + 1)
        risk = np.minimum(C[y, n - y], 1 - C[y, n - y])
        p = (y + 1) / (n + 2)
        go_on = price + p * V[1:n + 2] + (1 - p) * V[:n + 1]
        stop = risk <= go_on
        table[y, n - y] = np.where(stop, np.where(C[y, n - y] >= 0.5, ACCEPT, REJECT), WAIT)
        level[y, n - y] = go_on
        V = np.where(stop, risk, go_on)
    return table, level


def frontier(N: int, prices, tau: float = 0.5) -> np.ndarray:
    """Rows (price, mean votes, probability of a wrong call) of the optimal rule at each
    price, under random order and a uniform prior."""
    C = credibility(N, N, tau)
    rows = []
    for price in prices:
        table, _ = bayes_table(N, price, tau, C)
        rows.append((price, *performance(table, tau=tau)))
    return np.array(rows)


def frontier_error_at(points: np.ndarray, votes: float) -> float:
    """Wrong calls on the frontier at a given mean number of votes (the frontier is the
    lower convex envelope of the points, so interpolate linearly between neighbours)."""
    order = np.argsort(points[:, 1])
    return float(np.interp(votes, points[order, 1], points[order, 2]))


def frontier_votes_at(points: np.ndarray, error: float) -> float:
    """Mean votes on the frontier at a given probability of a wrong call."""
    order = np.argsort(points[:, 2])
    return float(np.interp(error, points[order, 2], points[order, 1]))


def stops_by_credibility_alone(table: np.ndarray, C: np.ndarray) -> bool:
    """True if at every number of votes the rule stops exactly at the tallies whose
    credibility is extreme enough: the tallies where it waits form one unbroken run of
    yes counts, with accept above it and reject below."""
    N = table.shape[0] - 1
    for n in range(1, N):
        y = np.arange(n + 1)
        call = table[y, n - y]
        waiting = np.flatnonzero(call == WAIT)
        if len(waiting) and (waiting[-1] - waiting[0] + 1 != len(waiting)):
            return False
        if len(waiting):
            if (call[:waiting[0]] != REJECT).any() or (call[waiting[-1] + 1:] != ACCEPT).any():
                return False
    return True


# --------------------------------------------------------------------------------------
# A world with selection: improving a rule by coordinate descent
# --------------------------------------------------------------------------------------


def local_search(table: np.ndarray, price: float, eagerness, weights=None, tau: float = 0.5,
                 sweeps: int = 60) -> np.ndarray:
    """Improve a rule for the objective ``P(wrong call) + price * E[votes]`` when M is
    uniform and the eagerness ratio is drawn with the given weights.

    One sweep goes through the tallies from the last vote to the first and sets each call
    to the best one given all the other calls; the objective never rises. With selection
    the tally is not a sufficient statistic, so the result is a local optimum among rules
    that see only the tally.
    """
    table = table.copy()
    N = table.shape[0] - 1
    nw = len(eagerness)
    weights = np.full(nw, 1 / nw) if weights is None else np.asarray(weights, dtype=float)
    w = np.asarray(eagerness, dtype=float)[:, None, None]
    prior = (weights[:, None] / (N + 1)) * np.ones((nw, N + 1))
    passes = np.arange(N + 1) > tau * N + EPS
    p_yes = [_p_yes(N, n, w) for n in range(N)]
    free = _reach(np.zeros_like(table), p_yes, nw)            # reach if the rule never stops
    for _ in range(sweeps):
        reach = _reach(table, p_yes, nw)
        new = table.copy()
        G = np.zeros((nw, N + 1, N + 1))                     # loss from level n + 1 on
        for n in range(N - 1, -1, -1):
            r = reach[n]
            if n > 0:
                unreached = (prior[:, :, None] * r).sum((0, 1)) == 0
                r = np.where(unreached[None, None, :], free[n], r)
            mass = prior[:, :, None] * r
            go_on_each = price + p_yes[n] * G[:, :, 1:n + 2] + (1 - p_yes[n]) * G[:, :, :n + 1]
            accept = (mass * ~passes[None, :, None]).sum((0, 1))
            reject = (mass * passes[None, :, None]).sum((0, 1))
            go_on = (mass * go_on_each).sum((0, 1))
            best = np.where((go_on <= accept) & (go_on <= reject), WAIT,
                            np.where(accept <= reject, ACCEPT, REJECT))
            if n == 0:
                best = np.array([WAIT])
            y = np.arange(n + 1)
            new[y, n - y] = best
            G_n = np.where(best[None, None, :] == WAIT, go_on_each,
                           np.where(best[None, None, :] == ACCEPT,
                                    (~passes)[None, :, None], passes[None, :, None]).astype(float))
            G = np.zeros((nw, N + 1, N + 1))
            G[:, :, :n + 1] = G_n
        if (new == table).all():
            break
        table = new
    return table


def _reach(table: np.ndarray, p_yes: list, nw: int) -> list:
    """reach[n][w, M, Y]: probability of arriving at the tally (Y, n - Y) without an
    earlier call."""
    N = table.shape[0] - 1
    out = []
    r = np.zeros((nw, N + 1, 1))
    r[:, :, 0] = 1.0
    for n in range(N):
        out.append(r)
        y = np.arange(n + 1)
        cont = r * (table[y, n - y] == WAIT)
        new = np.zeros((nw, N + 1, n + 2))
        new[:, :, 1:] += cont * p_yes[n]
        new[:, :, :-1] += cont * (1 - p_yes[n])
        r = new
    return out


def lower_envelope(points) -> np.ndarray:
    """The points (votes, wrong) that no mixture of the others beats: the lower-left
    convex hull."""
    pts = sorted(set((round(a, 9), round(e, 12)) for a, e in points))
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    keep = [hull[0]]
    for p in hull[1:]:
        if p[1] < keep[-1][1]:
            keep.append(p)
    return np.array(keep)


# --------------------------------------------------------------------------------------
# Waste, and the property that excludes it
# --------------------------------------------------------------------------------------


def reachable(table: np.ndarray) -> np.ndarray:
    """R[Y, Z]: whether some sequence of votes arrives at the tally with no earlier call."""
    N = table.shape[0] - 1
    R = np.zeros((N + 1, N + 1), dtype=bool)
    R[0, 0] = True
    for n in range(N):
        y = np.arange(n + 1)
        go = R[y, n - y] & (table[y, n - y] == WAIT)
        R[y + 1, n - y] |= go
        R[y, n - y + 1] |= go
    return R


def is_participation_monotone(table: np.ndarray, tau: float = 0.5) -> bool:
    """Among the tallies the rule can arrive at, the empty tally included: a vote against
    never moves a tally into acceptance, a vote in favour never moves one into rejection,
    and the rule has called by the time the full result is certain."""
    N = table.shape[0] - 1
    certain = absolute_majority_table(N, tau)
    R = reachable(table)
    for n in range(0, N):
        y = np.arange(n + 1)
        here = table[y, n - y]
        live = R[y, n - y]
        if (live & (certain[y, n - y] != WAIT) & (here == WAIT)).any():
            return False
        if n < N - 1:
            after_no = table[y, n - y + 1]
            after_yes = table[y + 1, n - y]
            if (live & (here == WAIT) & (after_no == ACCEPT)).any():
                return False
            if (live & (here == WAIT) & (after_yes == REJECT)).any():
                return False
    return True


def determined_call(table: np.ndarray, tau: float = 0.5) -> np.ndarray:
    """D[Y, Z]: the call the rule will make from this tally whatever the remaining votes
    are and in whatever order they come (ACCEPT or REJECT), or WAIT if both calls are
    still possible. Tallies at which the rule has already called return its call."""
    N = table.shape[0] - 1
    can_accept = np.zeros((N + 1, N + 1), dtype=bool)
    can_reject = np.zeros((N + 1, N + 1), dtype=bool)
    y = np.arange(N + 1)
    can_accept[y, N - y] = y > tau * N + EPS
    can_reject[y, N - y] = ~(y > tau * N + EPS)
    for n in range(N - 1, -1, -1):
        y = np.arange(n + 1)
        call = table[y, n - y]
        nxt_a = can_accept[y + 1, n - y] | can_accept[y, n - y + 1]
        nxt_r = can_reject[y + 1, n - y] | can_reject[y, n - y + 1]
        can_accept[y, n - y] = np.where(call == WAIT, nxt_a, call == ACCEPT)
        can_reject[y, n - y] = np.where(call == WAIT, nxt_r, call == REJECT)
    D = np.zeros((N + 1, N + 1), dtype=int)
    D[can_accept & ~can_reject] = ACCEPT
    D[can_reject & ~can_accept] = REJECT
    return D


def wasted(table: np.ndarray, tau: float = 0.5) -> int:
    """Number of tallies the rule can arrive at where it waits although its call is
    already determined."""
    N = table.shape[0] - 1
    D = determined_call(table, tau)
    R = reachable(table)
    count = 0
    for n in range(1, N):
        y = np.arange(n + 1)
        count += int((R[y, n - y] & (table[y, n - y] == WAIT) & (D[y, n - y] != WAIT)).sum())
    return count


def is_coherent(N: int, c: float, tau: float = 0.5, tol: float = 1e-9) -> bool:
    """Whether the beliefs of the rule at all tallies could be the conditional
    probabilities of one joint distribution over communities and orders of arrival. For
    that the belief about the final count at a tally must be a mixture of the beliefs at
    the two tallies that can follow it."""
    w = c / N
    for n in range(N - 1):
        for yes in range(n + 1):
            no = n - yes
            K = N - n
            here = stats.betabinom.pmf(np.arange(K + 1), K, 1 + w * yes, 1 + w * no)
            up = np.zeros(K + 1)
            up[1:] = stats.betabinom.pmf(np.arange(K), K - 1, 1 + w * (yes + 1), 1 + w * no)
            down = np.zeros(K + 1)
            down[:-1] = stats.betabinom.pmf(np.arange(K), K - 1, 1 + w * yes, 1 + w * (no + 1))
            # least squares for the one free number, the probability that the next vote is yes
            d = up - down
            p = float(d @ (here - down) / (d @ d))
            if np.abs(p * up + (1 - p) * down - here).max() > tol:
                return False
    return True


# --------------------------------------------------------------------------------------
# Many proposals, one budget: decide more, or hear every proposal
# --------------------------------------------------------------------------------------


def most_decided(T, budget: int, floor: int) -> int:
    """Most proposals that can be decided with ``budget`` votes when every proposal must
    either be decided or receive at least ``floor`` votes. ``T[j]`` is the number of
    votes proposal j needs. Returns -1 if the floor alone exceeds the budget."""
    T = np.sort(np.asarray(T))
    base = int(np.minimum(T, floor).sum())
    if base > budget:
        return -1
    extra = np.cumsum(T[T > floor] - floor)
    return int((T <= floor).sum() + np.searchsorted(extra, budget - base, side="right"))


def most_decided_brute(T, budget: int, floor: int) -> int:
    """The same by trying every set of proposals to decide (for tests)."""
    T = np.asarray(T)
    best = -1
    for mask in range(1 << len(T)):
        chosen = np.array([(mask >> j) & 1 for j in range(len(T))], dtype=bool)
        cost = T[chosen].sum() + np.minimum(T[~chosen], floor).sum()
        if cost <= budget:
            best = max(best, int(chosen.sum()))
    return best


def stopping_times(table: np.ndarray, votes: np.ndarray) -> np.ndarray:
    """Votes at which the rule calls each proposal; ``votes[j]`` holds proposal j's votes
    in order of arrival."""
    J, N = votes.shape
    yes = np.cumsum(votes, axis=1)
    n = np.arange(1, N + 1)
    calls = table[yes[:, :-1], n[None, :-1] - yes[:, :-1]]
    hit = calls != WAIT
    return np.where(hit.any(1), hit.argmax(1) + 1, N)


def water_level(T, budget: int) -> int:
    """Largest n with sum_j min(T_j, n) <= budget: the votes every open proposal holds
    when attention is spread evenly and settled proposals are closed."""
    T = np.asarray(T)
    lo, hi = 0, int(T.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if int(np.minimum(T, mid).sum()) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def decided_against_hearing(table: np.ndarray, budget: int, J: int = 20, reps: int = 20000,
                            seed: int = 0, shares=np.linspace(0, 1, 21)) -> np.ndarray:
    """Simulation. Rows (share, mean number decided, mean floor in votes): the most
    proposals that can be decided when every open proposal is promised that share of the
    votes it would hold under even attention. Costs are known in advance; support is
    uniform on 0..N and votes come in random order, as in the attention section."""
    rng = np.random.default_rng(seed)
    N = table.shape[0] - 1
    decided = np.zeros(len(shares))
    floor = np.zeros(len(shares))
    for _ in range(reps):
        M = rng.integers(0, N + 1, size=J)
        votes = (rng.random((J, N)).argsort(1) < M[:, None]).astype(int)
        T = stopping_times(table, votes)
        level = water_level(T, budget)
        for i, share in enumerate(shares):
            m = int(math.floor(share * level + EPS))
            decided[i] += most_decided(T, budget, m)
            floor[i] += m
    return np.column_stack([shares, decided / reps, floor / reps])


def decided_by_level(N: int = 100, c: float = 10.0, budget: int = 600, J: int = 20,
                     alphas=(0.02, 0.05, 0.10, 0.20, 0.30), reps: int = 20000, seed: int = 0,
                     tau: float = 0.5, C: np.ndarray | None = None, table_of=None) -> list:
    """Simulation. Rows (alpha, mean number decided, mean number decided wrongly) when
    attention is spread evenly over J proposals and settled ones are closed. ``C`` is the
    credibility to stop on (the rule with constant ``c`` if omitted) and ``table_of(C,
    alpha)`` the rule's calls (``level_table`` if omitted)."""
    rng = np.random.default_rng(seed)
    M = rng.integers(0, N + 1, size=reps * J)
    votes = (rng.random((reps * J, N)).argsort(1) < M[:, None]).astype(int)
    yes = np.cumsum(votes, axis=1)
    truth = np.where(M > tau * N + EPS, ACCEPT, REJECT)
    C = credibility(N, c, tau) if C is None else C
    N = C.shape[0] - 1
    rows = []
    for alpha in alphas:
        table = (table_of or level_table)(C, alpha)
        T = stopping_times(table, votes)
        y = yes[np.arange(reps * J), T - 1]
        call = np.where(T < N, table[y, np.minimum(T, N) - y], truth)
        wrong = (call != truth).reshape(reps, J)
        T = T.reshape(reps, J)
        decided = bad = 0
        for i in range(reps):
            level = water_level(T[i], budget) if T[i].sum() > budget else N
            done = T[i] <= level
            decided += int(done.sum())
            bad += int((wrong[i] & done).sum())
        rows.append((alpha, decided / reps, bad / reps))
    return rows


# --------------------------------------------------------------------------------------


SELECTION = (0.5, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0)     # one side up to twice as eager


def compute(N: int = 100, tau: float = 0.5) -> dict:
    """Every number quoted in the note on the frontier."""
    out = {}
    C_sample = credibility(N, N, tau)
    C_ours = credibility(N, 10.0, tau)
    prices = np.geomspace(1e-7, 0.5, 141)
    front = frontier(N, prices, tau)
    out["frontier"] = front
    rules = {
        "random-sample 90%": level_table(C_sample, 0.10),
        "audit 90%": audit_table(N, 0.10, tau),
        "ours c=10 90%": level_table(C_ours, 0.10),
        "fixed 30%": fixed_quorum_table(N, 30, tau),
        "fixed 50%": fixed_quorum_table(N, 50, tau),
        "early closing 30%": early_closing_table(N, 30, tau),
        "early closing 50%": early_closing_table(N, 50, tau),
        "absolute majority": absolute_majority_table(N, tau),
    }
    out["rules"] = rules
    out["random order"] = {name: performance(t, tau=tau) for name, t in rules.items()}
    out["selection"] = {name: performance(t, SELECTION, tau=tau) for name, t in rules.items()}
    out["worst selection"] = {name: float(evaluate(t, SELECTION, tau)[0].mean(1).max())
                              for name, t in rules.items()}
    return out


def families(N: int = 100, tau: float = 0.5, eagerness=(1.0,)) -> dict:
    """(votes, wrong) along each one-parameter family of rules."""
    alphas = (0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01,
              0.005, 0.002, 0.001)
    C_sample = credibility(N, N, tau)
    out = {"random-sample": [performance(level_table(C_sample, a), eagerness, tau=tau) for a in alphas],
           "audit": [performance(audit_table(N, a, tau), eagerness, tau=tau) for a in alphas],
           "fixed": [performance(fixed_quorum_table(N, q, tau), eagerness, tau=tau)
                     for q in range(1, N)],
           "early closing": [performance(early_closing_table(N, q, tau), eagerness, tau=tau)
                             for q in range(1, N)]}
    for c in (2.0, 5.0, 10.0, 20.0, 50.0):
        C = credibility(N, c, tau)
        out[f"ours c={c:g}"] = [performance(level_table(C, a), eagerness, tau=tau) for a in alphas]
    return {k: np.array(v) for k, v in out.items()}


def selection_frontier(N: int = 100, tau: float = 0.5, eagerness=SELECTION,
                       prices=None) -> np.ndarray:
    """Best rules found for the world with selection: rows (price, votes, wrong). Each is
    a local optimum reached from the random-order optimum and from our rule."""
    prices = np.geomspace(1e-6, 0.3, 31) if prices is None else prices
    C_sample = credibility(N, N, tau)
    C_ours = credibility(N, 10.0, tau)
    rows = []
    for price in prices:
        starts = [bayes_table(N, price, tau, C_sample)[0], level_table(C_ours, 0.10),
                  level_table(C_ours, 0.3), absolute_majority_table(N, tau)]
        best = None
        for start in starts:
            t = local_search(start, price, eagerness, tau=tau)
            a, e = performance(t, eagerness, tau=tau)
            if best is None or e + price * a < best[0]:
                best = (e + price * a, a, e)
        rows.append((price, best[1], best[2]))
    return np.array(rows)


def known_selection_frontier(N: int = 100, tau: float = 0.5, eagerness=SELECTION,
                             prices=None) -> np.ndarray:
    """Best rules found when the rule is told which side is the more eager and by how
    much: one rule per eagerness ratio, performance averaged over the ratios. Rows
    (price, votes, wrong)."""
    prices = np.geomspace(1e-6, 0.3, 31) if prices is None else prices
    C_sample = credibility(N, N, tau)
    C_ours = credibility(N, 10.0, tau)
    rows = []
    for price in prices:
        starts = [bayes_table(N, price, tau, C_sample)[0], level_table(C_ours, 0.10),
                  absolute_majority_table(N, tau)]
        votes = wrong = 0.0
        for w in eagerness:
            best = None
            for start in starts:
                t = local_search(start, price, (w,), tau=tau)
                a, e = performance(t, (w,), tau=tau)
                if best is None or e + price * a < best[0]:
                    best = (e + price * a, a, e)
            votes += best[1] / len(eagerness)
            wrong += best[2] / len(eagerness)
        rows.append((price, votes, wrong))
    return np.array(rows)


def main() -> int:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    folder.mkdir(parents=True, exist_ok=True)
    N = 100
    out = compute(N)
    front = out["frontier"]
    lines = ["Frontier of quorum rules, community of 100, simple majority.",
             "Votes = mean number of votes at the call; wrong = probability of a wrong call.",
             "M uniform on 0..100. 'Selection': eagerness ratio uniform on "
             + ", ".join(f"{w:.3g}" for w in SELECTION) + ".", ""]
    lines.append(f"{'rule':24s} {'votes':>7s} {'wrong %':>8s}   {'frontier wrong % at same votes':>31s} "
                 f"{'frontier votes at same wrong':>29s}")
    for name, (a, e) in out["random order"].items():
        lines.append(f"{name:24s} {a:7.2f} {100 * e:8.3f}   {100 * frontier_error_at(front, a):31.4f} "
                     f"{frontier_votes_at(front, e):29.2f}")
    lines += ["", "Under selection (mean over the five ratios; worst ratio in brackets):"]
    for name, (a, e) in out["selection"].items():
        lines.append(f"{name:24s} {a:7.2f} {100 * e:8.3f}   [{100 * out['worst selection'][name]:.3f}]")
    lines += ["", "Waste (tallies at which the rule waits although its call is determined) and",
              "participation monotonicity:"]
    for name, t in out["rules"].items():
        lines.append(f"{name:24s} wasted tallies {wasted(t):5d}   monotone {is_participation_monotone(t)}")
    lines += ["", f"Beliefs of our rule (c=10) coherent: {is_coherent(30, 10.0)} (N=30); "
              f"random-sample rule: {is_coherent(30, 30.0)}"]
    sel = selection_frontier(N)
    hull = lower_envelope(sel[:, 1:])
    lines += ["", "Best rules found under selection (lower envelope; votes, wrong %):"]
    lines += [f"  {a:7.2f} {100 * e:8.3f}" for a, e in hull]
    ours = out["selection"]["ours c=10 90%"]
    lines.append(f"Our rule under selection: {ours[0]:.2f} votes, {100 * ours[1]:.3f}% wrong; best found at "
                 f"the same votes {100 * float(np.interp(ours[0], hull[:, 0], hull[:, 1])):.3f}%, at the "
                 f"same wrong calls {float(np.interp(ours[1], hull[::-1, 1], hull[::-1, 0])):.2f} votes")
    table = out["rules"]["ours c=10 90%"]
    known = lower_envelope(known_selection_frontier(N)[:, 1:])
    lines += ["", "Best rules found when the rule is told the eagerness ratio (votes, wrong %):"]
    lines += [f"  {a:7.2f} {100 * e:8.3f}" for a, e in known]
    np.savez(folder / "frontier_curves.npz", random=front, selection=hull, known=known)
    curve = decided_against_hearing(table, 600)
    lines += ["", "20 proposals, 600 votes, our rule: most decided when every open proposal is promised a",
              "share of the votes it would hold under even attention (simulation, 20000 draws, costs known):"]
    lines += [f"  share {share:4.2f}: decided {d:6.2f}  (floor {m:5.1f} votes)" for share, d, m in curve]
    lines += ["", "20 proposals, 600 votes, even attention, our rule at each level (simulation, 20000 draws):"]
    lines += [f"  level {1 - alpha:4.2f}: decided {d:6.2f}  wrong {w:6.3f}" for alpha, d, w in decided_by_level()]
    lines += ["", "Rules at our rule's attention (votes, wrong %):"]
    C_sample = credibility(N, N)
    for name, t in (("audit 99%", audit_table(N, 0.01)), ("random-sample 99.97%", level_table(C_sample, 0.0003)),
                    ("curve r=0.3", curve_table(N, 0.3)), ("ours c=10 90%", table)):
        row = "  ".join(f"{label}: {a:6.2f} {100 * e:7.4f}" for label, (a, e) in
                        (("random order", performance(t)), ("one side more eager", performance(t, SELECTION)),
                         ("supporters twice as eager", performance(t, (2.0,)))))
        lines.append(f"  {name:22s} {row}")
    a, e = performance(curve_table(N, 0.3))
    lines.append(f"  frontier at the votes of curve r=0.3: {100 * frontier_error_at(front, a):.4f}% wrong")
    big = 400
    a, e = performance(level_table(credibility(big, 10.0), 0.10))
    a2, e2 = performance(level_table(credibility(big, big), 1e-10))
    lines += ["", f"Community of {big}, random order: ours c=10 90% {a:.1f} votes, {100 * e:.4f}% wrong; "
              f"random-sample rule at alpha=1e-10 {a2:.1f} votes"]
    (folder / "frontier_numbers.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
