"""Delegation as belief propagation: exact two-way inference when each member names one delegate.

Model. Every member's vote, voter or not, is generated the same way: with probability
``gamma`` the member votes as their delegate does, otherwise the vote is a draw from the
common belief (yes with probability ``theta``). A member without a delegate always draws
from the common belief. With one delegate each and no cycles the network is a forest and
belief propagation is exact.

Two readings of a tally are compared.

* one-way: a vote cast in person says nothing about the voter's own delegate (the model of
  the note's Sections 1 to 6). In the forest this cuts the edge above every voter.
* two-way: a vote cast in person is also evidence about the voter's delegate, and through
  the delegate about the delegate's other followers. This is belief propagation proper.

Both are computed exactly, including the dependence between members who share a silent
delegate, by passing up the tree the distribution of the number of outstanding yes votes.
The belief about ``theta`` is the working paper's in both: Beta(1 + w yes, 1 + w no) with
w = c / N. It is not re-weighted by the network likelihood.

Run ``python delegation_bp.py`` for the numbers quoted in the note's belief propagation
section (numpy and scipy only, a few minutes).
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy import stats


def _conv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise polynomial product of two arrays of shape (T, la) and (T, lb)."""
    if a.shape[1] < b.shape[1]:
        a, b = b, a
    out = np.zeros((a.shape[0], a.shape[1] + b.shape[1] - 1))
    for k in range(b.shape[1]):
        out[:, k:k + a.shape[1]] += a * b[:, k:k + 1]
    return out


def _mix(q: np.ndarray, f0, f1) -> np.ndarray | None:
    """(1 - q) f0 + q f1 for row weights q, where f0 or f1 may be None (zero)."""
    if f0 is None and f1 is None:
        return None
    length = max(f.shape[1] for f in (f0, f1) if f is not None)
    out = np.zeros((len(q), length))
    if f0 is not None:
        out[:, :f0.shape[1]] += (1 - q)[:, None] * f0
    if f1 is not None:
        out[:, :f1.shape[1]] += q[:, None] * f1
    return out


def outstanding_distribution(delegate, voted, x, gamma: float, theta: np.ndarray,
                             two_way: bool = True) -> np.ndarray:
    """Distribution of the number of outstanding yes votes, one row per value of theta.

    ``delegate[i]`` is the index of member i's delegate, smaller than i, or -1 for none.
    Rows are normalised; column s is the probability of s yes votes among non-voters given
    the votes cast.
    """
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    T, N = len(theta), len(delegate)
    one = np.ones((T, 1))
    acc: list[list] = []
    for i in range(N):
        if voted[i]:
            acc.append([one, None] if x[i] == 0 else [None, one])
        else:
            acc.append([one, np.concatenate([np.zeros((T, 1)), one], axis=1)])
    total = one
    for i in range(N - 1, -1, -1):
        f0, f1 = acc[i]
        p = delegate[i]
        if p < 0 or (voted[i] and not two_way):
            # a root, or a voter whose own delegation is ignored: prior draw from the common belief
            total = _conv(total, _mix(theta, f0, f1))
            continue
        for a in (0, 1):
            if acc[p][a] is None:
                continue
            q = gamma * a + (1 - gamma) * theta       # P(x_i = 1 | delegate votes a)
            acc[p][a] = _conv(acc[p][a], _mix(q, f0, f1))
    return total / total.sum(axis=1, keepdims=True)


def theta_grid(yes: float, no: float, population: int, c: float, points: int) -> np.ndarray:
    w = c / population
    return stats.beta.ppf((np.arange(points) + 0.5) / points, 1 + w * yes, 1 + w * no)


def credibility(delegate, voted, x, gamma, c=10.0, majority=0.5, points=40, two_way=True) -> float:
    N = len(delegate)
    yes = float(np.sum(x[voted]))
    n = int(np.sum(voted))
    dist = outstanding_distribution(delegate, voted, x, gamma,
                                    theta_grid(yes, n - yes, N, c, points), two_way)
    need = int(np.floor(majority * N - yes)) + 1
    if need <= 0:
        return 1.0
    if need >= dist.shape[1]:
        return 0.0
    return float(dist[:, need:].sum(axis=1).mean())


def rule_credibility(yes, no, population, c=10.0, majority=0.5) -> float:
    K = int(round(population - yes - no))
    w = c / population
    return float(stats.betabinom.sf(int(np.floor(majority * population - yes)), K, 1 + w * yes, 1 + w * no))


def random_community(N: int, gamma: float, theta: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Each member k > 0 names one earlier member; popular delegates attract more followers."""
    delegate = np.full(N, -1)
    x = np.zeros(N, dtype=int)
    x[0] = rng.random() < theta
    for k in range(1, N):
        delegate[k] = rng.integers(0, k) if (k == 1 or rng.random() < 0.5) else delegate[rng.integers(1, k)]
        x[k] = x[delegate[k]] if rng.random() < gamma else int(rng.random() < theta)
    return delegate, x


# ---------------------------------------------------------------------------
# Checks and numbers
# ---------------------------------------------------------------------------

def check_against_enumeration(rng) -> None:
    """Compare the message passing with brute-force enumeration of every joint outcome."""
    print("== Message passing against brute-force enumeration (9 members, 5 random cases) ==")
    worst = 0.0
    for _ in range(5):
        N, gamma, theta = 9, rng.uniform(0.2, 0.9), rng.uniform(0.2, 0.8)
        delegate, x = random_community(N, gamma, theta, rng)
        voted = rng.random(N) < 0.4
        U = np.flatnonzero(~voted)
        for two_way in (True, False):
            brute = np.zeros(len(U) + 1)
            for values in itertools.product((0, 1), repeat=len(U)):
                full = x.copy()
                full[U] = values
                prob = 1.0
                for i in range(N):
                    if delegate[i] < 0 or (voted[i] and not two_way):
                        q = theta
                    else:
                        q = gamma * full[delegate[i]] + (1 - gamma) * theta
                    prob *= q if full[i] == 1 else 1 - q
                brute[sum(values)] += prob
            brute /= brute.sum()
            got = outstanding_distribution(delegate, voted, x, gamma, np.array([theta]), two_way)[0]
            worst = max(worst, float(np.max(np.abs(got - brute))))
    print(f"  largest difference in any probability: {worst:.2e}")


def small_example() -> None:
    """Alice is silent; her followers vote. What do we believe about Alice and Bob?"""
    print("== Small example: Alice (silent) has 4 followers; 3 voted yes, Bob is silent ==")
    delegate = np.array([-1, 0, 0, 0, 0])
    voted = np.array([False, True, True, True, False])
    x = np.array([0, 1, 1, 1, 0])
    for gamma in (0.5, 0.8):
        for theta in (0.5,):
            for two_way in (False, True):
                dist = outstanding_distribution(delegate, voted, x, gamma, np.array([theta]), two_way)[0]
                mean = float((np.arange(len(dist)) * dist).sum())
                print(f"  trust {gamma}, common yes rate {theta}, {'two-way' if two_way else 'one-way'}: "
                      f"expected yes among Alice and Bob {mean:.3f}, P(both yes) {dist[2]:.3f}, P(both no) {dist[0]:.3f}")


def sequential(rng, N=100, runs=500, c=10.0, level=0.9) -> None:
    print(f"== Watching the tally after every vote: N = {N}, c = {c}, level {level}, {runs} communities each ==")
    for gamma_true, gamma_rule in ((0.6, 0.6), (0.6, 0.3), (0.0, 0.6)):
        calls = {"no delegation": [], "one-way": [], "two-way": []}
        for _ in range(runs):
            theta = rng.uniform(0.35, 0.65)
            delegate, x = random_community(N, gamma_true, theta, rng)
            truth = x.sum() > 0.5 * N
            order = rng.permutation(N)
            for name in calls:
                voted = np.zeros(N, dtype=bool)
                call = (N, True)
                for n, i in enumerate(order[:-1], start=1):
                    voted[i] = True
                    yes = int(x[voted].sum())
                    if name == "no delegation":
                        cred = rule_credibility(yes, n - yes, N, c)
                    else:
                        cred = credibility(delegate, voted, x, gamma_rule, c, two_way=(name == "two-way"))
                    if cred >= level or cred <= 1 - level:
                        call = (n, (cred >= level) == truth)
                        break
                calls[name].append(call)
        for name, cs in calls.items():
            votes = np.array([v for v, _ in cs])
            wrong = np.array([not ok for _, ok in cs])
            print(f"  true trust {gamma_true}, rule trust {gamma_rule if name != 'no delegation' else 0.0}, {name}: "
                  f"mean votes at the call {votes.mean():5.1f}, wrong calls {wrong.sum()} of {len(wrong)} "
                  f"({wrong.mean():.3f})")


if __name__ == "__main__":
    rng = np.random.default_rng(20261225)
    check_against_enumeration(rng)
    small_example()
    sequential(rng)
