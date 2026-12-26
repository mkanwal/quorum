"""Attention as a fixed resource: checks and numbers for the attention section.

Run:  python attention.py            (about 8 minutes; prints every number the section quotes)
Test: python -m pytest -q test_attention.py

What it does
  1. Exact checks of the counting results on random instances:
       - level attention with early closing (the level theorem),
       - the same votes as a fixed quorum,
       - the waiting-time bound (within a factor two of any steering).
  2. The cost of one decision: the closed form for the bounded-correlation rule, checked
     on arrival orders that keep the correlation bound, and the large-community limit of
     the recommended rule.
  3. An illustrative community of 100 with 20 open proposals, and a simulation of
     steering policies.

Notation follows the working paper: N members, tau majority, n votes cast, Y yes votes,
Z = n - Y no votes. A rule is a table of calls: table[Y, Z] is +1 (accept), -1 (reject)
or 0 (no call) for every tally with Y + Z < N; after the N-th vote the full count decides.
"Wrong call" and "votes at call" are defined as in paper_tables.live_watching.
"""

from __future__ import annotations

import math
import sys

import numpy as np
from scipy import stats

import statquorum as sq

ACCEPT, REJECT, WAIT = 1, -1, 0

# --------------------------------------------------------------------------------------
# Rules as tables of calls
# --------------------------------------------------------------------------------------


def curve_table(N: int, r: float, tau: float = 0.5) -> np.ndarray:
    """Bounded-correlation rule in both directions, with the absolute clauses.

    Accept if Y > tau N or the lead exceeds r s sqrt((1-f)/f); reject if acceptance has
    become impossible or the deficit exceeds the same curve.
    """
    s = math.sqrt(tau * (1 - tau))
    eps = 1e-9
    table = np.zeros((N + 1, N + 1), dtype=int)
    for yes in range(N + 1):
        for no in range(N + 1 - yes):
            n = yes + no
            if n in (0, N):
                continue
            curve = r * s * math.sqrt(n * (N - n))          # lead in votes
            if yes > tau * N + eps or yes - tau * n > curve + eps:
                table[yes, no] = ACCEPT
            elif no >= (1 - tau) * N - eps or tau * n - yes > curve + eps:
                table[yes, no] = REJECT
    return table


def rule_table(N: int, c: float = 10.0, alpha: float = 0.10, tau: float = 0.5) -> np.ndarray:
    """The recommended rule (every vote counts as c/N of a random draw) at level 1 - alpha."""
    table = np.zeros((N + 1, N + 1), dtype=int)
    for yes in range(N + 1):
        for no in range(N + 1 - yes):
            if yes + no in (0, N):
                continue
            cred = sq.rule_credibility(yes, no, N, c=c, majority=tau)
            table[yes, no] = ACCEPT if cred >= 1 - alpha else REJECT if cred <= alpha else WAIT
    return table


def stopping_time(votes: np.ndarray, table: np.ndarray, tau: float = 0.5) -> tuple[int, int]:
    """Number of votes at which the rule first calls, and the call. `votes` holds all N
    votes of the proposal in order of arrival."""
    N = len(votes)
    yes = np.cumsum(votes)
    n = np.arange(1, N + 1)
    calls = table[yes[:-1], n[:-1] - yes[:-1]]
    hit = np.flatnonzero(calls != WAIT)
    if len(hit):
        return int(hit[0]) + 1, int(calls[hit[0]])
    return N, ACCEPT if yes[-1] > tau * N + 1e-9 else REJECT


# --------------------------------------------------------------------------------------
# The cost of one decision
# --------------------------------------------------------------------------------------


def curve_cost(delta: float, r: float, tau: float = 0.5, sigma: float | None = None) -> float:
    """Turnout at which a full-membership margin delta is decided by the curve rule.

    sigma None: a lead equal to delta clears the curve when turnout exceeds this value.
    sigma given: turnout by which the rule is guaranteed to have called when |rho| <= r
    at every moment.
    """
    s = math.sqrt(tau * (1 - tau))
    a = r * s if sigma is None else r * (s + sigma)
    return a * a / (a * a + delta * delta)


def rule_limit_credibility(f: float, xbar: float, c: float = 10.0, tau: float = 0.5) -> float:
    """Credibility of acceptance under the recommended rule in a large community:
    P(theta > tipping non-voter mean), theta ~ Beta(1 + c f xbar, 1 + c f (1 - xbar))."""
    tipping = (tau - f * xbar) / (1 - f)
    if tipping < 0:
        return 1.0
    if tipping >= 1:
        return 0.0
    return float(stats.beta.sf(tipping, 1 + c * f * xbar, 1 + c * f * (1 - xbar)))


def rule_cost(delta: float, c: float = 10.0, alpha: float = 0.10, tau: float = 0.5) -> float:
    """Smallest turnout at which a lead equal to delta has quorum under the recommended
    rule in a large community (grid of 1e-4)."""
    for f in np.arange(1e-4, 1.0, 1e-4):
        if rule_limit_credibility(float(f), tau + delta, c, tau) >= 1 - alpha:
            return float(f)
    return 1.0


def rule_backed_margin(q: float, c: float = 10.0, alpha: float = 0.10, tau: float = 0.5) -> float:
    """Smallest lead that has quorum under the recommended rule at turnout q in a large
    community (grid of 1e-4): the margin above which a fixed quorum q is backed."""
    for delta in np.arange(1e-4, 1 - tau, 1e-4):
        if rule_limit_credibility(q, tau + float(delta), c, tau) >= 1 - alpha:
            return float(delta)
    return 1 - tau


def defect_correlations(votes: np.ndarray) -> np.ndarray:
    """rho after n = 1..N-1 votes for one arrival order of yes/no votes."""
    N = len(votes)
    mu = votes.mean()
    sigma = math.sqrt(mu * (1 - mu))
    n = np.arange(1, N)
    xbar = np.cumsum(votes)[:-1] / n
    f = n / N
    return (xbar - mu) / (sigma * np.sqrt((1 - f) / f))


def check_cost_bound(rng: np.random.Generator, N: int = 400, r: float = 0.2,
                     tau: float = 0.5, wanted: int = 4000) -> dict:
    """Among random arrival orders that keep |rho| <= r throughout, the curve rule is
    never wrong and has called by turnout a^2/(a^2+Delta^2), a = r (s + sigma)."""
    s = math.sqrt(tau * (1 - tau))
    table = curve_table(N, r, tau)
    kept = wrong = late = tried = 0
    ratio = []
    while kept < wanted:
        tried += 1
        M = int(rng.integers(1, N))                  # members in favour, not unanimous
        votes = np.zeros(N, dtype=int)
        votes[:M] = 1
        rng.shuffle(votes)
        mu = M / N
        if abs(mu - tau) < 1e-12 or np.abs(defect_correlations(votes)).max() > r:
            continue
        kept += 1
        T, call = stopping_time(votes, table, tau)
        wrong += (call == ACCEPT) != (mu > tau)
        a = r * (s + math.sqrt(mu * (1 - mu)))
        bound = min(math.floor(N * a * a / (a * a + (mu - tau) ** 2)) + 1, N)
        late += T > bound
        ratio.append(T / bound)
    return {"N": N, "r": r, "orders tried": tried, "orders within the bound": kept,
            "wrong calls": wrong, "calls later than the guaranteed turnout": late,
            "mean T / guaranteed": round(float(np.mean(ratio)), 3)}


# --------------------------------------------------------------------------------------
# Allocation of a budget of votes across proposals
# --------------------------------------------------------------------------------------


def water_level(T: np.ndarray, B: int) -> int:
    """Largest n with sum_j min(T_j, n) <= B (the level of the level theorem)."""
    lo, hi = 0, int(T.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if int(np.minimum(T, mid).sum()) <= B:
            lo = mid
        else:
            hi = mid - 1
    return lo


def level_attention(T: np.ndarray, B: int, rng: np.random.Generator | None = None):
    """Each vote goes to an open proposal with the fewest votes (ties at random if rng is
    given, else lowest index); proposal j closes at its T_j-th vote.

    Returns votes received, decided flags, and the vote number at which each proposal was
    decided (0 if not decided)."""
    J = len(T)
    got = np.zeros(J, dtype=int)
    done = np.zeros(J, dtype=bool)
    when = np.zeros(J, dtype=int)
    for v in range(1, B + 1):
        open_idx = np.flatnonzero(~done)
        if len(open_idx) == 0:
            break
        cand = open_idx[got[open_idx] == got[open_idx].min()]
        j = int(rng.choice(cand)) if rng is not None else int(cand[0])
        got[j] += 1
        if got[j] == T[j]:
            done[j] = True
            when[j] = v
    return got, done, when


def check_level_theorem(trials: int, rng: np.random.Generator) -> dict:
    bad = 0
    for _ in range(trials):
        J = int(rng.integers(1, 13))
        N = int(rng.integers(2, 41))
        T = rng.integers(1, N + 1, size=J)
        B = int(rng.integers(0, int(T.sum()) + 5))
        got, done, _ = level_attention(T, B, rng)
        if B >= T.sum():
            ok = done.all() and got.sum() == T.sum()
        else:
            lvl = water_level(T, B)
            ok = (done[T <= lvl].all()
                  and (got[done] == T[done]).all()
                  and np.isin(got[~done], (lvl, lvl + 1)).all()
                  and not done[T > lvl + 1].any()
                  and got.sum() == B)
        bad += not ok
    return {"trials": trials, "violations": bad}


def check_fixed_quorum_comparison(trials: int, rng: np.random.Generator) -> dict:
    bad = 0
    for _ in range(trials):
        J = int(rng.integers(1, 13))
        N = int(rng.integers(2, 41))
        nq = int(rng.integers(1, N + 1))
        T = rng.integers(1, N + 1, size=J)
        B = J * nq
        got, done, _ = level_attention(T, B, rng)
        S = int(np.maximum(nq - T, 0).sum())
        J_open = int((T > nq).sum())
        ok = done[T <= nq].all()
        if J_open > 0:
            ok = ok and (done | (got >= nq + S // J_open))[T > nq].all()
        bad += not ok
    return {"trials": trials, "violations": bad}


def check_waiting_bound(trials: int, rng: np.random.Generator) -> dict:
    bad, worst = 0, 0.0
    for _ in range(trials):
        J = int(rng.integers(1, 13))
        T = rng.integers(1, 41, size=J)
        _, done, when = level_attention(T, int(T.sum()), rng)
        level_total = int(when.sum())
        best_total = int(np.cumsum(np.sort(T)).sum())
        bad += not (done.all() and best_total <= level_total <= 2 * best_total - int(T.sum()))
        worst = max(worst, level_total / best_total)
    return {"trials": trials, "violations": bad, "largest ratio seen": round(worst, 4)}


# --------------------------------------------------------------------------------------
# Illustration: a community of 100 with 20 open proposals
# --------------------------------------------------------------------------------------


def draw_proposals(rng: np.random.Generator, J: int, N: int):
    """Support uniform on 0..N (the prior of the random-arrival proposition), votes in
    uniformly random order."""
    M = rng.integers(0, N + 1, size=J)
    votes = np.zeros((J, N), dtype=int)
    for j in range(J):
        votes[j, :M[j]] = 1
        rng.shuffle(votes[j])
    return M, votes


def illustration(rng: np.random.Generator, table: np.ndarray, J: int = 20, q: float = 0.3,
                 tau: float = 0.5, reps: int = 10000) -> dict:
    """The same J n_q votes under a fixed quorum q and under `table` with early closing."""
    N = table.shape[0] - 1
    nq = math.ceil(q * N)
    B = J * nq
    keys = ("fixed: backed by the rule", "fixed: wrong", "stat: decided", "stat: wrong",
            "stat: votes used", "votes on a proposal still open", "votes saved S",
            "votes to decide all")
    out = {k: [] for k in keys}
    for _ in range(reps):
        M, votes = draw_proposals(rng, J, N)
        passes = M > tau * N
        T = np.zeros(J, dtype=int)
        call = np.zeros(J, dtype=int)
        backed = fixed_wrong = 0
        for j in range(J):
            T[j], call[j] = stopping_time(votes[j], table, tau)
            y = int(votes[j, :nq].sum())
            backed += table[y, nq - y] != WAIT
            fixed_wrong += (y > tau * nq) != passes[j]
        got, done, _ = level_attention(T, B, rng)
        out["fixed: backed by the rule"].append(backed)
        out["fixed: wrong"].append(fixed_wrong)
        out["stat: decided"].append(done.sum())
        out["stat: wrong"].append(((call == ACCEPT) != passes)[done].sum())
        out["stat: votes used"].append(got.sum())
        out["votes on a proposal still open"].append(got[~done].mean() if (~done).any() else np.nan)
        out["votes saved S"].append(np.maximum(nq - T, 0).sum())
        out["votes to decide all"].append(T.sum())
    res = {"J": J, "N": N, "n_q": nq, "budget": B}
    for k, v in out.items():
        v = np.asarray(v, dtype=float)
        res[k] = round(float(np.nanmean(v)), 3) if not np.isnan(v).all() else None
    for k in ("stat: decided", "stat: wrong"):
        res[k + " (se)"] = round(float(np.std(out[k]) / math.sqrt(reps)), 4)
    res["share of periods in which the budget decides everything"] = round(
        float(np.mean(np.array(out["votes to decide all"]) <= B)), 3)
    return res


def exact_fixed_quorum(table: np.ndarray, q: float, J: int = 20, tau: float = 0.5) -> dict:
    """Exact expectations for J proposals under a fixed quorum q, support uniform on
    0..N and random arrival: the tally at n_q votes is hypergeometric."""
    N = table.shape[0] - 1
    nq = math.ceil(q * N)
    y = np.arange(nq + 1)
    called = table[y, nq - y] != WAIT
    wrong = backed = 0.0
    for M in range(N + 1):
        pmf = stats.hypergeom.pmf(y, N, M, nq)
        backed += pmf[called].sum()
        wrong += pmf[(y > tau * nq) != (M > tau * N)].sum()
    return {"n_q": nq, "backed by the rule": round(float(J * backed / (N + 1)), 3),
            "wrong": round(float(J * wrong / (N + 1)), 3)}


def exact_rule_cost(table: np.ndarray, J: int = 20, tau: float = 0.5) -> dict:
    """Exact expected votes to decide all J proposals, and expected wrong decisions when
    all are decided, support uniform on 0..N and random arrival (dynamic programming of
    paper_tables.live_watching)."""
    import paper_tables as pt
    N = table.shape[0] - 1
    rows = [pt.live_watching(N, M, table, majority=tau) for M in range(N + 1)]
    return {"votes to decide all": round(J * float(np.mean([r["votes"] for r in rows])), 1),
            "wrong when all are decided": round(J * float(np.mean([r["wrong"] for r in rows])), 3)}


# --------------------------------------------------------------------------------------
# Steering: which open proposal gets the next vote
# --------------------------------------------------------------------------------------


def remaining_table(table: np.ndarray, tau: float = 0.5) -> np.ndarray:
    """remaining[Y, Z]: votes still needed if the present yes share holds (rounded to
    whole votes), found by walking the tally forward along that share."""
    N = table.shape[0] - 1
    rem = np.zeros((N + 1, N + 1))
    for yes in range(N + 1):
        for no in range(N + 1 - yes):
            n = yes + no
            if n == 0:
                rem[yes, no] = N
                continue
            more = N - n
            for n2 in range(n, N):
                y2 = min(int(round(n2 * yes / n)), n2)
                if table[y2, n2 - y2] != WAIT:
                    more = n2 - n
                    break
            rem[yes, no] = more
    return rem


def run_policy(policy: str, votes: np.ndarray, T: np.ndarray, rem: np.ndarray, tau: float,
               rng: np.random.Generator, warmup: int = 5) -> np.ndarray:
    """Vote number at which each proposal is decided, with no limit on the budget.

    level       each vote to an open proposal with the fewest votes
    random      each vote to an open proposal chosen uniformly at random
    nearest     after `warmup` votes each, to the open proposal with the fewest votes
                still needed if its present lead holds
    contested   after `warmup` votes each, to the open proposal with the most votes still
                needed if its present lead holds
    uncertain   after `warmup` votes each, to the open proposal with the smallest
                sqrt(n) |lead|, the index of the thresholding-bandit algorithm of
                Locatelli, Gutzeit and Carpentier (2016) with zero tolerance
    clairvoyant lowest cost first (needs the future; a lower bound for every policy)
    """
    J = len(T)
    got = np.zeros(J, dtype=int)
    Y = np.zeros(J, dtype=int)
    done = np.zeros(J, dtype=bool)
    when = np.zeros(J, dtype=int)
    order = np.argsort(T, kind="stable")
    v = 0
    while not done.all():
        open_idx = np.flatnonzero(~done)
        if policy == "clairvoyant":
            j = int(order[np.argmax(~done[order])])
        elif policy == "random":
            j = int(rng.choice(open_idx))
        elif policy == "level" or got[open_idx].min() < warmup:
            j = int(rng.choice(open_idx[got[open_idx] == got[open_idx].min()]))
        elif policy == "uncertain":
            idx = np.sqrt(got[open_idx]) * np.abs(Y[open_idx] / got[open_idx] - tau)
            j = int(rng.choice(open_idx[idx == idx.min()]))
        else:
            need = rem[Y[open_idx], got[open_idx] - Y[open_idx]]
            pick = need.min() if policy == "nearest" else need.max()
            j = int(rng.choice(open_idx[need == pick]))
        Y[j] += votes[j, got[j]]
        got[j] += 1
        v += 1
        if got[j] == T[j]:
            done[j] = True
            when[j] = v
    return when


POLICIES = ("level", "random", "nearest", "contested", "uncertain", "clairvoyant")


def steering(rng: np.random.Generator, table: np.ndarray, J: int = 20, tau: float = 0.5,
             reps: int = 1500, budgets: tuple[int, ...] = (600,)) -> dict:
    N = table.shape[0] - 1
    rem = remaining_table(table, tau)
    wait = {p: [] for p in POLICIES}
    decided = {p: {b: [] for b in budgets} for p in POLICIES}
    for _ in range(reps):
        _, votes = draw_proposals(rng, J, N)
        T = np.array([stopping_time(votes[j], table, tau)[0] for j in range(J)])
        for p in POLICIES:
            when = run_policy(p, votes, T, rem, tau, rng)
            wait[p].append(when.mean())
            for b in budgets:
                decided[p][b].append((when <= b).sum())
    out = {}
    for p in POLICIES:
        out[p] = {"mean wait (votes)": round(float(np.mean(wait[p])), 1),
                  "relative to clairvoyant": round(float(np.mean(wait[p]) / np.mean(wait["clairvoyant"])), 2)}
        out[p].update({f"decided within {b} votes": round(float(np.mean(decided[p][b])), 2)
                       for b in budgets})
    return out


# --------------------------------------------------------------------------------------


def main() -> int:
    rng = np.random.default_rng(20261225)
    print("1. Exact checks on random instances")
    a = check_level_theorem(20000, rng)
    b = check_fixed_quorum_comparison(20000, rng)
    w = check_waiting_bound(20000, rng)
    print("   level theorem           ", a)
    print("   fixed-quorum comparison ", b)
    print("   waiting-time bound      ", w)

    print("2. The cost of one decision (share of members, simple majority)")
    d = check_cost_bound(rng)
    print("   curve rule on orders within the bound:", d)
    margins = (0.05, 0.10, 0.20, 0.30, 0.50)
    print("   margin (points):          " + "  ".join(f"{int(100 * m):>5d}" for m in margins))
    for r in (0.1, 0.2, 0.3):
        print(f"   curve rule, r = {r}:       " + "  ".join(f"{100 * curve_cost(m, r):5.1f}" for m in margins))
    for c in (5.0, 10.0, 20.0, 40.0):
        print(f"   rule, c = {c:4.0f}, 90% level: " + "  ".join(f"{100 * rule_cost(m, c):5.1f}" for m in margins))
    print("   rule, c = 10, 95% level:  " + "  ".join(f"{100 * rule_cost(m, 10.0, 0.05):5.1f}" for m in margins))
    for r in (0.1, 0.2, 0.3):
        print(f"   curve rule, r = {r}: mean share when the margin is uniform on [0, 1/2]: "
              f"{100 * r * math.atan(1 / r):.1f}%;  margin a 30% fixed quorum is safe for: "
              f"{100 * r * 0.5 * math.sqrt(0.7 / 0.3):.1f} pts")
    grid = np.linspace(0.0005, 0.4995, 500)
    print("   rule, c = 10, 90%: mean share when the margin is uniform on [0, 1/2]: "
          f"{100 * np.mean([rule_cost(float(m)) for m in grid]):.1f}%")
    print("   rule, c = 10, 90%: margin above which a fixed quorum is backed: "
          + ", ".join(f"{int(100 * q)}% quorum: {100 * rule_backed_margin(q):.1f} pts" for q in (0.3, 0.4, 0.5)))
    print("   price of caution: r at which the curve rule costs what random arrival costs, "
          "alpha = 0.1: " + ", ".join(f"N = {N}: {math.sqrt(2 * math.log(10) / N):.3f}"
                                      for N in (100, 10_000)))

    table = rule_table(100)
    print("3. Illustration: 20 proposals, community of 100, the rule with c = 10 at 90%")
    print("   exact, rule:", exact_rule_cost(table))
    for q in (0.3, 0.5):
        print(f"   exact, {int(100 * q)}% fixed quorum:", exact_fixed_quorum(table, q))
        print(f"   simulated, same votes as a {int(100 * q)}% quorum:", illustration(rng, table, q=q))

    print("4. Steering policies, 20 proposals, community of 100, the rule with c = 10 at 90%")
    for p, row in steering(rng, table, budgets=(600, 1000)).items():
        print(f"   {p:12s}", row)

    ok = (a["violations"] == b["violations"] == w["violations"] == 0
          and d["wrong calls"] == 0 and d["calls later than the guaranteed turnout"] == 0)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
