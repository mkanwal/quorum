"""Delegation as individual predictions for non-voters: reference code for the model note.

Model (see delegation/delegation-note.tex). A member who has not voted stays a non-voter.
With probability ``gamma[i] * R[i, j]`` non-voter ``i`` votes as member ``j`` does; with the
remaining probability the vote is a draw from the common belief about non-voters (yes with
probability ``theta``), as in the working paper's rule. Votes are numbers in [0, 1].

Run ``python delegation.py`` to print every number quoted in the note (numpy and scipy only,
about four minutes).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------

def absorption(R: np.ndarray, gamma: np.ndarray, voted: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (U, V, A): indices of non-voters and voters, and the matrix A.

    ``A[i, j]`` is the probability that the delegation chain of non-voter ``U[i]`` ends at
    voter ``V[j]``. It is the smallest non-negative solution of
    ``A = Gamma R_UV + Gamma R_UU A``, computed by a direct solve when the system is
    non-singular and by iteration otherwise (a closed cycle of fully trusted delegations
    among non-voters), so no cycle-removal step is needed.
    """
    R = np.asarray(R, dtype=float)
    voted = np.asarray(voted, dtype=bool)
    U = np.flatnonzero(~voted)
    V = np.flatnonzero(voted)
    G = np.asarray(gamma, dtype=float)[U, None] * R[U]
    G_UU, G_UV = G[:, U], G[:, V]
    M = np.eye(len(U)) - G_UU
    if len(U) == 0 or len(V) == 0:
        return U, V, np.zeros((len(U), len(V)))
    if np.linalg.cond(M) < 1e12:
        A = np.linalg.solve(M, G_UV)
    else:
        A = np.zeros_like(G_UV)
        for _ in range(100_000):
            A_next = G_UV + G_UU @ A
            if np.max(np.abs(A_next - A)) < 1e-14:
                break
            A = A_next
        A = A_next
    return U, V, np.clip(A, 0.0, 1.0)


def prediction(R, gamma, voted, x) -> dict:
    """Guess ``d`` and coverage ``s`` of every non-voter, and delegated weight ``g`` of every voter.

    The predicted vote of non-voter i, given the common yes rate theta, is
    ``d[i] + (1 - s[i]) * theta``.
    """
    U, V, A = absorption(R, gamma, voted)
    x = np.asarray(x, dtype=float)
    d = A @ x[V]
    s = A.sum(axis=1)
    g = A.sum(axis=0)
    return {"U": U, "V": V, "A": A, "d": d, "s": s, "g": g,
            "G": float(s.sum()), "D": float(d.sum())}


# ---------------------------------------------------------------------------
# Credibility
# ---------------------------------------------------------------------------

def _theta_grid(yes: float, no: float, population: int, c: float, points: int = 400) -> np.ndarray:
    """Equal-probability grid for theta ~ Beta(1 + w yes, 1 + w no), w = c / population."""
    w = c / population
    q = (np.arange(points) + 0.5) / points
    return stats.beta.ppf(q, 1.0 + w * yes, 1.0 + w * no)


def credibility_exact(yes, no, population, d, s, c=10.0, majority=0.5, points=400) -> float:
    """Credibility of acceptance with delegation, non-voters independent given theta.

    Exact up to the theta grid: the number of outstanding yes votes is Poisson-binomial
    with probabilities ``d + (1 - s) theta``. Yes/no votes only.
    """
    d = np.asarray(d, dtype=float)
    s = np.asarray(s, dtype=float)
    K = len(d)
    theta = _theta_grid(yes, no, population, c, points)
    dist = np.zeros((points, K + 1))
    dist[:, 0] = 1.0
    for i in range(K):
        p = np.clip(d[i] + (1.0 - s[i]) * theta, 0.0, 1.0)[:, None]
        shifted = np.zeros_like(dist)
        shifted[:, 1:] = dist[:, :-1]
        dist = dist * (1.0 - p) + shifted * p
    need = int(np.floor(majority * population - yes)) + 1  # outstanding yes votes needed
    if need <= 0:
        return 1.0
    if need > K:
        return 0.0
    return float(dist[:, need:].sum(axis=1).mean())


def credibility_normal(yes, no, population, d, s, c=10.0, majority=0.5, points=200,
                       extra_variance=None) -> float:
    """Normal approximation to :func:`credibility_exact` (continuity corrected).

    ``extra_variance`` may be a function of theta returning variance to add, for example
    the shared-delegate term of the note.
    """
    d = np.asarray(d, dtype=float)
    s = np.asarray(s, dtype=float)
    theta = _theta_grid(yes, no, population, c, points)
    u = 1.0 - s
    mean = d.sum() + u.sum() * theta
    var = (d * (1 - d)).sum() + (u * (1 - 2 * d)).sum() * theta - (u * u).sum() * theta ** 2
    if extra_variance is not None:
        var = var + extra_variance(theta)
    need = np.floor(majority * population - yes) + 1
    sd = np.sqrt(np.maximum(var, 0.0))
    z = (need - 0.5 - mean) / np.where(sd > 0, sd, 1.0)
    tail = np.where(sd > 0, stats.norm.sf(z), (mean >= need - 0.5).astype(float))
    return float(tail.mean())


def rule_credibility(yes, no, population, c=10.0, majority=0.5) -> float:
    """The working paper's rule (no delegation): Beta-binomial tail."""
    K = int(round(population - yes - no))
    need = int(np.floor(majority * population - yes))
    w = c / population
    return float(stats.betabinom.sf(need, K, 1.0 + w * yes, 1.0 + w * no))


# ---------------------------------------------------------------------------
# Trust from past agreement
# ---------------------------------------------------------------------------

def trust_posterior_mean(agree: np.ndarray, chance: np.ndarray, prior=(1.0, 3.0), points=2001) -> float:
    """Posterior mean of the trust gamma of one member.

    On past proposal t the member voted in person; ``agree[t]`` says whether the vote matched
    the delegates' guess and ``chance[t]`` is the probability that a draw from the common
    belief gives the vote the member actually cast. Likelihood of one proposal:
    ``gamma * agree + (1 - gamma) * chance``. The prior is Beta(prior); its mean is the trust
    of a member with no history.
    """
    grid = (np.arange(points) + 0.5) / points
    logp = stats.beta.logpdf(grid, *prior)
    for a, q in zip(np.asarray(agree, dtype=float), np.asarray(chance, dtype=float)):
        logp = logp + np.log(grid * a + (1.0 - grid) * q)
    p = np.exp(logp - logp.max())
    return float((grid * p).sum() / p.sum())


# ---------------------------------------------------------------------------
# Checks and the numbers quoted in the note
# ---------------------------------------------------------------------------

def check_draft_example() -> None:
    """The five-member network of the 2018 delegation draft, in the note's terms."""
    R = np.zeros((5, 5))
    R[1, 0], R[1, 3] = 0.75, 0.25
    R[2, 3] = 1.0
    R[3, 1], R[3, 2], R[3, 4] = 0.40, 0.40, 0.20
    voted = np.array([True, False, True, False, False])
    x = np.array([(0.7 + 1) / 2, 0, (-0.4 + 1) / 2, 0, 0])  # scores 0.7 and -0.4 on [-1, 1]
    print("== Draft example (members M1..M5; M1 and M3 voted) ==")
    for trust in (1.0, 0.7):
        out = prediction(R, np.full(5, trust), voted, x)
        for k, i in enumerate(out["U"]):
            print(f"  trust {trust}: M{i + 1} guess d = {out['d'][k]:.4f}, coverage s = {out['s'][k]:.4f}, "
                  f"score scale at theta = 1/2: {2 * (out['d'][k] + (1 - out['s'][k]) * 0.5) - 1:+.4f}")
        print(f"  trust {trust}: delegated weight of M1, M3 = {np.round(out['g'], 4)}, covered G = {out['G']:.4f}")
    # the draft's singular example: M1 and M3 delegate to each other, nobody in the cycle votes
    R = np.zeros((4, 4))
    R[0, 2] = 1.0
    R[2, 0] = 1.0
    R[1, 2], R[1, 3] = 0.3, 0.7
    out = prediction(R, np.ones(4), np.array([False, False, False, True]), np.array([0, 0, 0, 1.0]))
    print("  cycle example, full trust: coverage =", np.round(out["s"], 4), "guess =", np.round(out["d"], 4))


def simulate_one_hop(m, x_delegate, gamma, theta, shared, runs, rng) -> np.ndarray:
    """Outstanding yes votes when non-voters each follow one voting delegate.

    ``m[j]`` followers of delegate j with vote ``x_delegate[j]``; a follower copies the
    delegate with probability gamma and otherwise draws from Bernoulli(theta). With
    probability ``shared`` all followers of a delegate share one copy-or-not draw.
    """
    total = np.zeros(runs)
    for mj, xj in zip(m, x_delegate):
        common = rng.random((runs, 1)) < gamma
        own = rng.random((runs, mj)) < gamma
        use_common = rng.random((runs, 1)) < shared
        copy = np.where(use_common, common, own)
        draws = rng.random((runs, mj)) < theta
        total += np.where(copy, xj, draws).sum(axis=1)
    return total


def check_moments(rng) -> None:
    print("== Mean and variance given theta, one hop (formula against simulation) ==")
    m = np.array([40, 25, 10, 5])
    xd = np.array([1.0, 0.0, 1.0, 1.0])
    gamma, theta, runs = 0.6, 0.35, 400_000
    p = gamma * np.repeat(xd, m) + (1 - gamma) * theta
    for shared in (0.0, 0.5):
        sim = simulate_one_hop(m, xd, gamma, theta, shared, runs, rng)
        mean = p.sum()
        var = (p * (1 - p)).sum() + shared * gamma * (1 - gamma) * ((xd - theta) ** 2 * m * (m - 1)).sum()
        print(f"  shared = {shared}: mean {mean:.3f} (sim {sim.mean():.3f}), "
              f"variance {var:.2f} (sim {sim.var():.2f})")
    # a silent delegate: non-voter with m followers and no delegate of their own
    mfol, runs = 30, 400_000
    hub = rng.random(runs) < theta
    copy = rng.random((runs, mfol)) < gamma
    own = rng.random((runs, mfol)) < theta
    S = hub + np.where(copy, hub[:, None], own).sum(axis=1)
    var_formula = theta * (1 - theta) * ((1 + gamma * mfol) ** 2 + mfol * (1 - gamma ** 2))
    print(f"  silent delegate with {mfol} followers: mean {(1 + mfol) * theta:.3f} (sim {S.mean():.3f}), "
          f"variance {var_formula:.2f} (sim {S.var():.2f}), "
          f"without delegation {(1 + mfol) * theta * (1 - theta):.2f}")


def example_table(rng) -> None:
    print("== Example: N = 1000, c = 10, tally 120 yes to 80 no, level 0.9 ==")
    N, Y, Z, c = 1000, 120, 80, 10.0
    K = N - Y - Z
    print(f"  no delegation: paper rule {rule_credibility(Y, Z, N, c):.4f}, "
          f"this code exact {credibility_exact(Y, Z, N, np.zeros(K), np.zeros(K), c):.4f}, "
          f"normal {credibility_normal(Y, Z, N, np.zeros(K), np.zeros(K), c):.4f}")
    theta = _theta_grid(Y, Z, N, c, 4000)
    print(f"  common belief theta: mean {theta.mean():.4f}, sd {theta.std():.4f}")
    for share, gamma in ((0.4, 0.5), (0.4, 0.8), (0.8, 0.8)):
        n_del = int(round(share * K))
        yes_guess = int(round(0.6 * n_del))            # guesses split like the tally
        d = np.zeros(K)
        s = np.zeros(K)
        d[:yes_guess] = gamma
        s[:n_del] = gamma
        G = s.sum()
        mean_full = (Y + d.sum() + (K - G) * theta.mean()) / N
        sd_common = (K - G) * theta.std() / N
        print(f"  {share:.0%} of non-voters delegate, trust {gamma}: covered G = {G:.0f} of {K}, "
              f"predicted full result {mean_full:.4f}, sd from common belief {sd_common:.4f}, "
              f"credibility exact {credibility_exact(Y, Z, N, d, s, c):.4f}, "
              f"normal {credibility_normal(Y, Z, N, d, s, c):.4f}")
    # concentration: same coverage, but the delegating non-voters follow few delegates and
    # followers of one delegate deviate together with probability `shared`
    runs = 200_000
    th = rng.beta(1 + c * Y / N, 1 + c * Z / N, size=runs)
    cases = ((0.5, "32 delegates of 10 followers (19 yes, 13 no)", [10] * 32, [1.0] * 19 + [0.0] * 13),
             (0.5, "5 delegates of 64 followers (3 yes, 2 no)", [64] * 5, [1.0] * 3 + [0.0] * 2),
             (0.8, "64 delegates of 10 followers (38 yes, 26 no)", [10] * 64, [1.0] * 38 + [0.0] * 26),
             (0.8, "5 delegates of 128 followers (3 yes, 2 no)", [128] * 5, [1.0] * 3 + [0.0] * 2))
    for gamma, label, m, xd in cases:
        n_del = sum(m)
        for shared in (0.0, 0.5, 1.0):
            S = np.zeros(runs)
            for mj, xj in zip(m, xd):
                common = rng.random(runs) < gamma
                use_common = rng.random(runs) < shared
                k_copy = np.where(use_common, common * mj, rng.binomial(mj, gamma, size=runs))
                S += k_copy * xj + rng.binomial(mj - k_copy, th)
            S += rng.binomial(K - n_del, th)
            cred = np.mean(Y + S > 0.5 * N)
            print(f"  trust {gamma}, {label}, shared deviation {shared}: credibility {cred:.4f}, "
                  f"sd of full result {((Y + S) / N).std():.4f}")


def sequential_test(rng, N=100, runs=1000, c=10.0, level=0.9) -> None:
    """Votes needed and wrong calls when the tally is watched after every vote.

    The community is generated by the model itself: member k > 0 names one earlier member
    as delegate and, with probability gamma_true, votes as that delegate does; otherwise the
    vote is a draw from Bernoulli(theta). Votes then arrive in random order.
    """
    print(f"== Watching the tally after every vote: N = {N}, c = {c}, level {level}, {runs} communities each ==")
    for gamma_true in (0.6, 0.0):
        results = {g: [] for g in (0.0, 0.3, 0.6, 0.95)}
        for _ in range(runs):
            theta = rng.uniform(0.35, 0.65)
            delegate = np.zeros(N, dtype=int)
            x = np.zeros(N)
            x[0] = rng.random() < theta
            for k in range(1, N):
                # preferential choice among earlier members: some delegates collect many followers
                delegate[k] = rng.integers(0, k) if rng.random() < 0.5 else delegate[rng.integers(1, k)] if k > 1 else 0
                x[k] = x[delegate[k]] if rng.random() < gamma_true else float(rng.random() < theta)
            R = np.zeros((N, N))
            R[np.arange(1, N), delegate[1:]] = 1.0
            truth = x.sum() > 0.5 * N
            order = rng.permutation(N)
            for g_model in results:
                voted = np.zeros(N, dtype=bool)
                call = None
                for n, i in enumerate(order[:-1], start=1):
                    voted[i] = True
                    Y = x[voted].sum()
                    if g_model == 0.0:
                        cred = rule_credibility(Y, n - Y, N, c)
                    else:
                        out = prediction(R, np.full(N, g_model), voted, x)
                        cred = credibility_normal(Y, n - Y, N, out["d"], out["s"], c, points=100)
                    if cred >= level or cred <= 1 - level:
                        call = (n, (cred >= level) == truth)
                        break
                results[g_model].append(call if call is not None else (N, True))
        for g_model, calls in results.items():
            votes = np.array([v for v, _ in calls])
            wrong = np.array([not ok for _, ok in calls])
            se = np.sqrt(wrong.mean() * (1 - wrong.mean()) / len(wrong))
            print(f"  true trust {gamma_true}, rule trust {g_model}: mean votes at the call {votes.mean():5.1f}, "
                  f"wrong calls {wrong.sum()} of {len(wrong)} ({wrong.mean():.3f}, s.e. {se:.3f})")


def check_trust_learning(rng) -> None:
    print("== Trust from past agreement (30 past votes in person, 2000 members) ==")
    for gamma_true in (0.0, 0.6):
        est, raw, expected = [], [], []
        for _ in range(2000):
            theta = rng.uniform(0.2, 0.8, size=30)
            guess = rng.random(30) < theta                 # delegate votes like a typical member
            copy = rng.random(30) < gamma_true
            vote = np.where(copy, guess, rng.random(30) < theta)
            agree = vote == guess
            chance = np.where(vote, theta, 1 - theta)
            est.append(trust_posterior_mean(agree, chance))
            raw.append(agree.mean())
            expected.append(np.where(guess, theta, 1 - theta).mean())  # agreement expected by chance
        corrected = (np.mean(raw) - np.mean(expected)) / (1 - np.mean(expected))
        print(f"  true trust {gamma_true}: raw agreement rate {np.mean(raw):.3f}, by chance {np.mean(expected):.3f}, "
              f"chance-corrected {corrected:.3f}, posterior mean trust {np.mean(est):.3f} (no history: 0.250)")


if __name__ == "__main__":
    rng = np.random.default_rng(20261225)
    check_draft_example()
    check_moments(rng)
    example_table(rng)
    check_trust_learning(rng)
    sequential_test(rng)
