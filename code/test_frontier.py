"""Tests for frontier.py. Run with ``pytest test_frontier.py``."""

import itertools

import numpy as np
import pytest

import frontier as fr

N = 100


@pytest.fixture(scope="module")
def tables():
    C_sample, C_ours = fr.credibility(N, N), fr.credibility(N, 10.0)
    return {"sample": fr.level_table(C_sample, 0.10), "audit": fr.audit_table(N, 0.10),
            "ours": fr.level_table(C_ours, 0.10), "fixed 30": fr.fixed_quorum_table(N, 30),
            "fixed 50": fr.fixed_quorum_table(N, 50), "early 30": fr.early_closing_table(N, 30),
            "early 50": fr.early_closing_table(N, 50), "absolute": fr.absolute_majority_table(N)}


@pytest.fixture(scope="module")
def front():
    return fr.frontier(N, np.geomspace(1e-7, 0.5, 141))


def test_positions_match_the_paper(tables):
    """Section 4 and Figure 5 of the paper: 7.1% after 9 votes, 0.3% after 31 and 40
    votes, 0.78 of 20 wrong for a fixed 50% quorum."""
    expect = {"sample": (9.47, 0.0706), "audit": (30.69, 0.0034), "ours": (39.84, 0.0031),
              "fixed 50": (50.0, 0.0392), "fixed 30": (30.0, 0.0598)}
    for name, (votes, wrong) in expect.items():
        a, e = fr.performance(tables[name])
        assert a == pytest.approx(votes, abs=0.01) and e == pytest.approx(wrong, abs=1e-4)
    assert 20 * fr.performance(tables["fixed 50"])[1] == pytest.approx(0.78, abs=0.005)


def test_no_rule_beats_the_frontier(tables, front):
    """Every rule lies on or above the frontier: for each price, no rule has a smaller
    value of wrong calls + price * votes than the optimal rule."""
    best = front[:, 2] + front[:, 0] * front[:, 1]
    C_sample = fr.credibility(N, N)
    candidates = list(tables.values())
    candidates += [fr.level_table(C_sample, a) for a in (0.3, 0.03, 0.003)]
    candidates += [fr.level_table(fr.credibility(N, c), a) for c in (2.0, 20.0) for a in (0.2, 0.02)]
    candidates += [fr.curve_table(N, r) for r in (0.1, 0.2, 0.3)]
    for t in candidates:
        a, e = fr.performance(t)
        assert (e + front[:, 0] * a >= best - 1e-12).all()


def test_headline_distances(tables, front):
    a, e = fr.performance(tables["ours"])
    assert fr.frontier_votes_at(front, e) == pytest.approx(30.0, abs=0.1)       # 40 votes spent
    assert 100 * fr.frontier_error_at(front, a) == pytest.approx(0.016, abs=0.002)
    a, e = fr.performance(tables["fixed 50"])
    assert fr.frontier_votes_at(front, e) == pytest.approx(14.4, abs=0.1)       # 50 votes spent
    a, e = fr.performance(tables["fixed 30"])
    assert fr.frontier_votes_at(front, e) == pytest.approx(10.6, abs=0.1)       # 30 votes spent
    assert 100 * fr.frontier_error_at(front, a) == pytest.approx(0.31, abs=0.01)
    a, e = fr.performance(tables["audit"])
    assert fr.frontier_votes_at(front, e) == pytest.approx(29.5, abs=0.1)       # 30.7 votes spent


def test_backward_induction_is_optimal_small():
    """N = 4: compare with every deterministic rule on the tallies."""
    n = 4
    tallies = [(y, k - y) for k in range(1, n) for y in range(k + 1)]
    price = 0.03
    table, _ = fr.bayes_table(n, price)
    a, e = fr.performance(table)
    best = np.inf
    for calls in itertools.product((fr.ACCEPT, fr.REJECT, fr.WAIT), repeat=len(tallies)):
        t = np.zeros((n + 1, n + 1), dtype=int)
        for (y, z), call in zip(tallies, calls):
            t[y, z] = call
        a2, e2 = fr.performance(t)
        best = min(best, e2 + price * a2)
    assert table[0, 0] == fr.WAIT
    assert e + price * a == pytest.approx(best, abs=1e-12)


def test_optimal_rules_are_credibility_thresholds():
    """At every number of votes the optimal rule stops exactly where the credibility is
    extreme enough, wastes no vote and never rewards staying home."""
    C = fr.credibility(N, N)
    for price in np.geomspace(1e-7, 0.3, 25):
        table, level = fr.bayes_table(N, price, C=C)
        assert fr.stops_by_credibility_alone(table, C)
        assert fr.is_participation_monotone(table)
        assert fr.wasted(table) == 0
        for n in range(1, N):
            y = np.arange(n + 1)
            risk = np.minimum(C[y, n - y], 1 - C[y, n - y])
            assert ((table[y, n - y] != fr.WAIT) == (risk <= level[y, n - y])).all()


def test_local_search_recovers_the_optimum_under_random_order():
    price = 2.2e-4
    start = fr.level_table(fr.credibility(N, 10.0), 0.10)
    found = fr.local_search(start, price, (1.0,))
    a, e = fr.performance(found)
    a2, e2 = fr.performance(fr.bayes_table(N, price)[0])
    assert e + price * a == pytest.approx(e2 + price * a2, abs=1e-12)


def test_local_search_never_makes_a_rule_worse():
    price = 1e-3
    start = fr.level_table(fr.credibility(N, 10.0), 0.10)
    a0, e0 = fr.performance(start, fr.SELECTION)
    a1, e1 = fr.performance(fr.local_search(start, price, fr.SELECTION), fr.SELECTION)
    assert e1 + price * a1 <= e0 + price * a0


def test_early_closing_makes_the_same_calls_with_fewer_votes(tables):
    for q in ("30", "50"):
        for eagerness in ((1.0,), (2.0,), (0.25,)):
            w0, v0 = fr.evaluate(tables[f"fixed {q}"], eagerness)
            w1, v1 = fr.evaluate(tables[f"early {q}"], eagerness)
            assert np.allclose(w0, w1, atol=1e-12)
            assert (v1 <= v0 + 1e-12).all() and (v1 < v0 - 1).all()
    assert fr.performance(tables["early 50"])[0] == pytest.approx(34.85, abs=0.01)
    assert fr.performance(tables["early 30"])[0] == pytest.approx(20.98, abs=0.01)


def test_waste_and_monotonicity(tables):
    for name in ("sample", "audit", "ours", "early 30", "early 50", "absolute"):
        assert fr.wasted(tables[name]) == 0 and fr.is_participation_monotone(tables[name])
    for name in ("fixed 30", "fixed 50"):
        assert fr.wasted(tables[name]) > 0 and not fr.is_participation_monotone(tables[name])
    # the empty tally counts: a rule that accepts after a single vote against is not monotone
    bad = fr.absolute_majority_table(100).copy()
    bad[0, 1] = fr.ACCEPT
    assert not fr.is_participation_monotone(bad)


def _assumption(table, n, tau=0.5):
    """All sequences of n votes on which the tally never shows the wrong side in a region
    where the rule would call (the rule's assumption)."""
    keep = []
    for seq in itertools.product((0, 1), repeat=n):
        passes = sum(seq) > tau * n
        y = z = 0
        ok = True
        for v in seq[:-1]:
            y, z = y + v, z + 1 - v
            call = table[y, z]
            if (call == fr.ACCEPT and not passes) or (call == fr.REJECT and passes):
                ok = False
                break
        if ok:
            keep.append(seq)
    return keep


@pytest.mark.parametrize("n", [7, 10])
def test_fastest_rule_on_its_own_assumption(n):
    """Theorem 2 by enumeration: for a participation-monotone rule, after every history
    at which the rule has not called there are two worlds inside its assumption that
    continue the history, one passing and one failing. So no rule that is never wrong on
    the assumption can call earlier."""
    checked = 0
    for table in (fr.level_table(fr.credibility(n, 5.0), 0.2), fr.curve_table(n, 0.4),
                  fr.absolute_majority_table(n), fr.early_closing_table(n, n - 2)):
        assert fr.is_participation_monotone(table)
        worlds = _assumption(table, n)
        prefixes = {}
        for seq in worlds:
            passes = sum(seq) > 0.5 * n
            y = z = 0
            for k, v in enumerate(seq[:-1]):
                y, z = y + v, z + 1 - v
                if table[y, z] != fr.WAIT:
                    break
                prefixes.setdefault(seq[:k + 1], set()).add(passes)
        assert all(kinds == {True, False} for kinds in prefixes.values())
        checked += len(prefixes)
        # and the rule itself is never wrong on its assumption
        for seq in worlds:
            passes = sum(seq) > 0.5 * n
            y = z = 0
            for v in seq[:-1]:
                y, z = y + v, z + 1 - v
                if table[y, z] != fr.WAIT:
                    assert (table[y, z] == fr.ACCEPT) == passes
                    break
    assert checked > 20


def test_fixed_quorum_is_not_fastest_on_its_assumption():
    """After 4 votes in favour and none against, a quorum of 6 will accept whatever the
    next two votes are, and waits anyway."""
    table = fr.fixed_quorum_table(8, 6)
    D = fr.determined_call(table)
    assert table[4, 0] == fr.WAIT and D[4, 0] == fr.ACCEPT
    assert table[0, 3] == fr.WAIT and D[0, 3] == fr.REJECT


def test_more_trusting_rules_stop_no_later():
    C = fr.credibility(N, 10.0)
    rng = np.random.default_rng(1)
    strict, loose = fr.level_table(C, 0.05), fr.level_table(C, 0.2)
    M = rng.integers(0, N + 1, size=400)
    votes = (rng.random((400, N)).argsort(1) < M[:, None]).astype(int)
    assert (fr.stopping_times(loose, votes) <= fr.stopping_times(strict, votes)).all()


def test_beliefs_of_the_rule_are_not_one_joint_distribution():
    assert not fr.is_coherent(12, 10.0)
    assert fr.is_coherent(12, 12.0)          # the random-sample rule is exact Bayes


def test_most_decided_matches_brute_force():
    rng = np.random.default_rng(2)
    for _ in range(300):
        T = rng.integers(1, 12, size=6)
        budget = int(rng.integers(0, 50))
        floor = int(rng.integers(0, 12))
        assert fr.most_decided(T, budget, floor) == fr.most_decided_brute(T, budget, floor)


def test_decided_falls_as_the_floor_rises():
    rng = np.random.default_rng(3)
    for _ in range(200):
        T = rng.integers(1, 100, size=20)
        level = fr.water_level(T, 600)
        d = [fr.most_decided(T, 600, m) for m in range(level + 1)]
        assert all(x >= 0 for x in d) and all(a >= b for a, b in zip(d, d[1:]))
        assert d[-1] >= int((T <= level).sum())


def test_selection_numbers(tables):
    a, e = fr.performance(tables["ours"], fr.SELECTION)
    assert a == pytest.approx(38.96, abs=0.01) and 100 * e == pytest.approx(2.01, abs=0.01)
    a, e = fr.performance(tables["audit"], fr.SELECTION)
    assert a == pytest.approx(29.48, abs=0.01) and 100 * e == pytest.approx(2.04, abs=0.01)
    # the audit rule at the 99% level spends our rule's votes and is wrong less often,
    # under random order and when supporters are twice as eager
    strict = fr.audit_table(N, 0.01)
    for eagerness in ((1.0,), (2.0,), fr.SELECTION):
        a_o, e_o = fr.performance(tables["ours"], eagerness)
        a_s, e_s = fr.performance(strict, eagerness)
        assert a_s <= a_o + 0.3 and e_s < 0.7 * e_o
