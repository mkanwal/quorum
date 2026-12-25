"""Tests for attention.py: the counting results on random instances, the cost bound, and
agreement of the rule table with the paper's live-watching table."""

import math

import numpy as np

import attention as att
import paper_tables as pt


def test_level_theorem_on_random_instances():
    assert att.check_level_theorem(3000, np.random.default_rng(1))["violations"] == 0


def test_same_votes_as_fixed_quorum_on_random_instances():
    assert att.check_fixed_quorum_comparison(3000, np.random.default_rng(2))["violations"] == 0


def test_waiting_bound_on_random_instances():
    res = att.check_waiting_bound(3000, np.random.default_rng(3))
    assert res["violations"] == 0 and res["largest ratio seen"] < 2


def test_waiting_bound_is_nearly_attained_for_equal_costs():
    T = np.full(40, 30)
    _, done, when = att.level_attention(T, int(T.sum()))
    best = int(np.cumsum(np.sort(T)).sum())
    assert done.all() and 1.9 * best < when.sum() <= 2 * best - T.sum()


def test_cost_bound_under_the_correlation_bound():
    res = att.check_cost_bound(np.random.default_rng(4), N=200, r=0.25, wanted=300)
    assert res["wrong calls"] == 0 and res["calls later than the guaranteed turnout"] == 0


def test_curve_cost_closed_form():
    # a lead equal to the margin clears the curve exactly above the stated turnout
    r, tau, delta = 0.2, 0.5, 0.1
    f = att.curve_cost(delta, r, tau)
    assert math.isclose(f, 0.5)
    s = math.sqrt(tau * (1 - tau))
    assert math.isclose(delta, r * s * math.sqrt((1 - f) / f))


def test_rule_table_matches_paper_tables():
    ours = att.rule_table(40)
    theirs = pt.decision_tables(40, 0.10)["rule"]
    assert (ours == theirs).all()


def test_rule_limit_matches_large_community():
    # credibility in a community of 200,000 against the large-community limit
    N, f, xbar = 200_000, 0.3, 0.7
    n = int(f * N)
    yes = int(xbar * n)
    exact = att.sq.rule_credibility(yes, n - yes, N)
    assert abs(exact - att.rule_limit_credibility(f, xbar)) < 2e-3


def test_stopping_time_full_count_decides():
    table = np.zeros((5, 5), dtype=int)                 # a rule that never calls
    assert att.stopping_time(np.array([1, 1, 0, 1]), table) == (4, att.ACCEPT)
    assert att.stopping_time(np.array([1, 0, 0, 1]), table) == (4, att.REJECT)


def test_exact_fixed_quorum_and_rule_cost():
    table = att.rule_table(100)
    fixed = att.exact_fixed_quorum(table, 0.3)
    assert abs(fixed["wrong"] - 1.195) < 2e-3 and abs(fixed["backed by the rule"] - 9.03) < 1e-2
    cost = att.exact_rule_cost(table)
    assert abs(cost["votes to decide all"] - 796.8) < 0.1
