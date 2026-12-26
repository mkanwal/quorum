"""Tests for statquorum.

The ``legacy`` tests pin the Python port to the outputs stored in
``Statistical Quorum.nb``. The remaining tests check the identities the theory
paper relies on.
"""

import math

import numpy as np
import pytest

import paper_tables as pt
import statquorum as sq


# --- parity with the outputs stored in the Mathematica notebook -------------

def test_legacy_simple_majority_matches_notebook():
    assert sq.legacy_credibility(15, 5, 100) == pytest.approx(0.8043248008557787, abs=1e-9)


def test_legacy_brexit_matches_notebook():
    got = sq.legacy_credibility(17410742, 16141241, 46500001, abstentions=25359)
    assert got == pytest.approx(0.7595350884432888, abs=1e-5)


def test_legacy_us_2016_matches_notebook():
    got = sq.legacy_credibility(65853516, 62984825, 230585915, abstentions=7830896)
    assert got == pytest.approx(0.5786138653888091, abs=1e-5)


def test_legacy_dynamic_matches_notebook_with_c_equal_one():
    # The stored output of this notebook cell predates the introduction of c = 10:
    # it is reproduced exactly with c = 1 (paper Eq. 2 as printed), not with c = 10.
    assert sq.legacy_dynamic_credibility(25, 5, 100, rate=10.0, c=1.0) == pytest.approx(
        0.9031446841322935, abs=1e-9)


def test_paper_table_one_was_computed_with_c_equal_one():
    # Table 1 of the 2018 draft quotes 59.8% (Brexit) and 52.6% (US 2016).
    assert sq.legacy_credibility(17410742, 16141241, 46500001, c=1.0) == pytest.approx(
        0.598, abs=1e-3)
    assert sq.legacy_credibility(65853516, 62984825, 230585915, c=1.0) == pytest.approx(
        0.526, abs=1e-3)


def test_legacy_competing_current_code():
    # The notebook stores 0.9992458521870287 for this cell. That output predates the
    # "correction to competing motions" commit and equals 1 - 1/1326, the value of an
    # earlier formula with c = 1. The code as it stands in the notebook gives ~1.
    got = sq.legacy_competing_credibility([(50, 0), (0, 50)], 100)
    assert got == pytest.approx(1.0, abs=1e-12)
    assert 1 - 1 / 1326 == pytest.approx(0.9992458521870287, abs=1e-12)


def test_legacy_reduces_to_random_arrival_when_c_equals_outstanding_votes():
    yes, no, n = 21, 10, 100
    k = n - yes - no
    assert sq.legacy_credibility(yes, no, n, c=k) == pytest.approx(
        sq.random_arrival_credibility(yes, no, n))


# --- the identity and the curves ---------------------------------------------

def test_identity_holds_for_arbitrary_populations():
    rng = np.random.default_rng(0)
    for _ in range(500):
        n = int(rng.integers(20, 300))
        x = rng.choice([0, 0.25, 0.5, 0.75, 1.0], n)
        voted = rng.random(n) < 0.2 + 0.6 * x
        if voted.all() or not voted.any() or x.std() == 0:
            continue
        f = voted.mean()
        rho = sq.data_defect_correlation(x, voted)
        lhs = x[voted].mean() - x.mean()
        assert lhs == pytest.approx(rho * math.sqrt((1 - f) / f) * x.std(), abs=1e-12)


def test_random_arrival_has_mean_squared_correlation_one_over_n_minus_one():
    rng = np.random.default_rng(1)
    n = 40
    x = (rng.random(n) < 0.4).astype(float)
    vals = []
    for _ in range(20000):
        voted = np.zeros(n, dtype=bool)
        voted[rng.choice(n, 15, replace=False)] = True
        vals.append(sq.data_defect_correlation(x, voted) ** 2)
    assert np.mean(vals) == pytest.approx(1 / (n - 1), rel=0.05)


def test_bounded_correlation_curve_is_attained_by_a_binary_population():
    # 1000 members, exactly half support, 400 voted, 240 of them yes.
    n, cast, yes_cast = 1000, 400, 240
    x = np.r_[np.ones(500), np.zeros(500)]
    voted = np.zeros(n, dtype=bool)
    voted[:yes_cast] = True
    voted[500:500 + cast - yes_cast] = True
    rho = sq.data_defect_correlation(x, voted)
    lead = x[voted].mean() - 0.5
    assert lead == pytest.approx(sq.lead_required_bounded_correlation(cast / n, rho), abs=1e-12)


def test_early_bloc_of_majority_size_equals_no_assumption_rule():
    for f in (0.55, 0.7, 0.9):
        assert sq.lead_required_early_bloc(f, 0.5) == pytest.approx(
            sq.lead_required_no_assumption(f))


def test_early_bloc_bias_formula_against_simulation():
    rng = np.random.default_rng(2)
    n, k, cast = 200000, 16000, 80000
    honest = (rng.random(n - k) < 0.42).astype(float)
    sample = rng.choice(n - k, cast - k, replace=False)
    observed = (k + honest[sample].sum()) / cast
    truth = (k + honest.sum()) / n
    predicted = (k / n) * (1 - honest.mean()) * (1 - cast / n) / (cast / n)
    assert observed - truth == pytest.approx(predicted, abs=3e-3)


def test_tipping_points_are_consistent():
    t = sq.tipping_points(17410742, 16141241, 46500001)
    # At the tipping point the population is split exactly at the majority.
    total = t.turnout * t.yes_share + (1 - t.turnout) * t.nonvoter_yes_share
    assert total == pytest.approx(0.5, abs=1e-12)
    assert t.nonvoter_yes_share == pytest.approx(0.4510, abs=1e-4)
    assert t.lead == pytest.approx(
        sq.lead_required_bounded_correlation(t.turnout, t.correlation), abs=1e-12)
    assert t.lead == pytest.approx(
        sq.lead_required_early_bloc(t.turnout, t.early_bloc), abs=1e-12)


def test_no_vote_never_helps_yes_below_absolute_majority():
    """Under the bounded-correlation curve an extra no vote never certifies yes,
    unless yes already holds an absolute majority of the population."""
    n = 60
    rho = 0.2

    def slack(y, z):
        f = (y + z) / n
        return (y / (y + z) - 0.5) - sq.lead_required_bounded_correlation(f, rho)

    for y in range(1, n // 2 + 1):
        for z in range(0, n - y - 1):
            assert slack(y, z + 1) < slack(y, z) or slack(y, z) < 0 and slack(y, z + 1) < 0


def test_tempered_family_contains_both_rules():
    # eta = 1 is random arrival and eta = c / K is the 2018 formula
    for yes, no, n in [(15, 5, 100), (21, 10, 100), (41, 39, 100), (3, 9, 40)]:
        k = n - yes - no
        assert sq.tempered_credibility(yes, no, n, 1.0) == pytest.approx(
            sq.random_arrival_credibility(yes, no, n, leading=False), abs=1e-12)
        assert sq.tempered_credibility(yes, no, n, 10.0 / k) == pytest.approx(
            sq.legacy_credibility(yes, no, n, leading=False), abs=1e-12)


def test_tempered_implied_correlation_limits():
    # random arrival: close to 1 / sqrt(N)
    assert sq.tempered_implied_correlation(0.3, 400, 1.0) == pytest.approx(1 / 20, rel=0.02)
    f, n, c = 0.5, 10**6, 10.0
    eta = c / ((1 - f) * n)
    # the prior keeps the 2018 formula's implied correlation below (1 - f) / sqrt(c)
    with_prior = sq.tempered_implied_correlation(f, n, eta)
    assert with_prior == pytest.approx(math.sqrt(0.25 / 13), rel=1e-3)
    assert with_prior < sq.legacy_implied_correlation(f, c)
    # with many effective draws the prior no longer matters
    big = 10_000.0
    assert sq.tempered_implied_correlation(f, n, big / ((1 - f) * n)) == pytest.approx(
        sq.legacy_implied_correlation(f, big), rel=1e-2)


def test_implied_correlation_formula_against_exact_value():
    # even tally, half turnout, large community, the rule with c = 10
    n = 100_000
    exact = sq.tempered_exact_correlation(25_000, 25_000, n, 10.0 / n)
    assert exact == pytest.approx(0.184, abs=1e-3)
    assert sq.rule_implied_correlation(0.5, n) == pytest.approx(exact, rel=0.05)


def test_adaptive_quorum_biasing_as_a_gap_assumption():
    # 66.7% yes needed at 25% turnout; simple majority at full turnout
    assert 0.5 + sq.lead_required_adaptive_quorum_biasing(0.25) == pytest.approx(2 / 3)
    assert sq.lead_required_adaptive_quorum_biasing(1.0) == pytest.approx(0.0)
    for f in (0.05, 0.25, 0.6, 0.9):
        lead = sq.lead_required_adaptive_quorum_biasing(f)
        # tipping gap of a tally sitting exactly on the curve
        assert lead / (1 - f) == pytest.approx(1 / (2 * (1 + math.sqrt(f)) ** 2))


def test_2018_formula_is_not_participation_monotone():
    # Counterexample found by the independent proof check (December 2026): with c = 1 in
    # a community of 150, a 15th vote against raises the credibility of acceptance.
    before = sq.legacy_credibility(75, 14, 150, c=1.0, leading=False)
    after = sq.legacy_credibility(75, 15, 150, c=1.0, leading=False)
    assert after > before
    assert after - before == pytest.approx(8.17e-9, rel=0.01)
    # a learning rate fixed during the vote does not have the defect
    fixed = lambda z: sq.tempered_credibility(75, z, 150, 1.0 / 150)
    assert fixed(15) <= fixed(14)


def test_rule_counts_every_vote_the_same():
    # the rule is the tempered posterior with weight c / N per vote
    assert sq.rule_credibility(15, 5, 100) == pytest.approx(
        sq.tempered_credibility(15, 5, 100, eta=0.1))
    assert sq.rule_credibility(35, 0, 100) == pytest.approx(0.9976, abs=5e-5)
    assert sq.rule_credibility(15, 5, 100) == pytest.approx(0.7747, abs=5e-5)
    # scale-free: the same turnout and split give nearly the same answer at any size
    small = sq.rule_credibility(300, 200, 1000)
    large = sq.rule_credibility(300_000, 200_000, 1_000_000)
    assert abs(small - large) < 0.01
    assert sq.rule_implied_correlation(0.5, 10**9) == pytest.approx(math.sqrt(0.25 / 8), rel=1e-6)


def test_rule_never_rewards_a_vote_against():
    for n in (21, 50, 101, 150):
        assert pt.check_tempered_monotone(n, lambda k, n=n: 10.0 / n) == 0
