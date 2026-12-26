"""Checks for ``frontier_calibrated.py``: the rule in which every vote counts in full and
the eagerness of one side is an explicit uncertainty. Run ``pytest test_frontier_calibrated.py``."""

import numpy as np
import pytest

import frontier as fr
import frontier_calibrated as fc

N = 100


@pytest.fixture(scope="module")
def belief():
    return fc.selection_credibility(N, fc.BELIEFS["2x"])


def test_no_allowance_is_the_random_sample_rule():
    C = fc.selection_credibility(N, (1.0,))
    assert np.allclose(C, fr.credibility(N, N), atol=1e-9, equal_nan=True)


def test_random_sample_rule_is_exactly_calibrated():
    C = fr.credibility(N, N)
    votes, stated, made = fc.stated_and_made(fc.calibrated_table(C, 0.10), C, (1.0,))
    assert stated == pytest.approx(made, abs=1e-12)
    assert made == pytest.approx(0.0706, abs=1e-4) and votes == pytest.approx(9.47, abs=0.01)


def test_stated_and_made_agrees_with_the_evaluator(belief):
    table = fc.calibrated_table(belief, 0.10)
    votes, _, made = fc.stated_and_made(table, belief, fc.BELIEFS["2x"])
    a, e = fr.performance(table, fc.BELIEFS["2x"])
    assert votes == pytest.approx(a, abs=1e-9) and made == pytest.approx(e, abs=1e-12)


def test_calibration_in_the_assumed_world(belief):
    world = fc.BELIEFS["2x"]
    votes, stated, made = fc.stated_and_made(fc.calibrated_table(belief, 0.10), belief, world)
    assert (votes, stated, made) == pytest.approx((15.71, 0.0798, 0.0717), abs=2e-3)
    assert 0.85 < made / stated < 1.0
    _, stated, made = fc.stated_and_made(fc.calibrated_table(belief, 0.01), belief, world)
    assert (stated, made) == pytest.approx((0.0072, 0.0060), abs=1e-4)


def test_current_rule_is_not_calibrated():
    C = fr.credibility(N, 10.0)
    table = fr.level_table(C, 0.10)
    _, stated, made = fc.stated_and_made(table, C, (1.0,))
    assert stated == pytest.approx(0.0904, abs=1e-4) and made == pytest.approx(0.0031, abs=1e-4)
    _, stated, made = fc.stated_and_made(table, C, fc.BELIEFS["8x"])
    assert stated == pytest.approx(0.092, abs=1e-3) and made == pytest.approx(0.0923, abs=1e-3)


def test_misspecification(belief):
    table = fc.calibrated_table(belief, 0.10)
    _, stated, made = fc.stated_and_made(table, belief, (1.0,))          # milder: cautious
    assert made == pytest.approx(0.0442, abs=1e-3) and made < stated
    _, stated, made = fc.stated_and_made(table, belief, (2.0,))          # one-sided
    assert made == pytest.approx(0.1004, abs=1e-3) and made > stated
    _, stated, made = fc.stated_and_made(table, belief, fc.BELIEFS["4x"])  # harsher
    assert made == pytest.approx(0.1319, abs=1e-3) and made > stated


def test_a_vote_against_never_helps(belief):
    for alpha in (0.3, 0.1, 0.03, 0.01, 0.001):
        table = fc.calibrated_table(belief, alpha)
        assert fr.is_participation_monotone(table) and fr.wasted(table) == 0


def test_fewer_votes_than_the_current_rule_at_equal_error(belief):
    world = fc.BELIEFS["2x"]
    ours = fr.performance(fr.level_table(fr.credibility(N, 10.0), 0.10), world)
    new = fr.performance(fc.calibrated_table(belief, 0.0333), world)
    assert new[1] == pytest.approx(ours[1], rel=0.01)
    assert ours[0] - new[0] == pytest.approx(9.5, abs=0.2)


# ---- outside the assumed world (frontier_robust.py) ------------------------------------

import frontier_robust as rb


def test_discount_is_imaginary_votes():
    # the current rule's predicted share in favour equals whole votes with N/c imaginary votes a side
    c, y, z = 10.0, 23, 9
    w = c / N
    assert (1 + w * y) / (2 + w * (y + z)) == pytest.approx((N / c + y) / (2 * N / c + y + z))


def test_unanimous_votes_and_bloc(belief):
    current = fr.level_table(fr.credibility(N, 10.0), 0.10)
    new = fc.calibrated_table(belief, 0.10)
    assert rb.unanimous(current) == 17 and rb.unanimous(new) == 3
    assert rb.bloc(new, 5)[0] == pytest.approx(0.479, abs=2e-3)
    assert rb.bloc(current, 10)[0] == pytest.approx(0.007, abs=1e-3)
    guarded = rb.votes_for_winner(new, 20)
    assert rb.bloc(guarded, 10)[0] == pytest.approx(0.024, abs=2e-3)
    assert fr.is_participation_monotone(guarded) and fr.wasted(guarded) == 0
    assert not fr.is_participation_monotone(rb.votes_cast_first(new, 10))


def test_equal_reliability_outside_the_base_world(belief):
    base = fc.split_prior(N, 1.0)
    current = fr.level_table(fr.credibility(N, 10.0), 0.10)
    target = rb.made(current, rb.EAGER["<=2x"], base)[1]
    plain, _ = rb.matched(belief, target)
    guarded, _ = rb.matched(belief, target, guard=17)
    assert rb.made(plain, rb.EAGER["<=2x"], base)[0] == pytest.approx(29.5, abs=0.1)
    assert rb.made(guarded, rb.EAGER["<=2x"], base)[0] == pytest.approx(34.5, abs=0.1)
    coins = fc.split_prior(N, np.inf)
    assert rb.made(plain, rb.EAGER["<=2x"], coins)[1] < rb.made(current, rb.EAGER["<=2x"], coins)[1]
    assert rb.made(plain, rb.EAGER["supp 4x"], base)[1] > rb.made(current, rb.EAGER["supp 4x"], base)[1]


def test_fine_grid_of_eagerness():
    grid = fc.eagerness_grid(2.0)
    assert len(grid) == 41 and grid[0] == pytest.approx(0.5) and grid[-1] == pytest.approx(2.0)
    C = fc.selection_credibility(N, grid)
    assert fc.credibility_is_monotone(C)
    votes, stated, made = fc.stated_and_made(fc.calibrated_table(C, 0.10), C, grid)
    assert votes == pytest.approx(14.4, abs=0.1)
    assert (stated, made) == pytest.approx((0.0760, 0.0695), abs=2e-4)
