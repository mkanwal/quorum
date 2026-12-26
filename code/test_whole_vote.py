"""Checks of the whole-vote rule's entry points."""
import numpy as np
import pytest
from scipy import stats

import frontier as fr
import whole_vote as wv


def test_base_case_is_the_closed_form():
    N, Y, Z = 100, 18, 17
    K = N - Y - Z
    need = N // 2 + 1 - Y                                   # silent votes in favour needed to pass
    assert wv.tally_credibility(Y, Z, N) == pytest.approx(stats.betabinom.sf(need - 1, K, 1 + Y, 1 + Z), abs=1e-12)
    assert wv.tally_credibility(Y, Z, N) == pytest.approx(0.5530, abs=5e-5)
    assert wv.tally_credibility(35, 0, N) > 0.999999


def test_base_case_is_exactly_calibrated_under_random_order():
    votes, stated, made = wv.stated_and_made(100, 1, 0.90)
    assert stated == pytest.approx(made, abs=1e-12)
    assert (votes, made) == (pytest.approx(9.47, abs=0.01), pytest.approx(0.0706, abs=1e-4))


def test_allowances_pinned():
    assert [wv.unanimous(100, k) for k in wv.ALLOWANCES] == [3, 3, 4, 5]
    assert [wv.unanimous(100, k, 0.99) for k in wv.ALLOWANCES] == [6, 7, 10, 16]
    votes, stated, made = wv.stated_and_made(100, 4, 0.90, wv.own_world(4))
    assert (votes, stated, made) == (pytest.approx(24.7, abs=0.05), pytest.approx(0.0809, abs=1e-4), pytest.approx(0.0651, abs=1e-4))


def test_no_reward_for_staying_home():
    for k in wv.ALLOWANCES:
        assert wv.is_monotone(100, k)
        assert fr.is_participation_monotone(wv.rule_table(100, k))


def test_map_curve_and_live_shapes():
    rows = wv.share_needed(100, 1)
    assert rows.shape == (99, 4) and rows[2, 1] == 3            # three votes to none are accepted
    wrong, votes = wv.live(100, 1)
    assert wrong.shape == (101,) and wrong[0] == 0 and wrong[40] == pytest.approx(0.1143, abs=1e-4)
    assert np.all(votes <= 100)
