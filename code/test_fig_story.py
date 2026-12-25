"""The numbers behind the storyboard figures agree with the paper's tables."""

import numpy as np
import pytest

pytest.importorskip("matplotlib")
import fig_story  # noqa: E402


@pytest.fixture(scope="module")
def story():
    return fig_story.compute()


def test_idea_tipping_shares(story):
    lopsided, close = story["idea"]["lopsided"], story["idea"]["close"]
    assert lopsided["tipping_share"] == pytest.approx(15 / 65)
    assert close["tipping_share"] == pytest.approx(32 / 65)
    assert lopsided["probability"] > 0.99 and 0.5 < close["probability"] < 0.55


def test_map_orders_the_rules(story):
    curves = story["map"]
    both = ~np.isnan(curves["ours"]) & ~np.isnan(curves["typical"])
    assert (curves["typical"][both] <= curves["ours"][both] + 1e-12).all()
    with_majority = both & ~np.isnan(curves["nothing"])
    assert (curves["ours"][with_majority] <= curves["nothing"][with_majority] + 1e-12).all()
    assert int(curves["cast"][~np.isnan(curves["ours"])][0]) == 17   # smallest turnout that can decide


def test_live_matches_the_live_watching_table(story):
    live = story["live"]
    assert live["ours_random_wrong"].max() == pytest.approx(0.128, abs=0.001)
    assert live["audit_random_wrong"].max() == pytest.approx(0.038, abs=0.001)
    assert live["ours_early_wrong"][40] == pytest.approx(0.0085, abs=0.0005)
    assert live["audit_early_wrong"][40] == pytest.approx(0.084, abs=0.001)


def test_attention_matches_the_attention_table(story):
    live, fixed = story["live"], story["fixed"]
    assert 20 * fixed["wrong"].mean() == pytest.approx(0.784, abs=0.001)
    assert 20 * live["ours_random_wrong"].mean() == pytest.approx(0.06, abs=0.005)
    assert 20 * live["ours_random_votes"].mean() == pytest.approx(797, abs=1)


def test_wikipedia_first_day_calls(story):
    wiki = story["wikipedia"]
    assert (wiki["one_calls"][0], wiki["one_wrong"][0]) == (560, 24)
    assert (wiki["two_calls"][0], wiki["two_wrong"][0]) == (377, 2)
    assert wiki["any_calls"][0] == 0
