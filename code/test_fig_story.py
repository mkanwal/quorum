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


def test_wikipedia_wrong_calls_against_stated_credibility(story):
    wiki = story["wikipedia"]
    # one clock: overconfident (2.5 wrong calls implied, 24 made); two clocks: cautious
    assert round(float(wiki["one_expected_wrong"][0]), 1) == 2.5
    assert round(float(wiki["two_expected_wrong"][0]), 1) == 11.6


def test_average_error_under_random_order_against_the_level(story):
    live = story["live"]
    assert round(100 * float(live["typical_random_wrong"].mean()), 1) == 7.1
    assert round(100 * float(live["audit_random_wrong"].mean()), 1) == 0.3
    assert round(100 * float(live["ours_random_wrong"].mean()), 1) == 0.3
    assert [round(float(live[f"{r}_random_votes"].mean())) for r in ("typical", "audit", "ours")] == [9, 31, 40]


def test_frontier_figure_numbers(story):
    front = story["frontier"]
    exact = front["random: frontier"]
    assert [round(100 * fig_story.frontier_wrong(exact, v), 2) for v in (10, 20, 30)] == [6.39, 1.89, 0.31]
    quorum, lean = front["random: fixed quorum"], front["random: fixed quorum without waste"]
    for q, votes, wrong in ((30, 21.0, 5.98), (50, 34.8, 3.92)):
        k = int(np.flatnonzero(quorum["parameter"] == q)[0])
        assert quorum["votes"][k] == q
        assert round(float(lean["votes"][k]), 1) == votes
        assert round(100 * float(quorum["wrong"][k]), 2) == round(100 * float(lean["wrong"][k]), 2) == wrong
    ours = front["random: current rule"]
    k = int(np.flatnonzero(np.isclose(ours["parameter"], fig_story.LEVEL))[0])
    assert (round(float(ours["votes"][k]), 1), round(100 * float(ours["wrong"][k]), 2)) == (39.8, 0.31)
    # better information never hurts: the second frontier lies on or below the first
    alone, told = front["eager: frontier, best rules found"], front["eager: frontier with better information"]
    assert all(fig_story.frontier_wrong(told, v) <= fig_story.frontier_wrong(alone, v) + 1e-12 for v in range(1, 49))


def test_fixed_level_is_near_the_frontier_not_on_it(story):
    front = story["frontier"]
    exact = front["random: frontier"]
    votes, first = np.unique(exact["votes"], return_index=True)
    wrong = exact["wrong"][first]
    fixed = front["random: random-sample rule"]          # the exact credibility under random order
    needed = np.interp(fixed["wrong"], wrong[::-1], votes[::-1])
    gap = fixed["votes"] - needed
    assert (gap > -1e-9).all() and gap.max() < 1.0
    k = int(np.flatnonzero(np.isclose(fixed["parameter"], 0.9))[0])
    assert (round(float(fixed["votes"][k]), 1), round(float(needed[k]), 1)) == (9.5, 9.1)


def test_two_clocks_change_what_is_stated_not_which_calls_are_surest():
    import csv
    with open(fig_story.TABLES / "rfa_call_credibilities.csv") as fh:
        rows = [r for r in csv.DictReader(fh) if float(r["tau"]) == 0.7 and float(r["day"]) == 1.0]
    held = np.array([r["held"] == "True" for r in rows])
    one = np.array([float(r["one"]) for r in rows])
    two = np.array([float(r["two"]) for r in rows])
    calls = two >= fig_story.LEVEL
    assert (int(calls.sum()), int((~held[calls]).sum())) == (377, 2)
    surest = np.argsort(-one, kind="stable")[:377]
    assert int((~held[surest]).sum()) == 2
