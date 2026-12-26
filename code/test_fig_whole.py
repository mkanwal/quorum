"""The numbers that the second EC version quotes for the whole-vote rule."""

import csv
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
import fig_whole  # noqa: E402
import whole_rule as wv  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return fig_whole.compute()


def test_clean_rule_is_the_beta_binomial_formula():
    C = wv.credibility(1)
    for yes, no in ((35, 0), (18, 17), (19, 5), (19, 11), (6, 0), (10, 5)):
        assert C[yes, no] == pytest.approx(wv.clean_credibility(yes, no, 100), abs=1e-12)
    assert C[18, 17] == pytest.approx(0.5530, abs=5e-4)


def test_examples_of_the_text():
    C1, C8 = wv.credibility(1), wv.credibility(8)
    assert C1[35, 0] > 0.999 and C8[35, 0] > 0.999
    assert C1[19, 5] > 0.99 and C1[19, 11] == pytest.approx(0.952, abs=1e-3)
    assert C8[19, 5] == pytest.approx(0.795, abs=1e-3) and C8[19, 11] == pytest.approx(0.615, abs=1e-3)


def test_unanimous_votes_that_settle():
    assert [wv.unanimous(k, 0.10) for k in wv.ALLOWANCES] == [3, 3, 4, 5]
    assert [wv.unanimous(k, 0.01) for k in wv.ALLOWANCES] == [6, 7, 10, 16]
    assert [wv.unanimous(k, 0.01, N=100_000) for k in wv.ALLOWANCES] == [6, 7, 11, 19]


def test_tipping_eagerness_of_the_uk_referendum():
    a, b = 17410742 / 46500001, 16141241 / 46500001
    assert wv.tipping_eagerness(a, b) == pytest.approx(1.166, abs=1e-3)
    assert a > wv.large_community_share(b, 1.16) and a < wv.large_community_share(b, 1.17)


def test_table_of_allowances(data):
    rows = data["allowances"]
    want = {1: (9.5, 7.1, 7.1, 9.5, 7.1, 7.1), 2: (14.9, 7.6, 4.7, 14.4, 7.6, 6.9),
            4: (27.7, 7.9, 2.2, 24.7, 8.1, 6.5), 8: (42.5, 6.8, 0.5, 35.5, 7.4, 5.3)}
    for k, (v, s, m, v_own, s_own, m_own) in want.items():
        r = rows[(k, 0.9)]
        got = (r["votes_random"], 100 * r["stated_random"], 100 * r["made_random"],
               r["votes_own_world"], 100 * r["stated_own_world"], 100 * r["made_own_world"])
        assert [round(x, 1) for x in got] == [v, s, m, v_own, s_own, m_own]
        assert r["made_own_world"] <= r["stated_own_world"] + 1e-9      # Theorem thm:prior
        assert r["vote_against_never_helps"]


def test_map(data):
    m = data["map"]
    first = {key: int(m["cast"][~np.isnan(m[key + "_exact"])][0]) for key in ("clean", "mid", "ours")}
    assert first == {"clean": 3, "mid": 3, "ours": 5}
    both = ~np.isnan(m["ours"]) & ~np.isnan(m["clean"])
    assert (m["clean"][both] <= m["ours"][both] + 1e-12).all()


def test_live(data):
    L = data["live"]
    wrong = lambda key, tag, members: 100 * L[f"{key}_{tag}_wrong"][members]
    assert 100 * L["clean_random_wrong"].max() == pytest.approx(44.7, abs=0.05)
    assert 100 * L["ours_random_wrong"].max() == pytest.approx(2.9, abs=0.05)
    assert 100 * L["audit_random_wrong"].max() == pytest.approx(3.8, abs=0.05)
    assert L["clean_random_votes"].mean() == pytest.approx(9.5, abs=0.05)
    assert L["ours_random_votes"].mean() == pytest.approx(42.5, abs=0.05)
    assert L["audit_random_votes"].mean() == pytest.approx(30.7, abs=0.05)
    assert [wrong(k, "early", 40) for k in ("clean", "audit", "ours")] == pytest.approx([57.6, 8.4, 5.7], abs=0.05)
    assert [wrong(k, "early", 45) for k in ("clean", "audit", "ours")] == pytest.approx([81.2, 26.6, 9.3], abs=0.05)
    assert [wrong(k, "early", 49) for k in ("clean", "audit", "ours")] == pytest.approx([91.3, 64.0, 13.3], abs=0.05)
    keep = slice(25, 76)
    ratio = L["ours_random_votes"][keep] / L["clean_random_votes"][keep]
    assert (ratio.min(), ratio.max()) == pytest.approx((3.6, 6.2), abs=0.05)
    votes = L["ours_random_votes"]
    assert (votes[0], votes[50]) == pytest.approx((5.0, 93.5), abs=0.05)
    assert (int(np.flatnonzero(votes > 50).min()), int(np.flatnonzero(votes > 50).max())) == (30, 71)


def test_real_votes_as_tabulated():
    """Table 2: averages over the 20 random thinnings, as written by whole_rule.main."""
    path = Path(fig_whole.WHOLE) / "real_votes.csv"
    rows = {(r["community"], r["rule"], float(r["level"])): r for r in csv.DictReader(open(path))}
    want = {("Wikipedia", 1, 0.9): (141, 236), ("Wikipedia", 1, 0.99): (13, 113),
            ("Wikipedia", 4, 0.9): (161, 153), ("Wikipedia", 8, 0.9): (142, 71), ("Wikipedia", 8, 0.99): (10, 4.2),
            ("Polkadot", 1, 0.9): (19, 57), ("Polkadot", 4, 0.9): (23, 40), ("Polkadot", 8, 0.9): (23, 23),
            ("Polkadot", 8, 0.99): (1.5, 3.2)}
    for (community, k, level), (stated, made) in want.items():
        r = rows[(community, f"allowance {k}", level)]
        assert int(r["thinnings"]) == wv.THINNINGS
        assert float(r["stated_wrong"]) == pytest.approx(stated, abs=0.5)
        assert float(r["made_wrong"]) == pytest.approx(made, abs=0.5 if made >= 10 else 0.06)
    # allowances 1, 2 and 4 exceed what they state by two sd somewhere in every thinning;
    # an allowance of 8 does so in 7 of 20, each time on Polkadot at the 99% level
    by_thinning = list(csv.DictReader(open(Path(fig_whole.WHOLE) / "real_votes_by_thinning.csv")))
    def over(k):
        hits = {}
        for r in by_thinning:
            if r["rule"] == f"allowance {k}" and float(r["made_wrong"]) > float(r["stated_wrong"]) + 2 * float(r["sd_of_stated"]):
                hits.setdefault(int(r["thinning"]), set()).add((r["community"], float(r["level"])))
        return hits
    assert [len(over(k)) for k in wv.ALLOWANCES] == [20, 20, 20, 7]
    assert set().union(*over(8).values()) == {("Polkadot", 0.99)}
    r = rows[("Polkadot", "allowance 8", 0.99)]
    assert (int(r["made_least"]), int(r["made_most"])) == (2, 5)


def test_eagerness_by_position_has_intervals():
    rows = list(csv.DictReader(open(Path(fig_whole.WHOLE) / "eagerness_by_position.csv")))
    wiki = [r for r in rows if r["community"] == "Wikipedia"]
    polk = [r for r in rows if r["community"] == "Polkadot"]
    assert [round(float(r["eagerness_of_supporters"]), 1) for r in wiki] == [2.2, 1.6, 1.6, 1.4, 1.2]
    assert all(float(r["low"]) > 1 for r in wiki)                          # supporters first throughout
    below = [float(r["high"]) < 1 for r in polk]                           # opponents first
    assert below == [True, False, False, True, True]


def test_average_over_thinnings():
    rows = [{"community": "A", "threshold": 0.5, "rule": "r", "level": 0.9, "votes": 10, "calls": 10,
             "share_of_votes_used": 0.2, "stated_wrong": 1.0, "made_wrong": made, "sd_of_stated": 1.0}
            for made in (1, 2, 6)]
    (out,) = wv.average_over_thinnings(rows)
    assert out["made_wrong"] == pytest.approx(3.0) and (out["made_least"], out["made_most"]) == (1, 6)
    assert out["thinnings"] == 3 and out["thinnings_over_two_sd"] == 1


def test_frontier_figure(data):
    F = data["frontier"]
    votes, wrong = fig_whole.at_level(F["random: whole votes, allowance 8"])
    assert (votes, 100 * wrong) == pytest.approx((42.5, 0.46), abs=0.05)
    assert fig_whole.frontier_votes(F["random: frontier"], wrong) == pytest.approx(28.1, abs=0.2)
    votes, wrong = fig_whole.at_level(F["random: whole votes, allowance 1"])
    assert votes - fig_whole.frontier_votes(F["random: frontier"], wrong) < 0.5
    votes, wrong = fig_whole.at_level(F["eager: whole votes, allowance 1"])
    assert 100 * wrong == pytest.approx(10.65, abs=0.05)
    votes, wrong = fig_whole.at_level(F["eager: whole votes, allowance 2"])
    assert votes - fig_whole.frontier_votes(F["eager: frontier, best rules found"], wrong) < 1.0


def test_the_allowance_is_an_average_not_a_bound():
    """Wrong calls when supporters are exactly w times as eager (Section 5)."""
    import frontier as fr
    import paper_tables as pt
    rules = {"clean": wv.table(1, 0.10), "audit": pt.decision_tables(100, 0.10)["every population"],
             "allowance 8": wv.table(8, 0.10)}
    want = {2: (13.7, 4.0, 1.5), 4: (24.3, 13.9, 6.3), 8: (32.9, 23.4, 16.2)}
    for w, expected in want.items():
        got = [100 * fr.evaluate(t, (float(w),))[0][0].mean() for t in rules.values()]
        assert got == pytest.approx(expected, abs=0.05)
