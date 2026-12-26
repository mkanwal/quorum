"""Tests for the arrival-process quorum (code/arrivals.py)."""

import math

import numpy as np
import pytest
from scipy import stats

import arrivals as ar


def test_forecast_mean_is_pace_times_curve_left():
    # vague prior: n votes at share g of the curve predict n (1 - g) / g more
    d = ar.forecast_remaining(30, 0.5)
    assert d.mean() == pytest.approx(30.0)
    assert d.var() == pytest.approx(30 * 0.5 / 0.25)
    d = ar.forecast_remaining(30, 0.75)
    assert d.mean() == pytest.approx(10.0)


def test_forecast_matches_gamma_poisson_simulation():
    rng = np.random.default_rng(1)
    g, n = 0.4, 12
    # posterior of the scale under the default prior, then Poisson remainder
    lam = rng.gamma(n, 1.0 / g, 200_000)
    k = rng.poisson(lam * (1 - g))
    d = ar.forecast_remaining(n, g)
    assert k.mean() == pytest.approx(d.mean(), rel=0.01)
    assert k.var() == pytest.approx(d.var(), rel=0.03)


@pytest.mark.parametrize("yes,no,g,tau", [(21, 10, 0.3, 0.5), (10, 21, 0.3, 0.5), (40, 12, 0.6, 0.7),
                                          (30, 20, 0.6, 0.7), (5, 5, 0.5, 0.5), (3, 0, 0.2, 0.5)])
def test_two_forms_of_random_arrival_agree(yes, no, g, tau):
    # With a Gamma(2, 0) prior on the scale and a uniform prior on the yes
    # rate, the late yes and no votes are independent NegBin(Y + 1, g) and
    # NegBin(Z + 1, g) (gamma-beta factorisation).  Check against the
    # forecast-then-split form used by the module.
    a = np.arange(0, 4000)
    py, pz = stats.nbinom.pmf(a, yes + 1, g), stats.nbinom.pmf(a, no + 1, g)
    margin = (1 - tau) * (yes + a[:, None]) - tau * (no + a[None, :])
    p_yes = float(py @ (margin > 1e-9) @ pz)
    expected = p_yes if (1 - tau) * yes - tau * no > 0 else 1 - p_yes
    assert ar.credibility_same(yes, no, g, tau, shape=2.0) == pytest.approx(expected, abs=1e-6)


def test_random_arrival_matches_simulation():
    # simulate the model itself: scale and yes rate from their posteriors
    rng = np.random.default_rng(2)
    yes, no, g, m = 21, 10, 0.4, 400_000
    lam = rng.gamma(yes + no, 1.0 / g, m)
    theta = rng.beta(yes + 1, no + 1, m)
    sy = rng.poisson(lam * theta * (1 - g))
    sz = rng.poisson(lam * (1 - theta) * (1 - g))
    held = (yes + sy) > (no + sz)
    assert ar.credibility_same(yes, no, g) == pytest.approx(held.mean(), abs=0.003)


def test_tempered_matches_scipy_betabinom():
    yes, no, g, eta = 14, 9, 0.5, 0.4
    ks, pk = ar.forecast_pmf(yes + no, g)
    thr = np.floor(0.5 * (yes + no + ks) - yes + 1e-9)
    p = sum(w * stats.betabinom.sf(t, int(k), 1 + eta * yes, 1 + eta * no) for k, w, t in zip(ks, pk, thr))
    assert ar.credibility_tempered(yes, no, g, eta=eta) == pytest.approx(p, abs=1e-8)
    # a function of K is accepted too (the 2018 formula's eta = c / K)
    c = ar.credibility_tempered(yes, no, g, eta=lambda k: 10.0 / k)
    assert 0.5 < c < ar.credibility_same(yes, no, g)


def test_score_approximates_exact_credibility():
    for yes, no, g in [(60, 40, 0.5), (120, 100, 0.7), (300, 260, 0.3)]:
        exact = ar.credibility_same(yes, no, g)
        approx = stats.norm.cdf(ar.score(yes, no, g))
        assert approx == pytest.approx(exact, abs=0.02)


def test_score_is_part_one_formula_with_clock_for_turnout():
    yes, no, g = 60, 40, 0.5
    n = yes + no
    assert ar.score(yes, no, g) == pytest.approx((yes - no) / math.sqrt(n * (1 - g)))
    lead = ar.lead_required_same(n, g, z=1.2816)
    assert ar.score(n * (0.5 + lead), n * (0.5 - lead), g) == pytest.approx(1.2816)


def test_assumption_free_is_lead_beats_votes_to_come():
    yes, no, g = 40, 10, 0.7
    d = ar.forecast_remaining(yes + no, g)
    assert ar.tipping_votes(yes, no) == pytest.approx(30)
    assert ar.credibility_any(yes, no, g) == pytest.approx(d.cdf(29))
    # mirrored: no leads, a tie at the deadline keeps "no"
    assert ar.tipping_votes(no, yes) == pytest.approx(30)
    assert ar.credibility_any(no, yes, g) == pytest.approx(d.cdf(30))


def test_no_call_before_half_the_curve_without_assumptions():
    # even a unanimous vote cannot reach 90% before the curve's midpoint
    assert ar.credibility_any(200, 0, 0.45) < 0.5
    assert ar.credibility_any(200, 0, 0.6) > 0.9


def test_gap_interpolates_between_same_and_any():
    yes, no, g = 45, 15, 0.6
    c_any = ar.credibility_any(yes, no, g)
    c_small = ar.credibility_gap(yes, no, g, gap=0.3)
    assert c_any <= c_small <= 1.0
    assert ar.credibility_gap(yes, no, g, gap=0.2) == 1.0      # gap below the lead of 0.25
    assert ar.credibility_gap(yes, no, g, gap=1.0) == pytest.approx(c_any)


def test_credibility_rises_to_one_at_the_deadline():
    cs = [ar.credibility_same(26, 24, g) for g in (0.2, 0.5, 0.9, 0.99, 1.0)]
    assert all(b >= a for a, b in zip(cs, cs[1:]))
    assert cs[-1] == 1.0
    assert ar.credibility_any(26, 24, 1.0) == 1.0


def test_supermajority_threshold():
    # 40 yes, 12 no is 77% support; against a 70% bar it is far less safe than against 50%
    assert ar.credibility_same(40, 12, 0.6, tau=0.7) < ar.credibility_same(40, 12, 0.6, tau=0.5)
    # 30 yes, 20 no fails a 70% bar now, and "no" is the side expected to hold
    assert ar.credibility_same(30, 20, 0.6, tau=0.7) > 0.5


def test_burst_pvalue():
    # 100 votes so far; the curve went from 0.50 to 0.55 in the window, so
    # about 9 votes are expected there; 30 is a burst
    assert ar.burst_pvalue(9, 100, 0.50, 0.55) > 0.3
    assert ar.burst_pvalue(30, 100, 0.50, 0.55) < 1e-6


def test_arrival_curve_from_past_votes():
    rng = np.random.default_rng(3)
    past = [rng.exponential(2.0, size=rng.integers(20, 200)) for _ in range(300)]
    curve = ar.ArrivalCurve(deadline=7.0).fit(past)
    # exponential arrivals truncated at the deadline
    for t in (1.0, 2.0, 4.0):
        truth = (1 - math.exp(-t / 2.0)) / (1 - math.exp(-7.0 / 2.0))
        assert float(curve(t)) == pytest.approx(truth, abs=0.02)
    assert float(curve(7.0)) == 1.0
    assert float(curve(0.0)) < 0.05


def test_mixture_over_past_votes_widens_the_forecast():
    shares = np.array([0.3, 0.4, 0.5, 0.6, 0.7])
    n = 40
    single = ar.forecast_remaining(n, 0.5)
    lo, hi = ar.forecast_quantile(0.05, n, shares), ar.forecast_quantile(0.95, n, shares)
    assert lo < single.ppf(0.05) and hi > single.ppf(0.95)
    # a one-point mixture is the plain forecast
    assert ar.forecast_quantile(0.9, n, [0.5]) == int(single.ppf(0.9))
    assert ar.forecast_cdf(30, n, 0.5) == pytest.approx(single.cdf(30))


def test_mixture_weights():
    # scale-invariant prior: the count says nothing about the shape, equal weights
    gs, w = ar._shares_and_weights(40, [0.3, 0.6], 0.0, 0.0)
    np.testing.assert_allclose(w, [0.5, 0.5])
    # an informative prior on size (mean 20 votes): 40 votes already in suggest
    # the vote is ahead of the curve, so the larger share gets more weight
    gs, w = ar._shares_and_weights(40, [0.3, 0.6], 4.0, 0.2)
    assert w[1] > w[0]


def test_no_votes_means_no_forecast():
    with pytest.raises(ValueError):
        ar.forecast_remaining(0, 0.5)
    with pytest.raises(ValueError):
        ar.credibility_same(0, 0, 0.5)


def test_credibility_averages_over_past_vote_shares():
    shares = [0.4, 0.6]
    for fn in (ar.credibility_same, ar.credibility_any):
        mix = fn(30, 14, shares)
        assert mix == pytest.approx(0.5 * (fn(30, 14, 0.4) + fn(30, 14, 0.6)))


def test_arrival_curve_keeps_each_past_vote():
    past = [[0.5, 1.0, 6.0, 6.5], [0.1, 0.2, 0.3, 5.0]]
    curve = ar.ArrivalCurve(deadline=7.0, grid=70).fit(past)
    np.testing.assert_allclose(curve.shares(2.0), [0.5, 0.75])
    assert float(curve(2.0)) == pytest.approx(0.625)



def test_two_processes_reduce_to_one_when_curves_coincide():
    # side_shape 1 on each side == Gamma(2, 0) scale prior with a uniform yes rate
    for yes, no, g, tau in [(21, 10, 0.3, 0.5), (40, 12, 0.6, 0.7), (10, 21, 0.3, 0.5)]:
        two = ar.credibility_two(yes, no, g, g, tau, side_shape=1.0)
        one = ar.credibility_same(yes, no, g, tau, shape=2.0)
        assert two == pytest.approx(one, abs=1e-6)
    assert abs(ar.score_two(60, 40, 0.5, 0.5)) == pytest.approx(ar.score(60, 40, 0.5))


def test_late_side_counts_for_more():
    # yes leads 30 to 20, but only a third of the no votes are in against
    # two thirds of the yes votes: no is expected to win at the deadline
    assert ar.score_two(30, 20, 2 / 3, 1 / 3) < 0
    assert ar.credibility_two(30, 20, 2 / 3, 1 / 3) < 0.5      # credibility of the current leader
    assert ar.credibility_two(30, 20, 0.5, 0.5) > 0.8
    # mirrored timing strengthens the leader
    assert ar.credibility_two(30, 20, 1 / 3, 2 / 3) > ar.credibility_two(30, 20, 0.5, 0.5)


def test_two_processes_match_simulation():
    rng = np.random.default_rng(5)
    yes, no, gy, gz, m = 30, 20, 0.6, 0.45, 400_000
    sy = rng.negative_binomial(yes + ar.SIDE_SHAPE, gy, m)
    sz = rng.negative_binomial(no + ar.SIDE_SHAPE, gz, m)
    held = (yes + sy) > (no + sz)
    assert ar.credibility_two(yes, no, gy, gz) == pytest.approx(held.mean(), abs=0.003)
    assert stats.norm.cdf(ar.score_two(yes, no, gy, gz)) == pytest.approx(held.mean(), abs=0.03)


def test_two_processes_weight_pairs_by_marginal_likelihood():
    # Under a Gamma(a_s, 0) prior on each side's scale the marginal likelihood
    # of the tally given a pair of shares is proportional to (g_y g_z)^(-a_s).
    pairs_y, pairs_z = np.array([0.6, 0.5, 0.3]), np.array([0.4, 0.5, 0.2])
    each = np.array([ar.credibility_two(30, 20, gy, gz) for gy, gz in zip(pairs_y, pairs_z)])
    w = (pairs_y * pairs_z) ** (-ar.SIDE_SHAPE)
    assert ar.credibility_two(30, 20, pairs_y, pairs_z) == pytest.approx(float(each @ w / w.sum()))
    # with side_shape 0 the weights are equal
    each0 = np.array([ar.credibility_two(30, 20, gy, gz, side_shape=0.0) for gy, gz in zip(pairs_y, pairs_z)])
    assert ar.credibility_two(30, 20, pairs_y, pairs_z, side_shape=0.0) == pytest.approx(each0.mean())


def test_two_processes_use_every_pair():
    rng = np.random.default_rng(3)
    gy, gz = rng.uniform(0.2, 0.9, 200), rng.uniform(0.2, 0.9, 200)
    each = np.array([ar.credibility_two(40, 25, a, b, 0.6) for a, b in zip(gy, gz)])
    w = (gy * gz) ** (-ar.SIDE_SHAPE)
    assert ar.credibility_two(40, 25, gy, gz, 0.6) == pytest.approx(float(each @ w / w.sum()))


def test_forecast_can_be_supplied():
    # exactly k votes to come: part 1's random-arrival credibility
    yes, no, k = 30, 22, 17
    ks = np.arange(0, k + 1)
    pmf = (ks == k).astype(float)
    need = (yes + no + k) // 2 - yes            # yes wins iff late yes > need
    exact = stats.betabinom.sf(need, k, 1 + yes, 1 + no)
    assert ar.credibility_same(yes, no, None, forecast=(ks, pmf)) == pytest.approx(exact)
    # the pace-based forecast passed explicitly gives the default answer
    assert ar.credibility_same(yes, no, None, forecast=ar.forecast_pmf(yes + no, 0.6)) == pytest.approx(
        ar.credibility_same(yes, no, 0.6))


def test_stated_credibility_matches_frequency_under_the_model():
    # Votes drawn from the model with a size distribution the rule does not
    # know: among calls the rule rates 0.7 to 0.9, and 0.9 to 0.99, the
    # leader should hold about as often as stated.
    rng = np.random.default_rng(11)
    m, g = 30_000, 0.5
    theta = rng.uniform(0, 1, m)
    total = rng.poisson(np.exp(rng.normal(np.log(80), 0.9, m)))
    n = rng.binomial(total, g)
    yes = rng.binomial(n, theta)
    late_yes = rng.binomial(total - n, theta)
    lead_now = 2 * yes - n
    lead_end = lead_now + 2 * late_yes - (total - n)
    ok = (n >= 10) & (lead_now != 0)
    held = np.sign(lead_end[ok]) == np.sign(lead_now[ok])
    stated = stats.norm.cdf(np.abs(lead_now[ok]) / np.sqrt(n[ok] * (1 - g)))
    for lo, hi in [(0.7, 0.9), (0.9, 0.99)]:
        b = (stated >= lo) & (stated < hi)
        assert b.sum() > 1000
        assert held[b].mean() == pytest.approx(stated[b].mean(), abs=0.03)
    # the exact credibility agrees on a subsample
    idx = np.flatnonzero(ok)[:300]
    exact = np.array([ar.credibility_same(int(yes[i]), int(n[i] - yes[i]), g) for i in idx])
    approx = stats.norm.cdf(np.abs(lead_now[idx]) / np.sqrt(n[idx] * (1 - g)))
    assert np.abs(exact - approx).mean() < 0.01


@pytest.mark.parametrize("n,g,tau", [(12, 0.3, 0.5), (40, 0.6, 0.5), (40, 0.6, 0.7), (25, 0.9, 0.7)])
def test_score_error_is_within_the_proved_bound_for_every_tally(n, g, tau):
    worst = 0.0
    for yes in range(n + 1):
        no = n - yes
        c = ar.credibility_same(yes, no, g, tau)
        m = (1 - tau) * yes - tau * no
        p_yes = c if m > 0 else 1 - c
        s = m / math.sqrt(((1 - tau) ** 2 * yes + tau ** 2 * no) * (1 - g))
        worst = max(worst, abs(p_yes - stats.norm.cdf(s)))
    assert worst <= ar.score_error_bound(n, g, tau)
    assert worst * math.sqrt(n) < 0.7          # the observed constant is far smaller than the proved one


def test_a_bloc_needs_votes_of_the_order_of_the_tally_without_assumptions():
    # Tied tally of n votes plus a bloc of B yes votes; assumption-free rule.
    # A quorum at any level above one half needs B > (n - 1)(1 - g) / (2g - 1).
    for n, g in [(40, 0.7), (100, 0.6), (30, 0.9)]:
        bound = (n - 1) * (1 - g) / (2 * g - 1)
        b = 1
        while ar.credibility_any(n // 2 + b, n // 2, g) <= 0.5:
            b += 1
        assert b > bound
        assert b < bound + 0.2 * n + 5             # and the bound is of the right order
