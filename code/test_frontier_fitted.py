"""Checks of the fitted whole-vote rule on simulated votes with a known answer."""
import numpy as np

import frontier as fr
import frontier_fitted as ff


def simulate(n, N, a, b, mu, sigma, rng):
    out = []
    for i in range(n):
        M = rng.binomial(N, rng.beta(a, b))
        w = np.exp(rng.normal(mu, sigma))
        yes_left, no_left, order = M, N - M, []
        while yes_left + no_left:
            vote = rng.random() < w * yes_left / (w * yes_left + no_left)
            order.append(vote)
            yes_left -= vote
            no_left -= not vote
        out.append(dict(start=i, yes=np.array(order)))
    return out


VOTES = simulate(1200, 60, 3.0, 1.5, 0.3, 0.5, np.random.default_rng(1))


def test_fit_recovers_the_belief():
    a, b = ff.fit_split(VOTES)
    mu, sigma = ff.fit_eagerness(VOTES)
    assert abs(a / (a + b) - 2 / 3) < 0.02 and 3.5 < a + b < 6
    assert abs(mu - 0.3) < 0.08 and abs(sigma - 0.5) < 0.08


def test_fitted_rule_is_calibrated_on_later_votes_and_the_others_are_not():
    train, test = VOTES[:600], VOTES[600:]
    a, b = ff.fit_split(train)
    mu, sigma = ff.fit_eagerness(train)
    N, tau = 60, 0.7
    tables = {N: ff.credibilities(N, {"fitted": (ff.normal_weights(mu, sigma), ff.beta_prior(N, a, b)),
                                      "allowance 2": (ff.uniform_weights(2), np.full(N + 1, 1 / (N + 1)))}, tau)}
    res = ff.replay(test, tables, tau, levels=(0.1,))
    _, calls, used, stated, made, sd = res["fitted"][0]
    assert abs(made - stated) <= 2 * sd
    _, _, _, stated2, made2, sd2 = res["allowance 2"][0]
    assert made2 - stated2 > 3 * sd2          # the unfitted rule is overconfident here


def test_one_pass_matches_the_single_belief_code():
    import frontier_calibrated as fc
    N = 40
    w = ff.uniform_weights(2)
    C = ff.credibilities(N, {"x": (w, np.full(N + 1, 1 / (N + 1)))}, 0.5)["x"]
    used = w > 0
    D = fc.selection_credibility(N, np.exp(ff.LOGW[used]), w[used])
    assert np.nanmax(np.abs(C - D)) < 1e-12


def test_unanimous_votes_stay_a_handful_as_the_community_grows():
    counts = []
    for N in (100, 200):
        C = ff.credibilities(N, {"x": (ff.normal_weights(0, 0), ff.beta_prior(N, 34, 34))}, 0.5)["x"]
        counts.append(ff.unanimous(C, 0.1))
    assert counts == [9, 10]                  # a number of votes, not a share of the community


def test_bloc_without_a_bloc_matches_the_rule_itself():
    import frontier_calibrated as fc
    N = 60
    prior = ff.beta_prior(N, 2, 2)
    C = ff.credibilities(N, {"x": (ff.normal_weights(0, 0), prior)}, 0.5)["x"]
    wrong, votes = ff.bloc(C, 0.1, 0, prior, 0.5)
    v, _, made = fc.stated_and_made(fc.calibrated_table(C, 0.1), C, (1.0,), prior=prior)
    assert abs(wrong - made) < 1e-12 and abs(votes - v) < 1e-9
