"""Arrival-process quorum: will the current winner still win at the deadline?

Part 1 of the paper asks whether a result would hold if every member voted.
This module asks whether it holds among the members who vote by the deadline
D, and predicts how many votes are still to come from the pace of the vote.

Model (one shared arrival process)
----------------------------------
* A vote ends with N_D votes.  N_D ~ Poisson(Lambda); Lambda is this vote's
  own scale and is unknown, with prior Gamma(shape a, rate b).
* Each vote arrives at a time drawn from an arrival curve G, the expected
  share of a vote's deadline total that has arrived by time t (G(D) = 1).
  The shape G is learned from past votes.
* Timing is independent of content: yes and no share the curve.

With n votes in at time t and g = G(t):

    Lambda | n   ~ Gamma(a + n, rate b + g)
    K_D    | n   ~ NegBin(a + n, (b + g) / (b + 1))      votes still to come

The default prior is scale-invariant (a = b = 0): the size of a vote is read
from its own pace, and n votes at share g of the curve predict n (1 - g) / g
more.

Past votes do not all follow the average curve.  Every function that takes
``g`` also accepts an array of shares, one per past vote (the share of that
vote's deadline total that was in by time t, see ``ArrivalCurve.shares``).
The forecast is then a mixture over those shares, which lets the shape differ
from vote to vote as much as it did in the past.

Notation follows the paper: Y yes votes, Z no votes, n = Y + Z, tau the
majority threshold, K_D votes still to come, f_D = n / (n + K_D).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from scipy import special, stats

__all__ = [
    "forecast_remaining",
    "forecast_pmf",
    "forecast_cdf",
    "forecast_quantile",
    "credibility_same",
    "credibility_tempered",
    "credibility_gap",
    "credibility_any",
    "credibility_two",
    "tipping_votes",
    "score",
    "score_two",
    "score_error_bound",
    "lead_required_same",
    "lead_required_any",
    "burst_pvalue",
    "ArrivalCurve",
]

PRIOR_SHAPE = 0.0   # a: scale-invariant prior on Lambda
PRIOR_RATE = 0.0    # b
SIDE_SHAPE = 0.5    # a_s, two processes: Gamma(1/2, 0) (Jeffreys) prior on each side's own scale
MAX_MIXTURE = 60    # one curve: past-vote shares are represented by this many quantile points
_EPS = 1e-9         # guards integer comparisons against floating-point error
_TAIL = 1e-8        # forecast mass ignored in the upper tail


# ---------------------------------------------------------------------------
# Forecast of the votes still to come
# ---------------------------------------------------------------------------

def _shares_and_weights(n: float, g, shape: float, rate: float):
    """Shares g_j and posterior weights for a single share or a mixture.

    A past vote's share g_j is weighted by the marginal likelihood of having
    n votes by now, proportional to g^n / (b + g)^(n + a).  Under the default
    scale-invariant prior the weights are equal: the count alone says nothing
    about whether a vote is large or merely ahead of the curve.
    """
    gs = np.atleast_1d(np.asarray(g, dtype=float))
    gs = gs[gs > 0]
    if len(gs) == 0 or np.any(gs > 1.0):
        raise ValueError("g, the share of the arrival curve elapsed, must be in (0, 1]")
    if shape + n <= 0:
        raise ValueError("no votes yet: nothing to forecast from (need shape + n > 0)")
    if len(gs) > MAX_MIXTURE:
        gs = np.quantile(gs, (np.arange(MAX_MIXTURE) + 0.5) / MAX_MIXTURE)
    logw = n * np.log(gs) - (n + shape) * np.log(rate + gs)
    w = np.exp(logw - logw.max())
    return gs, w / w.sum()


def forecast_remaining(n: float, g: float, shape: float = PRIOR_SHAPE,
                       rate: float = PRIOR_RATE):
    """Predictive distribution of K_D for a single share g of the curve.

    Returns a frozen ``scipy.stats.nbinom`` with mean
    ``(shape + n) (1 - g) / (rate + g)``.
    """
    if not 0.0 < g <= 1.0:
        raise ValueError("g, the share of the arrival curve elapsed, must be in (0, 1]")
    if shape + n <= 0:
        raise ValueError("no votes yet: nothing to forecast from (need shape + n > 0)")
    return stats.nbinom(shape + n, (rate + g) / (rate + 1.0))


def _forecast_grid(n: float, g, shape: float, rate: float):
    """Support 0..k_max and probabilities of K_D (single share or mixture)."""
    gs, w = _shares_and_weights(n, g, shape, rate)
    p = (rate + gs) / (rate + 1.0)
    hi = int(np.max(stats.nbinom.ppf(1.0 - _TAIL, shape + n, p))) + 1
    ks = np.arange(0, hi + 1)
    pmf = stats.nbinom.pmf(ks[:, None], shape + n, p[None, :]) @ w
    return ks, pmf


def forecast_pmf(n: float, g, shape: float = PRIOR_SHAPE, rate: float = PRIOR_RATE):
    """(ks, P(K_D = k)) for a single share or a mixture over past-vote shares."""
    return _forecast_grid(n, g, shape, rate)


def forecast_cdf(k: float, n: float, g, shape: float = PRIOR_SHAPE,
                 rate: float = PRIOR_RATE) -> float:
    """P(K_D <= k) for a single share or a mixture over past-vote shares."""
    gs, w = _shares_and_weights(n, g, shape, rate)
    p = (rate + gs) / (rate + 1.0)
    return float(stats.nbinom.cdf(k, shape + n, p) @ w)


def forecast_quantile(q: float, n: float, g, shape: float = PRIOR_SHAPE,
                      rate: float = PRIOR_RATE) -> int:
    """Smallest k with P(K_D <= k) >= q."""
    ks, pmf = _forecast_grid(n, g, shape, rate)
    return int(ks[min(np.searchsorted(np.cumsum(pmf), q, side="left"), len(ks) - 1)])


# ---------------------------------------------------------------------------
# Credibility of the deadline result
# ---------------------------------------------------------------------------

def _margin(yes: float, no: float, tau: float) -> float:
    """Signed weighted lead: positive iff the yes share exceeds tau."""
    return (1.0 - tau) * yes - tau * no


def _betabinom_cdf(x: np.ndarray, k: np.ndarray, a, b) -> np.ndarray:
    """P(S <= x[i]) for S ~ BetaBinomial(k[i], a[i], b[i]), all i at once."""
    kmax = int(k.max())
    smax = int(min(kmax, max(0.0, float(np.max(x)))))       # only s <= x is ever summed
    s = np.arange(0, smax + 1)
    j = k[:, None] - s[None, :]                               # k - s, negative where s > k
    valid = j >= 0
    jj = np.where(valid, j, 0)
    lgf = special.gammaln(np.arange(0, kmax + 2) + 0.0)       # lgf[i + 1] = log i!
    if np.ndim(a) == 0 and np.ndim(b) == 0:
        # one (a, b) for every k: table look-ups only
        lga = special.gammaln(s + a)
        lgb = special.gammaln(np.arange(0, kmax + 1) + b)
        logpmf = (lgf[k + 1][:, None] - lgf[s + 1][None, :] - lgf[jj + 1]
                  + lga[None, :] + lgb[jj] - special.gammaln(k + a + b)[:, None]
                  - special.betaln(a, b))
    else:
        aa = np.broadcast_to(np.asarray(a, dtype=float), k.shape)[:, None]
        bb = np.broadcast_to(np.asarray(b, dtype=float), k.shape)[:, None]
        logpmf = (lgf[k + 1][:, None] - lgf[s + 1][None, :] - lgf[jj + 1]
                  + special.betaln(s[None, :] + aa, jj + bb) - special.betaln(aa, bb))
    pmf = np.where(valid & (s[None, :] <= x[:, None]), np.exp(logpmf), 0.0)
    return pmf.sum(axis=1)


def credibility_tempered(yes: float, no: float, g, eta=1.0, tau: float = 0.5,
                         shape: float = PRIOR_SHAPE, rate: float = PRIOR_RATE,
                         forecast=None) -> float:
    """Part 1's belief family averaged over the arrival forecast.

    Late yes votes S | K ~ BetaBinomial(K, 1 + eta Y, 1 + eta Z) and K is the
    forecast of votes to come.  ``eta`` is a number or a function of K
    (eta = 1 is random arrival, ``lambda k: c / k`` is the 2018 formula).
    ``forecast`` replaces the pace-based forecast by a given one, a pair
    (ks, pmf) with ks = 0, 1, ..., k_max; ``g`` is then ignored.
    Returns the probability that the side now ahead (yes iff its share
    exceeds tau) is still ahead at the deadline.
    """
    n = yes + no
    if forecast is None:
        ks, pk = _forecast_grid(n, g, shape, rate)
    else:
        ks, pk = np.asarray(forecast[0], dtype=int), np.asarray(forecast[1], dtype=float)
    thr = np.floor(tau * (n + ks) - yes + _EPS)          # yes wins iff S > thr
    if callable(eta):
        e = np.array([eta(k) if k > 0 else 1.0 for k in ks], dtype=float)
        below = _betabinom_cdf(thr, ks, 1.0 + e * yes, 1.0 + e * no)
    else:
        below = _betabinom_cdf(thr, ks, 1.0 + eta * yes, 1.0 + eta * no)
    below = np.clip(below, 0.0, 1.0)
    p_yes = float(pk @ (1.0 - below)) / float(pk.sum())
    return p_yes if _margin(yes, no, tau) > 0 else 1.0 - p_yes


def credibility_same(yes: float, no: float, g, tau: float = 0.5,
                     shape: float = PRIOR_SHAPE, rate: float = PRIOR_RATE,
                     forecast=None) -> float:
    """Credibility when late voters are like early voters (random arrival).

    Exact Bayes under the model with a uniform prior on the yes rate.
    """
    return credibility_tempered(yes, no, g, 1.0, tau, shape, rate, forecast)


def tipping_votes(yes: float, no: float, gap: float | None = None, tau: float = 0.5) -> float:
    """Number of late votes at which the current result tips.

    ``gap`` bounds how far the late voters' yes share may move against the
    current winner relative to the votes cast so far.  ``gap=None`` means no
    assumption: every late vote may go against the winner.  The result holds
    iff strictly fewer than the returned number of votes arrive when yes
    leads, and iff at most that many arrive when no leads (a tie keeps no).
    """
    n = yes + no
    xbar = yes / n
    if _margin(yes, no, tau) > 0:
        late = 0.0 if gap is None else max(0.0, xbar - gap)       # worst late yes share
        if late >= tau:
            return math.inf
        return (yes - tau * n) / (tau - late)                      # need K < this
    late = 1.0 if gap is None else min(1.0, xbar + gap)
    if late <= tau:
        return math.inf
    return (tau * n - yes) / (late - tau)                          # need K <= this


def credibility_gap(yes: float, no: float, g, gap: float | None, tau: float = 0.5,
                    shape: float = PRIOR_SHAPE, rate: float = PRIOR_RATE) -> float:
    """Credibility when late voters may differ from early voters by up to ``gap``.

    The probability that so few votes are still to come that the result
    survives even if their yes share is ``gap`` worse for the current winner.
    ``gap=None`` is the assumption-free case (see ``credibility_any``).
    """
    k_star = tipping_votes(yes, no, gap, tau)
    if math.isinf(k_star):
        return 1.0
    if _margin(yes, no, tau) > 0:
        k_ok = math.ceil(k_star - _EPS) - 1                        # K < k_star
    else:
        k_ok = math.floor(k_star + _EPS)                           # K <= k_star
    if k_ok < 0:
        return 0.0
    return forecast_cdf(k_ok, yes + no, g, shape, rate)


def credibility_any(yes: float, no: float, g, tau: float = 0.5,
                    shape: float = PRIOR_SHAPE, rate: float = PRIOR_RATE) -> float:
    """Credibility with no assumption about how late voters vote.

    For a simple majority this is the probability that fewer votes are still
    to come than the current lead in votes.
    """
    return credibility_gap(yes, no, g, None, tau, shape, rate)


def credibility_two(yes: float, no: float, g_yes, g_no, tau: float = 0.5,
                    side_shape: float = SIDE_SHAPE) -> float:
    """Credibility when yes and no votes each have their own arrival curve.

    ``g_yes`` (``g_no``) is the share of the yes (no) votes' own curve that
    has elapsed.  Each side's votes still to come are NegBin(count +
    side_shape, g_side), independently: a vote from the side that tends to
    arrive late stands for more votes still to come.  With g_yes == g_no and
    side_shape a/2 this is one shared process with a Gamma(a, 0) prior on the
    scale and a Beta(a/2, a/2) prior on the yes rate.

    Arrays of equal length are read as pairs of shares, one pair per past
    vote.  The result is averaged over every pair with the weights the model
    implies: the marginal likelihood of the tally given a pair is proportional
    to (g_yes g_no)^(-side_shape), so the weights are equal only for
    side_shape = 0.
    """
    gy = np.atleast_1d(np.asarray(g_yes, dtype=float))
    gz = np.atleast_1d(np.asarray(g_no, dtype=float))
    if gy.shape != gz.shape:
        raise ValueError("g_yes and g_no must have the same length")
    ok = (gy > 0) & (gz > 0)
    gy, gz = gy[ok], gz[ok]
    if len(gy) == 0 or np.any(gy > 1) or np.any(gz > 1):
        raise ValueError("shares must be in (0, 1]")
    logw = -side_shape * (np.log(gy) + np.log(gz))
    w = np.exp(logw - logw.max())
    w /= w.sum()
    yes_leads = _margin(yes, no, tau) > 0
    gy = np.minimum(gy, 1.0 - 1e-12)          # a finished curve leaves no votes to come
    gz = np.minimum(gz, 1.0 - 1e-12)
    a_max = int(np.max(stats.nbinom.ppf(1.0 - _TAIL, yes + side_shape, gy))) + 1
    a = np.arange(0, a_max + 1)
    # yes wins iff (1-tau)(Y+a) - tau(Z+b) > 0  <=>  b < (1-tau)(Y+a)/tau - Z
    b_max = np.ceil((1.0 - tau) * (yes + a) / tau - no - _EPS) - 1
    pmf_yes = stats.nbinom.pmf(a[:, None], yes + side_shape, gy[None, :])
    cdf_no = stats.nbinom.cdf(b_max[:, None], no + side_shape, gz[None, :])
    p_yes = (pmf_yes * cdf_no).sum(axis=0) / pmf_yes.sum(axis=0)
    return float((p_yes if yes_leads else 1.0 - p_yes) @ w)


# ---------------------------------------------------------------------------
# Closed-form approximations (the quorum curves)
# ---------------------------------------------------------------------------

def score(yes: float, no: float, g: float, tau: float = 0.5) -> float:
    """Normal score of the current result under random arrival.

    For a simple majority this is |Y - Z| / sqrt(n (1 - g)): part 1's
    random-arrival score with the share of the arrival curve elapsed in place
    of turnout.  Credibility is approximately Phi(score).
    """
    if not 0.0 < g <= 1.0:
        raise ValueError("g, the share of the arrival curve elapsed, must be in (0, 1]")
    if g == 1.0:
        return math.inf
    var = ((1.0 - tau) ** 2 * yes + tau ** 2 * no) * (1.0 - g)
    return abs(_margin(yes, no, tau)) / math.sqrt(var)


def score_two(yes: float, no: float, g_yes: float, g_no: float, tau: float = 0.5) -> float:
    """Signed normal score with one arrival curve per side.

    Each vote is weighted by one over the share of its side's curve that has
    elapsed.  Positive means yes is expected to win at the deadline; the
    credibility of that is approximately Phi(score).  With g_yes == g_no the
    absolute value equals ``score``.
    """
    mean = (1.0 - tau) * yes / g_yes - tau * no / g_no
    var = ((1.0 - tau) ** 2 * yes * (1.0 - g_yes) / g_yes ** 2
           + tau ** 2 * no * (1.0 - g_no) / g_no ** 2)
    if var == 0.0:
        return math.copysign(math.inf, mean)
    return mean / math.sqrt(var)


def score_error_bound(n: int, g: float, tau: float = 0.5, shape: float = PRIOR_SHAPE) -> float:
    """Upper bound on |credibility of acceptance - Phi(signed score)| for every
    tally of n votes under random arrival (prior rate 0).

    The constant of the paper's theorem "the clock replaces turnout" over
    sqrt(n): a Berry-Esseen term, two terms for the centring and scaling of
    the score, and one for the prior shape.  It is valid, not sharp.
    """
    lo, hi = min(tau, 1.0 - tau), max(tau, 1.0 - tau)
    r = hi / lo
    kappa = ((9.0 - 9.0 * g + g * g) / (1.0 - g)) ** 0.75
    c = (0.8 * r * kappa + abs(1.0 - 2.0 * tau) * math.sqrt(1.0 - g) / (math.sqrt(2.0 * math.pi) * lo)
         + r * r / 4.0 + abs(shape - 2.0) / math.sqrt(2.0))
    return c / math.sqrt(n)


def lead_required_same(n: float, g: float, z: float) -> float:
    """Lead (yes share minus one half) needed at score z under random arrival."""
    return 0.5 * z * math.sqrt((1.0 - g) / n)


def lead_required_any(n: float, g: float, z: float) -> float:
    """Lead (yes share minus one half) needed with no assumption on late voters.

    Normal approximation to ``credibility_any`` for a single share g: the
    lead in votes must exceed the forecast of votes to come plus z standard
    deviations of that forecast.
    """
    return 0.5 * ((1.0 - g) / g + z * math.sqrt((1.0 - g) / n) / g)


# ---------------------------------------------------------------------------
# Bursts and the arrival curve
# ---------------------------------------------------------------------------

def burst_pvalue(in_window: int, n: int, g_start: float, g_now: float) -> float:
    """Tail probability of seeing at least ``in_window`` of the n votes so far
    arrive after the curve reached ``g_start``.

    Under the model the count is Binomial(n, 1 - g_start / g_now) whatever
    the size of the vote, so a small value flags a burst.
    """
    if not 0.0 <= g_start <= g_now <= 1.0 or g_now == 0.0:
        raise ValueError("need 0 <= g_start <= g_now <= 1 and g_now > 0")
    return float(stats.binom.sf(in_window - 1, n, 1.0 - g_start / g_now))


class ArrivalCurve:
    """Empirical arrival curve G learned from past votes.

    Each past vote contributes its own curve (share of its deadline total in
    by time t); G is their average, so large votes do not dominate.
    ``shares(t)`` returns the individual curves at time t for use as a
    mixture in the forecast and credibility functions.
    """

    def __init__(self, deadline: float, grid: int = 400):
        self.deadline = float(deadline)
        self.t = np.linspace(0.0, self.deadline, grid + 1)
        self.g = None
        self.curves = None

    def fit(self, votes: Iterable[Sequence[float]]) -> "ArrivalCurve":
        curves = []
        for times in votes:
            x = np.sort(np.asarray(times, dtype=float))
            x = x[x <= self.deadline]
            if len(x) == 0:
                continue
            curves.append(np.searchsorted(x, self.t, side="right") / len(x))
        if not curves:
            raise ValueError("no past votes to learn the arrival curve from")
        self.curves = np.asarray(curves)
        self.g = self.curves.mean(axis=0)
        self.g[-1] = 1.0
        return self

    def __call__(self, t):
        if self.g is None:
            raise RuntimeError("fit the curve first")
        return np.interp(np.clip(t, 0.0, self.deadline), self.t, self.g)

    def shares(self, t: float) -> np.ndarray:
        """Share of each past vote's deadline total that was in by time t."""
        if self.g is None:
            raise RuntimeError("fit the curve first")
        i = int(np.searchsorted(self.t, min(max(t, 0.0), self.deadline), side="right")) - 1
        return self.curves[:, i]
