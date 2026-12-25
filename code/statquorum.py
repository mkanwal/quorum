"""Statistical quorum: reference implementation.

Two layers live here.

1. ``legacy_*`` functions are a faithful Python port of the Mathematica notebook
   ``Statistical Quorum.nb`` (the 2018 formulation). They exist so that the old
   results stay reproducible, and their quirks are kept on purpose. The notebook's
   stored outputs come from two versions of the formula: most use ``c = 10``, while
   the dynamic-quorum cell and Table 1 of the 2018 draft were computed with
   ``c = 1`` (see ``test_statquorum.py``).

2. The remaining functions implement the quantities the theory paper is built on:
   the exact identity linking the tally to the full-membership result, the
   lead-versus-turnout curves under each assumption about non-voters, and the
   tipping points of an observed tally.

Conventions
-----------
A vote is a number in [0, 1] (0 = no, 1 = yes; a range vote v in [-1, 1] maps to
(v + 1) / 2). ``yes`` and ``no`` are effective counts: ``yes`` is the sum of the
votes cast and ``no`` is the number of votes cast minus ``yes``. ``population`` is
the number of eligible members after removing explicit abstentions. The proposal
passes if the mean vote of the whole population exceeds ``majority``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats

# Above this many outstanding votes the Beta-binomial is replaced by its
# continuous limit (the share of outstanding yes votes is Beta distributed).
_LARGE_K = 2_000_000


# ---------------------------------------------------------------------------
# Legacy layer: port of the 2018 notebook
# ---------------------------------------------------------------------------

def _legacy_stats(yes: float, no: float, population: int, abstentions: int = 0,
                  majority: float = 0.5) -> tuple[float, float, int, int]:
    """Return (yes, no, yes_votes_needed, remaining_voters) as the notebook does."""
    effective_population = population - abstentions
    cast = yes + no
    threshold = majority * effective_population
    yes_votes_needed = math.floor(threshold - yes)
    remaining = effective_population - cast
    return yes, no, yes_votes_needed, int(round(remaining))


def _predictive_sf(v: int, k: int, a: float, b: float) -> float:
    """P(nu > v) for nu ~ BetaBinomial(k, a, b), with a continuous limit for huge k."""
    if k > _LARGE_K:
        return float(stats.beta.sf(v / k, a, b))
    return float(stats.betabinom.sf(v, k, a, b))


def legacy_credibility(yes: float, no: float, population: int, abstentions: int = 0,
                       majority: float = 0.5, c: float = 10.0,
                       prior: tuple[float, float] = (1.0, 1.0),
                       leading: bool = True) -> float:
    """Credibility of the current outcome under the 2018 formula (paper Eq. 3).

    The outstanding ``K`` votes are predicted with a Beta-binomial whose Beta
    parameters are ``prior + c * (yes, no) / K``. With ``leading=True`` the
    credibility of whichever side currently leads is returned, as in the notebook;
    with ``leading=False`` the probability that the proposal passes is returned.
    """
    yes, no, needed, k = _legacy_stats(yes, no, population, abstentions, majority)
    if k <= 0:
        passes = 1.0 if yes > majority * (population - abstentions) else 0.0
    else:
        passes = _predictive_sf(needed, k, prior[0] + yes * c / k, prior[1] + no * c / k)
    if leading and passes < 0.5:
        return 1.0 - passes
    return passes


def legacy_dynamic_credibility(yes: float, no: float, population: int, rate: float,
                               abstentions: int = 0, decay: float = 1 / math.sqrt(2),
                               bound: float = 0.95, majority: float = 0.5,
                               c: float = 10.0) -> float:
    """Dynamic statistical quorum as coded in the notebook (single proposal).

    A high-probability upper bound on the number of votes still to arrive is taken
    from a Poisson distribution with mean ``rate * (K / N) / ln(1 / decay)``; the
    population is shrunk to the votes cast plus that bound, and the resulting
    credibility is multiplied by ``bound``.

    Legacy quirks kept for parity: the bound is one larger than the Poisson
    quantile (the notebook increments after the test), and votes cast includes
    abstentions when the population is shrunk.
    """
    effective_population = population - abstentions
    cast = yes + no
    remaining_voters = effective_population - cast
    lam = rate * (remaining_voters / effective_population) / math.log(1 / decay)
    probability, remaining = 0.0, 0
    while probability < bound:
        probability += stats.poisson.pmf(remaining, lam)
        remaining += 1
    new_population = min(population, int(round(cast + abstentions + remaining)))
    return legacy_credibility(yes, no, new_population, abstentions, majority, c) * bound


def legacy_competing_credibility(tallies: Sequence[tuple[float, float]], population: int,
                                 c: float = 10.0,
                                 prior: tuple[float, float] = (1.0, 1.0)) -> float:
    """Probability that the first proposal ends with more yes votes than every other.

    Port of the notebook's ``computeCompetingCredibility`` (paper Eq. 5). ``tallies``
    is a list of (yes, no) pairs, the first being the proposal of interest. The
    proposals are treated as independent, which is an assumption of the 2018 draft.
    """
    yes1, no1 = tallies[0]
    k1 = int(round(population - yes1 - no1))
    a1, b1 = prior[0] + yes1 * c / k1, prior[1] + no1 * c / k1
    credibility = 1.0
    for yes_i, no_i in tallies[1:]:
        k_i = int(round(population - yes_i - no_i))
        a_i, b_i = prior[0] + yes_i * c / k_i, prior[1] + no_i * c / k_i
        lead = math.ceil(yes1 - yes_i)
        ks = np.arange(lead, k_i + 1)
        if ks.size == 0:
            continue
        overtaken = np.sum(stats.betabinom.pmf(ks, k_i, a_i, b_i)
                           * stats.betabinom.cdf(yes_i + ks - yes1, k1, a1, b1))
        credibility *= 1.0 - float(overtaken)
    return credibility


# ---------------------------------------------------------------------------
# Baseline: votes arrive in random order
# ---------------------------------------------------------------------------

def random_arrival_credibility(yes: float, no: float, population: int,
                               majority: float = 0.5,
                               prior: tuple[float, float] = (1.0, 1.0),
                               leading: bool = True) -> float:
    """Posterior probability of the outcome when voters are a random sample.

    Uniform prior on the yes share and exchangeable votes give a Beta-binomial
    posterior predictive for the outstanding votes with parameters
    ``prior + (yes, no)``. This is the 2018 formula with ``c`` replaced by the
    number of outstanding votes.
    """
    yes, no, needed, k = _legacy_stats(yes, no, population, 0, majority)
    if k <= 0:
        passes = 1.0 if yes > majority * population else 0.0
    else:
        passes = _predictive_sf(needed, k, prior[0] + yes, prior[1] + no)
    if leading and passes < 0.5:
        return 1.0 - passes
    return passes


# ---------------------------------------------------------------------------
# The identity and the lead-versus-turnout curves
# ---------------------------------------------------------------------------

def tempered_credibility(yes: float, no: float, population: int, eta: float,
                         majority: float = 0.5,
                         prior: tuple[float, float] = (1.0, 1.0)) -> float:
    """Probability that the proposal passes when each vote cast counts as ``eta`` random draws.

    The yes rate among the ``K`` outstanding votes is given the tempered posterior
    ``Beta(prior + eta * (yes, no))`` and the outstanding yes votes are binomial given
    that rate. ``eta = 1`` is random arrival; ``eta = c / K`` is the 2018 formula.
    """
    k = int(round(population - yes - no))
    if k <= 0:
        return 1.0 if yes > majority * population else 0.0
    needed = math.floor(majority * population - yes)
    return _predictive_sf(needed, k, prior[0] + eta * yes, prior[1] + eta * no)


def rule_credibility(yes: float, no: float, population: int, c: float = 10.0,
                     majority: float = 0.5) -> float:
    """Credibility of acceptance under the recommended rule.

    Every vote cast counts as ``c / population`` of a random draw from the non-voters,
    the same weight from the first vote to the last, so the votes cast count together as
    ``c * turnout`` draws whatever the size of the community.
    """
    return tempered_credibility(yes, no, population, eta=c / population, majority=majority)


def rule_implied_correlation(turnout: float, population: int, c: float = 10.0) -> float:
    """Correlation between voting and opinion that the recommended rule allows for.

    At an even tally in a large community this is about
    ``sqrt(f * (1 - f) / (3 + c * f))``: 0.18 at half turnout for ``c = 10``.
    See ``tempered_implied_correlation``.
    """
    return tempered_implied_correlation(turnout, population, c / population)


def tempered_implied_correlation(turnout: float, population: int, eta: float) -> float:
    """Root-mean-square data defect correlation implied by a tempered posterior.

    First-order value at an even tally with the uniform prior:
    ``sqrt(f * (1 - f) * (1 / (3 + eta * n) + 1 / K))``. The 3 is the prior (two
    pseudo-votes, plus one from the Beta variance), which does not wash out when the
    votes cast count as only a few draws. With ``eta = 1`` this is close to
    ``1 / sqrt(N)`` (random arrival). ``tempered_exact_correlation`` gives the value
    without the first-order step.
    """
    n = turnout * population
    k = population - n
    return math.sqrt(turnout * (1 - turnout) * (1 / (3 + eta * n) + 1 / k))


def tempered_exact_correlation(yes: float, no: float, population: int, eta: float) -> float:
    """Root-mean-square data defect correlation under the tempered belief at a tally.

    Uses the identity ``xbar - mu = rho * sigma * sqrt((1 - f) / f)`` for every possible
    number of outstanding yes votes, weighted by the belief.
    """
    n = yes + no
    k = int(round(population - n))
    f = n / population
    s = np.arange(k + 1)
    weights = stats.betabinom.pmf(s, k, 1 + eta * yes, 1 + eta * no)
    mu = (yes + s) / population
    sigma = np.sqrt(mu * (1 - mu))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(sigma > 0, (yes / n - mu) / (sigma * math.sqrt((1 - f) / f)), 0.0)
    return math.sqrt(float(np.sum(weights * rho ** 2)))


def data_defect_correlation(votes: Sequence[float], voted: Sequence[bool]) -> float:
    """Finite-population correlation between having voted and one's vote.

    For any population and any participation pattern,
    ``mean(votes[voted]) - mean(votes) == rho * sqrt((1 - f) / f) * std(votes)``
    with ``f`` the turnout and ``std`` the population standard deviation
    (Meng 2018, Annals of Applied Statistics 12(2)).
    """
    x = np.asarray(votes, dtype=float)
    r = np.asarray(voted, dtype=float)
    return float(np.corrcoef(r, x)[0, 1])


def lead_required_no_assumption(turnout: float, majority: float = 0.5) -> float:
    """Lead over ``majority`` needed if non-voters may all be opposed.

    The proposal is certain to pass iff ``turnout * yes_share > majority``,
    i.e. yes votes alone form the required majority of the whole population.
    """
    return majority / turnout - majority


def lead_required_bounded_correlation(turnout: float, rho: float,
                                      majority: float = 0.5) -> float:
    """Lead needed if |corr(voted, vote)| <= rho.

    Tight: a yes/no population with correlation exactly ``rho`` and population
    yes share exactly ``majority`` attains it. Valid as stated for
    ``majority <= 1/2 + 1 / (2 * sqrt(1 + rho**2 * (1 - f) / f))``, which always
    includes the simple majority.
    """
    return rho * math.sqrt((1 - turnout) / turnout) * math.sqrt(majority * (1 - majority))


def lead_required_random_arrival(turnout: float, population: int, z: float,
                                 majority: float = 0.5) -> float:
    """Lead needed when voters are a uniformly random subset, at ``z`` standard errors.

    Under random arrival E[rho^2] = 1 / (population - 1), so this is the bounded
    correlation curve with rho = z / sqrt(population - 1). A fixed ``z`` gives a
    guarantee at one look; watching the tally continuously needs a larger,
    time-uniform ``z``.
    """
    return lead_required_bounded_correlation(turnout, z / math.sqrt(population - 1), majority)


def lead_required_early_bloc(turnout: float, bloc: float, majority: float = 0.5) -> float:
    """Lead that an early bloc of yes voters can fake.

    A share ``bloc`` of the population all vote yes and all vote first; everyone
    else arrives in random order. With the true population yes share equal to
    ``majority`` the tally shows this lead (sampling noise of the others aside).
    ``bloc == majority`` reproduces :func:`lead_required_no_assumption`.
    """
    if turnout < bloc:
        raise ValueError("turnout cannot be below the bloc share once the bloc has voted")
    return bloc * (1 - majority) / (1 - bloc) * (1 - turnout) / turnout


def lead_required_adaptive_quorum_biasing(turnout: float) -> float:
    """Lead over one half demanded by Polkadot's adaptive quorum biasing (positive bias).

    A referendum passes when ``aye * sqrt(turnout) > nay``, so the yes share needed
    among votes cast is ``1 / (1 + sqrt(turnout))``. In the terms used here the rule
    tolerates a voter/non-voter gap of up to ``1 / (2 * (1 + sqrt(turnout)) ** 2)``.
    """
    return 1.0 / (1.0 + math.sqrt(turnout)) - 0.5


def legacy_implied_correlation(turnout: float, c: float = 10.0) -> float:
    """Correlation the 2018 formula implicitly allows at a given turnout.

    The formula treats the votes cast as ``c * f / (1 - f)`` random draws about
    the non-voters, which corresponds to a data defect correlation of at most
    ``(1 - f) / sqrt(c)``. This ignores the uniform prior and is an upper bound; with
    the prior, ``tempered_implied_correlation`` gives 0.14 at half turnout for
    ``c = 10`` where this function gives 0.16.
    """
    return (1 - turnout) / math.sqrt(c)


@dataclass(frozen=True)
class TippingPoints:
    """How unrepresentative the voters would have to be for the outcome to flip."""
    turnout: float
    yes_share: float
    lead: float
    nonvoter_yes_share: float   #: non-voter yes share at which the outcome flips
    gap: float                  #: voters' yes share minus that non-voter share
    correlation: float          #: data defect correlation at the tipping point
    early_bloc: float           #: early yes bloc (share of population) that could fake the lead


def tipping_points(yes: float, no: float, population: int,
                   majority: float = 0.5) -> TippingPoints:
    """Tipping points of an observed tally in which yes leads.

    For a tally in which no leads, swap the arguments and use ``1 - majority``.
    """
    cast = yes + no
    turnout = cast / population
    yes_share = yes / cast
    lead = yes_share - majority
    nonvoter = (majority * population - yes) / (population - cast)
    correlation = lead / (math.sqrt((1 - turnout) / turnout) * math.sqrt(majority * (1 - majority)))
    a = lead * turnout / (1 - turnout)
    return TippingPoints(turnout, yes_share, lead, nonvoter, yes_share - nonvoter,
                         correlation, a / (a + 1 - majority))
