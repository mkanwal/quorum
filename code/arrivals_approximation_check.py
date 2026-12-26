"""Largest error of the normal approximations over every tally.

Usage:  python arrivals_approximation_check.py

Prints, for the one-process score (Theorem "the clock replaces turnout") and
the two-process score, the largest absolute difference between the exact
credibility of acceptance and Phi(score) over all tallies with Y + Z = n,
and that difference times sqrt(n).  The theorems bound the latter by a
constant; these are the values quoted after them in the paper.
"""

from __future__ import annotations

import math

from scipy import stats

import arrivals as ar


def sup_error_one(n: int, g: float, tau: float) -> float:
    worst = 0.0
    for y in range(n + 1):
        z = n - y
        c = ar.credibility_same(y, z, g, tau)
        m = (1 - tau) * y - tau * z
        p_yes = c if m > 0 else 1 - c
        s = m / math.sqrt(((1 - tau) ** 2 * y + tau ** 2 * z) * (1 - g))
        worst = max(worst, abs(p_yes - stats.norm.cdf(s)))
    return worst


def sup_error_two(n: int, gy: float, gz: float, tau: float) -> float:
    worst = 0.0
    for y in range(n + 1):
        z = n - y
        c = ar.credibility_two(y, z, gy, gz, tau)
        p_yes = c if (1 - tau) * y - tau * z > 0 else 1 - c
        worst = max(worst, abs(p_yes - stats.norm.cdf(ar.score_two(y, z, gy, gz, tau))))
    return worst


if __name__ == "__main__":
    print("One process (scale-invariant prior, uniform yes rate)")
    print(" tau    g     n   sup_error  sup*sqrt(n)")
    for tau in (0.5, 0.7):
        for g in (0.3, 0.6, 0.9):
            for n in (25, 50, 100, 200, 400):
                e = sup_error_one(n, g, tau)
                print(f"{tau:4.1f} {g:4.1f} {n:5d}   {e:.4f}     {e * math.sqrt(n):.3f}")
    print(f"\nTwo processes (a_s = {ar.SIDE_SHAPE})")
    print(" tau   g_y   g_z     n   sup_error  sup*sqrt(n)")
    for tau in (0.5, 0.7):
        for gy, gz in ((0.46, 0.34), (0.6, 0.6), (0.8, 0.5)):
            for n in (25, 100, 400, 1600):
                e = sup_error_two(n, gy, gz, tau)
                print(f"{tau:4.1f} {gy:5.2f} {gz:5.2f} {n:5d}   {e:.4f}     {e * math.sqrt(n):.3f}")
