"""Calibration at the moment of the call, in both directions, for three communities.

Usage:  python delegation_calibration.py polkadot_vote_calls.csv kusama_vote_calls.csv wiki-RfA.txt.gz

A later, descriptive analysis (written after the Kusama test had been run and reported;
it changes nothing in that test's verdict). For each rule and each level, a call is made
the first time the credibility is at least the level or at most one minus the level. The
confidence the rule states at that moment is max(C, 1 - C), which is at least the level
and usually above it. If the rule's probabilities are honest, a call made at stated
confidence q is right with probability q, also at a stopping time (the credibility is a
martingale under the rule's own model). So the benchmark for the share of right calls is
the mean stated confidence at the call, not the level.

Printed for each case: calls, mean stated confidence, share right with a 95% Wilson
interval, wrong calls observed and expected from the stated confidences, and a two-sided
p-value for the observed count under the stated confidences (referenda treated as
independent; 200,000 simulated sets of calls). A share right above the stated confidence
means the rule is too cautious (it waits longer than it needs to); below means it is too
sure. Settings as in delegation_fixed_allowance.py: all links, strength 1, correlation 1.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats

import delegation_learned as dl
import delegation_polkadot as pk
import delegation_polkadot_allowance as al

Z, STRENGTH, CORRELATION = 0.0, 1.0, 1.0
LEVELS = (0.9, 0.95, 0.99)
SIMS = 200000
RULES = (("no delegation", "none"), ("learned links, no allowance", (Z, STRENGTH, 0.0)),
         ("learned links with the allowance", (Z, STRENGTH, CORRELATION)))


def wilson(k: int, n: int) -> tuple[float, float]:
    lo, hi = stats.binomtest(k, n).proportion_ci(0.95, method="wilson")
    return float(lo), float(hi)


def report(name: str, els, n_active, cut, majority, rng) -> None:
    al.ZS, al.RHOS, al.VARRHOS = (Z,), (STRENGTH,), tuple(sorted({0.0, CORRELATION}))
    al.VALID_FROM = al.TEST_FROM = cut
    data, sizes, truths = al.run(els, n_active, majority=majority)
    d, t = data["test"], truths["test"]
    print(f"== {name}: {len(t)} votes scored, threshold {majority} ==")
    for rule, k in RULES:
        for level in LEVELS:
            conf, right = [], []
            for cr, tr in zip(d[k], t):
                hit = np.flatnonzero((cr >= level) | (cr <= 1 - level))
                if len(hit):
                    c = cr[hit[0]]
                    conf.append(max(c, 1 - c))
                    right.append((c >= level) == tr)
            conf, right = np.array(conf), np.array(right)
            n, wrong = len(conf), int((~right).sum())
            lo, hi = wilson(n - wrong, n)
            expected = float((1 - conf).sum())
            draws = np.zeros(SIMS, dtype=np.int32)
            for start in range(0, SIMS, 20000):
                draws[start:start + 20000] = (rng.random((20000, n)) > conf[None, :]).sum(axis=1)
            p_more, p_less = float((draws >= wrong).mean()), float((draws <= wrong).mean())
            p = min(1.0, 2 * min(p_more, p_less))
            verdict = "as stated" if p >= 0.05 else ("too sure" if wrong > expected else "too cautious")
            print(f"  {rule}, level {level}: calls {n}, stated confidence {conf.mean():.5f}, right {1 - wrong / n:.4f} "
                  f"({lo:.4f} to {hi:.4f}); wrong {wrong}, expected {expected:.1f}, p {p:.4f}: {verdict}")


if __name__ == "__main__":
    rng = np.random.default_rng(20261227)
    els, n_active = pk.elections(pk.load_calls(sys.argv[1], keep="last"))
    report("Polkadot, referenda from 2025 on", els, n_active, pd.Timestamp("2025-01-01"), 0.5, rng)
    els, n_active = pk.elections(pk.load_calls(sys.argv[2], keep="last"))
    starts = pd.Series([e["start"] for e in els])
    report("Kusama, later half of referenda", els, n_active, starts.sort_values().iloc[len(starts) // 2], 0.5, rng)
    els, n_active = dl.elections(dl.load(sys.argv[3]))
    report("Wikipedia, elections from 2008 on", els, n_active, pd.Timestamp("2008-01-01"), 0.75, rng)
