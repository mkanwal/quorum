"""The rule with learned links and a fixed allowance, run once on vote calls it was not built on.

Usage:  python delegation_fixed_allowance.py vote_calls.csv [last|first] [half|YYYY-MM-DD]

Nothing is chosen here. The settings are the ones chosen on Polkadot's referenda of the
second half of 2024 (delegation_polkadot_allowance.py): all links (sparseness 0), full
strength (1), correlation 1. Everything else is as there: head count, threshold one half,
c = 10, members = the accounts that end up voting directly, links learned only from
referenda that had ended before the one at hand, credibility after every direct vote.

The referenda that are scored are those whose first vote is at or after the split:
"half" (the default) is the median first-vote time of the referenda with at least 30
direct votes, so the earlier half only teaches links; a date gives a fixed split, which
is how this script is checked against the Polkadot numbers it must reproduce.

Written before any Kusama vote was downloaded; see kusama-preregistration.md.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import delegation_polkadot as pk
import delegation_polkadot_allowance as al

Z, STRENGTH, CORRELATION = 0.0, 1.0, 1.0
LEVELS = (0.9, 0.95, 0.99)
BOOT = 4000


def wrong_at(paths, truths, level):
    called, wrong = 0, 0
    for cr, tr in zip(paths, truths):
        hit = np.flatnonzero((cr >= level) | (cr <= 1 - level))
        if len(hit):
            called += 1
            wrong += int((cr[hit[0]] >= level) != tr)
    return called, wrong


if __name__ == "__main__":
    path = sys.argv[1]
    keep = sys.argv[2] if len(sys.argv) > 2 else "last"
    split = sys.argv[3] if len(sys.argv) > 3 else "half"
    print(f"each member's {keep} vote call; settings fixed in advance: sparseness {Z}, strength {STRENGTH}, correlation {CORRELATION}")
    els, n_active = pk.elections(pk.load_calls(path, keep=keep))
    starts = pd.Series([e["start"] for e in els])
    cut = starts.sort_values().iloc[len(starts) // 2] if split == "half" else pd.Timestamp(split)
    al.ZS, al.RHOS, al.VARRHOS = (Z,), (STRENGTH,), tuple(sorted({0.0, CORRELATION}))
    al.LEVELS = LEVELS
    al.VALID_FROM = al.TEST_FROM = cut
    data, sizes, truths = al.run(els, n_active)
    d, n, t = data["test"], sizes["test"], truths["test"]
    print(f"== {len(n)} referenda scored, first vote from {cut} on; {int((starts < cut).sum())} earlier referenda only teach links ==")
    rules = (("no delegation", "none"), ("learned links, no allowance", (Z, STRENGTH, 0.0)),
             ("learned links with the allowance", (Z, STRENGTH, CORRELATION)))
    per = {name: np.array([al.log_loss(cr, tr) for cr, tr in zip(d[k], t)]) for name, k in rules}
    for name, k in rules:
        print(f"  {name} (log loss {per[name].mean():.4f}): " + al.level_table(d[k], n, t))
    rng = np.random.default_rng(20261226)
    diff = per["learned links with the allowance"] - per["no delegation"]
    draws = rng.integers(0, len(diff), size=(BOOT, len(diff)))
    lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
    print(f"== the measures written down in advance ==")
    print(f"  A, forecast: log loss with the allowance minus without delegation {diff.mean():+.4f}, interval {lo:+.4f} to {hi:+.4f} "
          f"(bootstrap over referenda): {'PASS' if hi < 0 else 'FAIL'}")
    ok = True
    for level in LEVELS:
        called, wrong = wrong_at(d[(Z, STRENGTH, CORRELATION)], t, level)
        share = wrong / max(called, 1)
        ok &= share <= 1 - level + 1e-12
        print(f"  B, level {level}: wrong {wrong} of {called} calls ({share:.4f}), allowed {1 - level:.2f}: "
              f"{'within' if share <= 1 - level + 1e-12 else 'OVER'}")
    print(f"  B, within the stated level at all three levels: {'PASS' if ok else 'FAIL'}")
    called, wrong = wrong_at(d[(Z, STRENGTH, 0.0)], t, 0.99)
    print(f"  C, links without the allowance at level 0.99: wrong {wrong} of {called} ({wrong / max(called, 1):.4f}); "
          f"overconfident (above 0.01): {'yes' if wrong / max(called, 1) > 0.01 else 'no'}")
    if len(n) < 100:
        print("  fewer than 100 referenda scored: too few to settle anything, by the rule written down in advance")
