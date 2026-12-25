"""The allowance chosen on Polkadot's 2024 referenda, applied unchanged to Wikipedia's elections.

Usage:  python delegation_allowance_transfer.py wiki-RfA.txt.gz SPARSENESS STRENGTH CORRELATION

Wikipedia's adminship elections played no part in designing or choosing the allowance for
learned links (delegation_polkadot_allowance.py), and the rule had never been run on them
with links. Here the rule is watched vote by vote on the elections from 2008 on with at
least 30 votes, links learned only from elections that had ended earlier, members = the
final voters, head count, threshold 0.75 (the share of support around which these
elections are decided; the real decision is a judgement by a bureaucrat), c = 10.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import delegation_learned as dl
import delegation_polkadot_allowance as al

MAJORITY = 0.75

if __name__ == "__main__":
    path, z, r, vr = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    al.ZS = tuple(sorted({0.0, z}))
    al.RHOS = tuple(sorted({1.0, r}))
    al.VARRHOS = tuple(sorted({0.0, vr}))
    al.VALID_FROM = pd.Timestamp("2008-01-01")
    al.TEST_FROM = pd.Timestamp("2008-01-01")
    els, n_active = dl.elections(dl.load(path))
    data, sizes, truths = al.run(els, n_active, majority=MAJORITY)
    d, n, t = data["test"], sizes["test"], truths["test"]
    print(f"== Wikipedia, {len(n)} elections from 2008 on, threshold {MAJORITY}; settings from Polkadot: sparseness {z}, strength {r}, "
          f"correlation {vr} ==")
    for name, k in (("no delegation", "none"), ("learned links, no allowance", (0.0, 1.0, 0.0)),
                    ("learned links with the Polkadot settings", (z, r, vr))):
        loss = float(np.mean([al.log_loss(cr, tr) for cr, tr in zip(d[k], t)]))
        print(f"  {name} (log loss {loss:.4f}): " + al.level_table(d[k], n, t))
