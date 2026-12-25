"""Do aye and nay accounts share one arrival process on Polkadot OpenGov?

Usage:  python arrivals_polkadot.py [cache.pkl] [output_dir]

Downloads the timed vote calls of a random sample of 300 referenda from the
public Subsquare API (no key), caches them, and runs the same timing test as
arrivals_rfa.py.  Votes are counted by account (one account one vote), not by
tokens.  An account's time is its first vote call; its side is its last
standard vote (split and abstain votes are dropped).
"""

from __future__ import annotations

import json
import os
import pickle
import random
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats

API = "https://polkadot-api.subsquare.io/gov2/"
SAMPLE_SEED, SAMPLE_RANGE, SAMPLE_SIZE = 11, (300, 1900), 300


def _get(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": "research-client/1.0", "Accept": "application/json"})
    err = b""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read()
        except Exception as e:  # network errors are retried, then reported
            err = repr(e)[:200].encode()
            time.sleep(2 + 3 * attempt)
    return None, err


def download(cache: str) -> dict:
    random.seed(SAMPLE_SEED)
    idx = sorted(random.sample(range(*SAMPLE_RANGE), SAMPLE_SIZE))
    dot = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    for i in idx:
        if i in dot:
            continue
        s1, b1 = _get(API + f"referendums/{i}/vote-calls")
        s3, b3 = _get(API + f"referendums/{i}")
        if s1 == 200 and s3 == 200:
            d3, calls = json.loads(b3), json.loads(b1)
            slim = [dict(voter=x["voter"], t=x["indexer"]["blockTime"], std=bool(x.get("isStandard", False)),
                         aye=((x.get("vote", {}) or {}).get("vote", {}) or {}).get("isAye") if x.get("isStandard") else None)
                    for x in calls]
            dot[i] = dict(calls=slim, state=d3["onchainData"]["state"]["name"],
                          track=(d3.get("trackInfo") or {}).get("name"),
                          t0=d3["indexer"]["blockTime"], t1=d3["onchainData"]["state"]["indexer"]["blockTime"])
        time.sleep(0.25)
    pickle.dump(dot, open(cache, "wb"))
    return dot


def timing_table(dot: dict) -> pd.DataFrame:
    rows = []
    for i, d in dot.items():
        c = pd.DataFrame(d["calls"])
        if c.empty or d["t1"] <= d["t0"]:
            continue
        c = c.sort_values("t", kind="stable")
        first, last = c.groupby("voter").first(), c.groupby("voter").last()
        ok = last["std"] & last["aye"].notna()
        t = first.t[ok].to_numpy(dtype=float)
        aye = last.aye[ok].astype(bool).to_numpy()
        rel = np.clip((t - d["t0"]) / (d["t1"] - d["t0"]), 0, 1)
        ny, nz = int(aye.sum()), int((~aye).sum())
        if ny < 5 or nz < 5:
            continue
        u, p = stats.mannwhitneyu(t[aye], t[~aye], alternative="two-sided")
        auc = 1 - u / (ny * nz)        # P(an aye account votes before a nay account)
        row = dict(ref=i, state=d["state"], track=d["track"], life_days=(d["t1"] - d["t0"]) / 86400e3,
                   ny=ny, nz=nz, share=ny / (ny + nz), auc=auc, p=p,
                   z=(auc - 0.5) / np.sqrt((ny + nz + 1) / (12 * ny * nz)))
        for q in (0.1, 0.25, 0.5):
            row[f"g_aye_{int(q * 100)}"] = (rel[aye] <= q).mean()
            row[f"g_nay_{int(q * 100)}"] = (rel[~aye] <= q).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main(cache: str = "polkadot_calls_300.pkl", outdir: str = ".") -> None:
    dot = download(cache)
    T = timing_table(dot)
    rng = np.random.default_rng(7)
    boot = [T.auc.sample(len(T), replace=True, random_state=int(s)).mean() for s in rng.integers(0, 1e9, 2000)]
    print(f"referenda downloaded {len(dot)} | with >=5 aye and >=5 nay accounts {len(T)}")
    print(f"P(aye before nay): mean {T.auc.mean():.3f} (bootstrap 95% {np.percentile(boot, 2.5):.3f} to {np.percentile(boot, 97.5):.3f}); "
          f"aye earlier in {np.mean(T.auc > 0.5):.3f}")
    print(f"individually significant at 5%: {np.mean(T.p < 0.05):.3f} (aye earlier {np.mean((T.p < 0.05) & (T.auc > 0.5)):.3f}, "
          f"nay earlier {np.mean((T.p < 0.05) & (T.auc < 0.5)):.3f}); z mean {T.z.mean():.2f} sd {T.z.std():.2f}")
    for q in (10, 25, 50):
        print(f"in by {q}% of the referendum's life: aye {T[f'g_aye_{q}'].mean():.3f}, nay {T[f'g_nay_{q}'].mean():.3f}")
    print("by final state:", T.groupby("state").auc.agg(["mean", "size"]).round(3).to_dict("index"))
    T.to_csv(os.path.join(outdir, "polkadot_timing_test.csv"), index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
