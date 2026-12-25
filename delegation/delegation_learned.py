"""Learned links: predicting how later voters vote from who voted alike in the past.

Usage:  python delegation_learned.py /path/to/wiki-RfA.txt.gz

Data: Wikipedia Requests for Adminship, SNAP wiki-RfA (West et al., TACL 2014),
https://snap.stanford.edu/data/wiki-RfA.html. Each record names the voter (SRC), the
candidate (TGT), the vote (1 support, -1 oppose, 0 neutral) and a timestamp.

Question. In the delegation note a declared link says "with probability trust I vote as
my delegate does". A learned link is the same statement with the weight estimated from the
record: how often two members agreed in past votes, beyond what chance alone gives. Does
that predict real votes?

Design
------
* A vote is a (candidate, year, result) group of support and oppose votes with a readable
  timestamp, one vote per voter (the first), at least 30 votes. Neutral votes are dropped.
* Votes are replayed in order of their first timestamp. Links are learned only from votes
  whose last timestamp is earlier than the first timestamp of the vote being predicted.
* Link between members i and j: kappa_ij = max(0, sum_t (agree_t - chance_t)) /
  (sum_t (1 - chance_t) + LAMBDA), over past votes t on which both voted, where chance_t =
  pi_t^2 + (1 - pi_t)^2 and pi_t is the support share of vote t. LAMBDA pulls a link with a
  thin record towards zero.
* In a test vote (first timestamp in 2008 or later) the first quarter of the voters, in
  time order, are the "voters so far" and the rest are treated as members who have not
  voted yet. Each later voter i is predicted by
      p_i = (sum_j kappa_ij x_j + M * base_i) / (sum_j kappa_ij + M),
  summing over the voters so far, which is the note's prediction with learned weights
  kappa_ij / (sum_j kappa_ij + M) and the common belief base_i for the uncovered part.
* Four predictors are compared: the early share for everyone (the tally alone); the early
  share shifted by the member's own past lean (how far the member's votes sat from the
  support share of the votes they took part in); learned links with the early share as
  base; and learned links with the lean-shifted share as base.
* Only members with at least MIN_VOTES votes in the whole file can have links (a
  restriction to keep the pair tables small; other members get the base prediction).

What it cannot show. The test knows who the later voters turn out to be. A live rule in a
community without a fixed membership would not. In a community with a fixed membership the
non-voters are known, which is the setting of the note.
"""

from __future__ import annotations

import gzip
import sys

import numpy as np
import pandas as pd

LAMBDA = 1.0
M = 1.0
LEAN_PRIOR = 5.0
MIN_VOTES = 15
MIN_SIZE = 30
EARLY = 0.25
TEST_FROM = 2008


def load(path: str) -> pd.DataFrame:
    rows, cur = [], {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                if cur:
                    rows.append(cur)
                    cur = {}
                continue
            k, _, v = line.partition(":")
            if k in ("SRC", "TGT", "VOT", "RES", "YEA", "DAT"):
                cur[k] = v
    if cur:
        rows.append(cur)
    rfa = pd.DataFrame(rows)
    for c in ("VOT", "RES", "YEA"):
        rfa[c] = rfa[c].astype(int)
    dat = rfa.DAT.fillna("").str.strip()
    t = pd.to_datetime(dat, format="%H:%M, %d %B %Y", errors="coerce")
    rfa["t"] = t.fillna(pd.to_datetime(dat, format="%H:%M, %d %b %Y", errors="coerce"))
    rfa["eid"] = rfa.TGT + "|" + rfa.YEA.astype(str) + "|" + rfa.RES.astype(str)
    print(f"vote records {len(rfa)}, with a timestamp {int(rfa.t.notna().sum())}, "
          f"neutral {int((rfa.VOT == 0).sum())}, voters {rfa.SRC.nunique()}")
    v = rfa[(rfa.VOT != 0) & rfa.t.notna() & (rfa.SRC.fillna("") != "")]
    v = v.sort_values("t", kind="stable").drop_duplicates(["eid", "SRC"], keep="first")
    return v


def elections(v: pd.DataFrame) -> list[dict]:
    counts = v.SRC.value_counts()
    active = {u: k for k, u in enumerate(counts[counts >= MIN_VOTES].index)}
    out = []
    for eid, d in v.groupby("eid", sort=False):
        if len(d) < MIN_SIZE:
            continue
        idx = np.array([active.get(u, -1) for u in d.SRC])
        out.append(dict(eid=eid, start=d.t.iloc[0], end=d.t.iloc[-1], idx=idx,
                        yes=(d.VOT.to_numpy() == 1).astype(float)))
    out.sort(key=lambda e: e["start"])
    print(f"votes with at least {MIN_SIZE} support or oppose votes: {len(out)}; "
          f"members who can have links (at least {MIN_VOTES} votes): {len(active)} of {len(counts)}")
    return out, len(active)


def replay(els: list[dict], n_active: int, lam=LAMBDA, m=M, early=EARLY,
           chance_rule: str = "directional", ordered: bool = False,
           is_test=None, detail: list | None = None) -> pd.DataFrame:
    """Replay the votes in time order; learn links from the past, predict later voters.

    chance_rule "directional": the chance that i matches j is the chance of j's own side,
    pi_t if j supported and 1 - pi_t if j opposed, which is what the copy model implies
    (agreeing with an opposer on a popular candidate is strong evidence, agreeing with a
    supporter is weak). The link from i to j then differs from the link from j to i.
    chance_rule "symmetric": pi_t^2 + (1 - pi_t)^2 for every pair.
    ordered: learn the link from i to j only from past votes in which j voted before i.
    is_test: which votes are predicted (default: first timestamp in TEST_FROM or later).
    detail: if a list is given, the predictions for every later voter are appended to it.
    """
    if is_test is None:
        is_test = lambda e: e["start"].year >= TEST_FROM
    num = np.zeros((n_active, n_active), dtype=np.float32)   # sum of agree - chance
    den = np.zeros((n_active, n_active), dtype=np.float32)   # sum of 1 - chance
    lean_sum = np.zeros(n_active)
    lean_n = np.zeros(n_active)
    pending: list[dict] = []
    rows = []
    for e in els:
        # learn from every earlier vote that had ended before this one began
        still = []
        for p in pending:
            if p["end"] < e["start"]:
                a = p["idx"] >= 0
                ids, y = p["idx"][a], p["yes"][a]
                pi = p["yes"].mean()
                agree = (y[:, None] == y[None, :]).astype(np.float32)
                if chance_rule == "symmetric":
                    chance = np.float32(pi * pi + (1 - pi) * (1 - pi))
                else:                      # row i, column j: chance of matching j's side
                    chance = np.where(y == 1, pi, 1 - pi).astype(np.float32)[None, :]
                keep = np.float32(1.0)
                if ordered:                # members are in time order: j (column) before i (row)
                    keep = np.tril(np.ones((len(ids), len(ids)), dtype=np.float32), k=-1)
                num[np.ix_(ids, ids)] += (agree - chance) * keep
                den[np.ix_(ids, ids)] += (1 - chance) * keep
                lean_sum[ids] += y - pi
                lean_n[ids] += 1
            else:
                still.append(p)
        pending = still + [e]
        if not is_test(e):
            continue
        n = len(e["yes"])
        k = int(round(early * n))
        if k < 5 or n - k < 10:
            continue
        E_idx, E_y = e["idx"][:k], e["yes"][:k]
        L_idx, L_y = e["idx"][k:], e["yes"][k:]
        xbar = E_y.mean()
        has = L_idx >= 0
        lean = np.zeros(len(L_idx))
        lean[has] = lean_sum[L_idx[has]] / (lean_n[L_idx[has]] + LEAN_PRIOR)
        base_lean = np.clip(xbar + lean, 0.0, 1.0)
        ea = E_idx >= 0
        w = np.zeros(len(L_idx))
        wy = np.zeros(len(L_idx))
        if ea.any() and has.any():
            sub_num = num[np.ix_(L_idx[has], E_idx[ea])]
            sub_den = den[np.ix_(L_idx[has], E_idx[ea])]
            kappa = np.maximum(sub_num, 0) / (sub_den + lam)
            w[has] = kappa.sum(axis=1)
            wy[has] = kappa @ E_y[ea]
        p_tally = np.full(len(L_idx), xbar)
        p_links = (wy + m * xbar) / (w + m)
        p_both = (wy + m * base_lean) / (w + m)
        if detail is not None:
            detail.append(dict(eid=e["eid"], k=k, y=L_y, tally=p_tally, lean=base_lean, links=p_links, both=p_both))
        rows.append(dict(
            eid=e["eid"], year=e["start"].year, n=n, early=k, xbar=xbar, late=L_y.mean(), final=e["yes"].mean(),
            coverage=float((w / (w + m)).mean()),
            **{f"share_{name}": float(p.mean()) for name, p in
               (("tally", p_tally), ("lean", base_lean), ("links", p_links), ("both", p_both))},
            **{f"brier_{name}": float(((p - L_y) ** 2).mean()) for name, p in
               (("tally", p_tally), ("lean", base_lean), ("links", p_links), ("both", p_both))},
        ))
    return pd.DataFrame(rows)


def report(res: pd.DataFrame, label: str, threshold: float = 0.75) -> None:
    print(f"== {label}: {len(res)} test votes, {int((res.n - res.early).sum())} later votes predicted ==")
    print(f"  mean coverage of a later voter by learned links: {res.coverage.mean():.3f}")
    wts = (res.n - res.early)
    for name in ("tally", "lean", "links", "both"):
        err = res[f"share_{name}"] - res.late
        brier = float((res[f"brier_{name}"] * wts).sum() / wts.sum())
        final_pred = (res.early * res.xbar + (res.n - res.early) * res[f"share_{name}"]) / res.n
        flips = int(((final_pred > threshold) != (res.final > threshold)).sum())
        print(f"  {name:5s}: later share off by {err.abs().mean():.4f} on average (bias {err.mean():+.4f}), "
              f"Brier score per vote {brier:.4f}, final result on the wrong side of {threshold} in {flips} votes")
    lead = res[(res.xbar > threshold) & (res.final <= threshold)]
    print(f"  votes that led above {threshold} after the first quarter and finished at or below it: {len(lead)}")
    for name in ("tally", "lean", "links", "both"):
        final_pred = (lead.early * lead.xbar + (lead.n - lead.early) * lead[f"share_{name}"]) / lead.n
        print(f"    {name:5s}: predicted to finish at or below {threshold} in {int((final_pred <= threshold).sum())} of {len(lead)}")


def factor_test(els: list[dict], n_active: int, rank: int = 5, early=EARLY, label: str = "") -> None:
    """Low-dimensional alternative to pairwise links: a few numbers per member.

    Learn from the votes before TEST_FROM a position for every member in ``rank``
    dimensions (singular value decomposition of the member-by-vote table of deviations
    from each vote's support share; a member who did not take part contributes zero). In a
    test vote, the voters so far reveal the direction of that vote (ridge regression of
    their deviations on their positions) and each later voter is predicted from their own
    position. Fixed split, unlike :func:`replay`: nothing from TEST_FROM onwards is learned.
    """
    train = [e for e in els if e["start"].year < TEST_FROM]
    test = [e for e in els if e["start"].year >= TEST_FROM]
    R = np.zeros((n_active, len(train)), dtype=np.float32)
    lean_sum, lean_n = np.zeros(n_active), np.zeros(n_active)
    for t, e in enumerate(train):
        a = e["idx"] >= 0
        pi = e["yes"].mean()
        R[e["idx"][a], t] = e["yes"][a] - pi
        lean_sum[e["idx"][a]] += e["yes"][a] - pi
        lean_n[e["idx"][a]] += 1
    lean_all = lean_sum / (lean_n + LEAN_PRIOR)
    U, S, _ = np.linalg.svd(R - lean_all[:, None].astype(np.float32) * (R != 0), full_matrices=False)
    pos = (U[:, :rank] * S[:rank]).astype(float)
    sums = {k: 0.0 for k in ("tally", "lean", "factors")}
    count = 0
    for e in test:
        n = len(e["yes"])
        k = int(round(early * n))
        if k < 5 or n - k < 10:
            continue
        E_idx, E_y, L_idx, L_y = e["idx"][:k], e["yes"][:k], e["idx"][k:], e["yes"][k:]
        xbar = E_y.mean()
        lean_L = np.where(L_idx >= 0, lean_all[np.maximum(L_idx, 0)], 0.0)
        ea = E_idx >= 0
        pred = np.clip(xbar + lean_L, 0, 1)
        factors = pred.copy()
        if ea.sum() >= 3:
            X = pos[E_idx[ea]]
            resid = E_y[ea] - xbar - lean_all[E_idx[ea]]
            ridge = np.trace(X.T @ X) / rank + 1e-9
            v = np.linalg.solve(X.T @ X + ridge * np.eye(rank), X.T @ resid)
            has = L_idx >= 0
            factors[has] = np.clip(xbar + lean_L[has] + pos[L_idx[has]] @ v, 0, 1)
        sums["tally"] += ((xbar - L_y) ** 2).sum()
        sums["lean"] += ((pred - L_y) ** 2).sum()
        sums["factors"] += ((factors - L_y) ** 2).sum()
        count += len(L_y)
    print(f"  {label}rank {rank}, learned on {len(train)} votes, {count} later votes predicted: Brier per vote: "
          + ", ".join(f"{k} {v / count:.4f}" for k, v in sums.items()))


def synthetic_camps(rng, members=300, camps=3, votes=800, size=60, spread=0.25, eager=0.5) -> list[dict]:
    """Control: a community with stable camps, in the same format as the real votes.

    Each vote draws ``size`` members. Camp b supports with probability theta_t + e_bt, the
    camp offsets e_bt drawn afresh for every vote, so camps differ from vote to vote but
    members of one camp move together. One camp, picked at random, tends to vote earlier.
    The first half of the votes is dated 2007 (learning only), the second half 2008.
    """
    camp = rng.integers(0, camps, size=members)
    out = []
    t0 = pd.Timestamp("2007-01-01")
    for t in range(votes):
        theta = rng.uniform(0.3, 0.7)
        q = np.clip(theta + rng.normal(0, spread, size=camps), 0.02, 0.98)
        ids = rng.choice(members, size=size, replace=False)
        early_camp = rng.integers(0, camps)
        order = np.argsort(rng.random(size) - eager * (camp[ids] == early_camp))
        ids = ids[order]
        yes = (rng.random(size) < q[camp[ids]]).astype(float)
        start = (t0 if t < votes // 2 else pd.Timestamp("2008-01-01")) + pd.Timedelta(hours=2 * t)
        out.append(dict(eid=f"synthetic{t}", start=start, end=start + pd.Timedelta(hours=1), idx=ids, yes=yes))
    return out, members


if __name__ == "__main__":
    control, n_control = synthetic_camps(np.random.default_rng(20261225))
    report(replay(control, n_control), "control: simulated community with three camps, one camp votes early",
           threshold=0.5)
    print("== control, member positions in a few dimensions ==")
    for rank in (2, 5, 10):
        factor_test(control, n_control, rank=rank)
    path = sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/vote-arrival-data/wiki-RfA.txt.gz"
    votes = load(path)
    els, n_active = elections(votes)
    res = replay(els, n_active)
    report(res, f"first {EARLY:.0%} of voters known, LAMBDA = {LAMBDA}, M = {M}, directional chance")
    res.to_csv("learned_links_rfa.csv", index=False)
    print("== every variant tried (same test votes); Brier score per later vote, lower is better ==")
    variants = [dict(chance_rule="symmetric"), dict(ordered=True), dict(lam=0.5), dict(lam=2.0), dict(lam=5.0),
                dict(m=0.5), dict(m=2.0), dict(m=5.0), dict(early=0.5), dict(early=0.1)]
    for kw in variants:
        r = replay(els, n_active, **kw)
        wts = r.n - r.early
        line = ", ".join(f"{name} {float((r[f'brier_{name}'] * wts).sum() / wts.sum()):.4f}"
                         for name in ("tally", "lean", "links", "both"))
        bias = float((r.share_links - r.late).mean())
        print(f"  {kw}: {line}; bias of links {bias:+.4f}, coverage {r.coverage.mean():.3f}")
    print("== Wikipedia, member positions in a few dimensions (fixed split at 2008) ==")
    for rank in (2, 5, 10):
        factor_test(els, n_active, rank=rank)
    factor_test(els, n_active, rank=5, early=0.5, label="first 50% known, ")
