"""An allowance for the error of learned links, chosen on earlier referenda, tested on later ones.

Usage:  python delegation_polkadot_allowance.py vote_calls.csv [last|first]

The rule with learned links (delegation_polkadot_quorum.py, part A) is too sure of itself:
it treats the members still to vote as independent given the common belief, although
members who lean on the same early voter are wrong together when that voter turns out to
be a poor guide. The note has a term for exactly this (shared deviation). With weights
a_ij (the probability that member i votes as early voter j) and pairwise correlation
VARRHO between the events "i votes as j" and "k votes as j", the variance of the
outstanding yes votes given theta grows by

    VARRHO * sum_j (x_j - theta)^2 * [ (sum_i b_ij)^2 - sum_i b_ij^2 ],   b_ij = sqrt(a_ij (1 - a_ij)).

A second cause, raised by the independent check: the estimator max(0, agreement beyond
chance) gives every unrelated pair a small positive link by luck, and those noise links
are shared by many members. A sparser estimator subtracts Z standard errors of the
agreement expected by chance before a link counts:

    kappa_ij = max(0, sum(agree - q) - Z * sqrt(sum q (1 - q))) / (sum(1 - q) + LAMBDA).

Three settings are chosen together: Z, the strength RHO that multiplies every learned link
(as in part A) and VARRHO. They are chosen on the referenda whose first vote is in the
second half of 2024, by the average log loss of the credibility as a forecast of the final
result (every step of every referendum, averaged within a referendum and then over
referenda). Links are learned, as everywhere, only from referenda that had ended before
the one at hand. The chosen pair is then run on the referenda from 2025 on, which played
no part in the choice. Head count, threshold one half, c = 10.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats

import delegation as dg
import delegation_learned as dl
import delegation_polkadot as pk

C = 10.0
POINTS = 100
ZS = (0.0, 1.0, 2.0)
RHOS = (0.25, 0.5, 1.0)
VARRHOS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
LEVELS = (0.8, 0.9, 0.95, 0.99)
VALID_FROM = pd.Timestamp("2024-07-01")
TEST_FROM = pd.Timestamp("2025-01-01")
CLIP = 1e-4


def rolling_links(els: list[dict], n_active: int, lam=dl.LAMBDA):
    """Yield (referendum, link matrices among its members by Z) with links learned from the past only."""
    num = np.zeros((n_active, n_active), dtype=np.float32)
    den = np.zeros((n_active, n_active), dtype=np.float32)
    var = np.zeros((n_active, n_active), dtype=np.float32)   # variance of the agreement count if there is no link
    pending: list[dict] = []
    for e in els:
        still = []
        for p in pending:
            if p["end"] < e["start"]:
                a = p["idx"] >= 0
                ids, y = p["idx"][a], p["yes"][a]
                pi = p["yes"].mean()
                agree = (y[:, None] == y[None, :]).astype(np.float32)
                chance = np.where(y == 1, pi, 1 - pi).astype(np.float32)[None, :]
                num[np.ix_(ids, ids)] += agree - chance
                den[np.ix_(ids, ids)] += 1 - chance
                var[np.ix_(ids, ids)] += chance * (1 - chance)
            else:
                still.append(p)
        pending = still + [e]
        if e["start"] < VALID_FROM:
            continue
        idx = e["idx"]
        n = len(idx)
        has = idx >= 0
        ix = np.ix_(idx[has], idx[has])
        Ks = {}
        for z in ZS:
            K = np.zeros((n, n))
            K[np.ix_(has, has)] = np.maximum(num[ix] - z * np.sqrt(var[ix]), 0) / (den[ix] + lam)
            Ks[z] = K
        yield e, Ks


def credibility_paths(x: np.ndarray, Ks: dict, m=dl.M, majority: float = 0.5) -> dict:
    """Credibility after each vote for every (Z, RHO, VARRHO), and for the rule without delegation."""
    n = len(x)
    out = {(z, r, v): np.empty(n - 1) for z in ZS for r in RHOS for v in VARRHOS}
    out["none"] = np.empty(n - 1)
    for k in range(1, n):
        Y = x[:k].sum()
        out["none"][k - 1] = dg.rule_credibility(Y, k - Y, n, C, majority)
        theta = dg._theta_grid(Y, k - Y, n, C, POINTS)
        need = np.floor(majority * n - Y) + 1
        yes_col = x[:k] == 1
        for z, r in ((z, r) for z in ZS for r in RHOS):
            Ksub = Ks[z][k:, :k]
            w = Ksub.sum(axis=1)
            A = r * Ksub / (r * w + m)[:, None]
            d = A[:, yes_col].sum(axis=1)
            s = A.sum(axis=1)
            u = 1 - s
            mean = d.sum() + u.sum() * theta
            var0 = (d * (1 - d)).sum() + (u * (1 - 2 * d)).sum() * theta - (u * u).sum() * theta ** 2
            B = np.sqrt(A * (1 - A))
            col = B.sum(axis=0) ** 2 - (B ** 2).sum(axis=0)
            shared = (1 - theta) ** 2 * col[yes_col].sum() + theta ** 2 * col[~yes_col].sum()
            for v in VARRHOS:
                sd = np.sqrt(np.maximum(var0 + v * shared, 0.0))
                score = (need - 0.5 - mean) / np.where(sd > 0, sd, 1.0)
                tail = np.where(sd > 0, stats.norm.sf(score), (mean >= need - 0.5).astype(float))
                out[(z, r, v)][k - 1] = tail.mean()
    return out


def log_loss(creds: np.ndarray, truth: bool) -> float:
    p = np.clip(creds, CLIP, 1 - CLIP)
    return float(-np.mean(np.log(p if truth else 1 - p)))


def level_table(paths: list, sizes: np.ndarray, truths: np.ndarray) -> str:
    parts = []
    for level in LEVELS:
        frac, wrong, called = [], [], 0
        for cr, n, tr in zip(paths, sizes, truths):
            hit = np.flatnonzero((cr >= level) | (cr <= 1 - level))
            if len(hit):
                called += 1
                frac.append((hit[0] + 1) / n)
                wrong.append((cr[hit[0]] >= level) != tr)
        parts.append(f"{level}: called {called}, votes in {np.mean(frac):.3f}, wrong {int(np.sum(wrong))} ({np.mean(wrong):.3f})")
    return "; ".join(parts)


def check_shared_term(rng, runs=200000) -> None:
    """The added variance against simulation, for one early voter and equal weights (the note's case)."""
    theta, a, m, vr = 0.4, 0.3, 20, 0.25
    common = rng.random(runs) < a                       # a shared decision to follow, used with probability sqrt(vr)
    use = rng.random((runs, m)) < np.sqrt(vr)
    follow = np.where(use, common[:, None], rng.random((runs, m)) < a)
    votes = np.where(follow, 1.0, rng.random((runs, m)) < theta)   # the early voter voted yes
    p = a + (1 - a) * theta
    formula = m * p * (1 - p) + vr * (1 - theta) ** 2 * ((m * np.sqrt(a * (1 - a))) ** 2 - m * a * (1 - a))
    print(f"check, {m} members leaning on one early voter (weight {a}, correlation {vr}): variance {formula:.3f} by the formula, "
          f"{votes.sum(axis=1).var():.3f} simulated")


def run(els: list[dict], n_active: int, majority: float = 0.5) -> tuple[dict, dict, dict]:
    keys = ["none"] + [(z, r, vr) for z in ZS for r in RHOS for vr in VARRHOS]
    data = {"valid": {k: [] for k in keys}, "test": {k: [] for k in keys}}
    sizes = {"valid": [], "test": []}
    truths = {"valid": [], "test": []}
    for e, Ks in rolling_links(els, n_active):
        part = "test" if e["start"] >= TEST_FROM else "valid"
        x = e["yes"]
        paths = credibility_paths(x, Ks, majority=majority)
        for k in keys:
            data[part][k].append(paths[k])
        sizes[part].append(len(x))
        truths[part].append(bool(x.sum() > majority * len(x)))
    for part in sizes:
        sizes[part], truths[part] = np.array(sizes[part]), np.array(truths[part])
    return data, sizes, truths


def grid_lines(loss: dict) -> None:
    print(f"  no delegation: {loss['none']:.4f}")
    for z in ZS:
        for r in RHOS:
            print(f"  sparseness {z}, strength {r}: " + ", ".join(f"correlation {vr}: {loss[(z, r, vr)]:.4f}" for vr in VARRHOS))


if __name__ == "__main__":
    rng = np.random.default_rng(20261225)
    check_shared_term(rng)
    keep = sys.argv[2] if len(sys.argv) > 2 else "last"
    print(f"each member's {keep} vote call")
    v = pk.load_calls(sys.argv[1], keep=keep)
    els, n_active = pk.elections(v)
    data, sizes, truths = run(els, n_active)
    keys = list(data["valid"])
    loss = {part: {k: float(np.mean([log_loss(cr, tr) for cr, tr in zip(data[part][k], truths[part])])) for k in keys}
            for part in data}
    print(f"== choosing on {len(sizes['valid'])} referenda from {VALID_FROM.date()} to {TEST_FROM.date()} (log loss, lower is better) ==")
    grid_lines(loss["valid"])
    best = min((k for k in keys if k != "none"), key=lambda k: loss["valid"][k])
    first = min((k for k in keys if k != "none" and k[0] == 0.0), key=lambda k: loss["valid"][k])
    print(f"  chosen: sparseness {best[0]}, strength {best[1]}, correlation {best[2]}")
    print(f"  chosen among the settings without sparseness (the first version of this test): strength {first[1]}, correlation {first[2]}")
    for part, label in (("valid", "the referenda used for choosing"), ("test", f"the {len(sizes['test'])} referenda from {TEST_FROM.date()} on (not used for choosing)")):
        print(f"== calls on {label} ==")
        for name, k in (("no delegation", "none"), ("learned links, no allowance", (0.0, 1.0, 0.0)),
                        ("learned links, allowance without sparseness", first), ("learned links with the chosen settings", best)):
            print(f"  {name} (log loss {loss[part][k]:.4f}): " + level_table(data[part][k], sizes[part], truths[part]))
    print("== for information only, log loss on the later referenda for every setting (not used for choosing) ==")
    grid_lines(loss["test"])
