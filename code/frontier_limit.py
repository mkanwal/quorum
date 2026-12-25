"""Large-community limit of the eagerness test, for rules whose caution does not depend
on the size of the community.

As the community grows, chance in the order of arrival disappears and a vote follows a
path fixed by the share mu of members in favour and the eagerness ratio w: when a share
``a`` of the members against is still silent, a share ``a ** w`` of the members in favour
is. A rule that depends on the tally only through turnout and yes share calls at a fixed
point of that path. This module computes, for mu uniform on [0, 1] and each ratio, the
share of the community that has voted at the call and the probability that the call is
wrong, for our rule and for the bounded-correlation curve.

Run ``python frontier_limit.py`` from this folder; it writes
``paper/tables/frontier/limit_report.txt``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import special

OUT = Path(__file__).resolve().parent.parent / "paper" / "tables" / "frontier"
SETS = {"up to 2x": (0.5, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0), "up to 4x": (0.25, 0.5, 1.0, 2.0, 4.0),
        "up to 8x": (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)}
RATIOS = sorted({w for s in SETS.values() for w in s})
TARGETS = (0.05, 0.02, 0.01, 0.005, 0.002)
TAU = 0.5


def paths(w: float, n_mu: int = 2001, n_a: int = 1500):
    """Turnout f and yes share among votes cast, on a grid of mu (rows) and of the share
    ``a`` of members against who are still silent (columns, from 1 down to 0)."""
    mu = (np.arange(n_mu) + 0.5) / n_mu
    a = np.linspace(1.0, 0.0, n_a + 2)[1:-1]
    yes = mu[:, None] * (1 - a[None, :] ** w)
    no = (1 - mu[:, None]) * (1 - a[None, :])
    f = yes + no
    return mu, f, yes / f


def first_call(accept: np.ndarray, reject: np.ndarray, mu: np.ndarray, f: np.ndarray):
    """Turnout at the first call along each path and whether the call is wrong. A path on
    which the rule never calls is decided by the full count at turnout one."""
    called = accept | reject
    idx = called.argmax(1)
    any_call = called.any(1)
    rows = np.arange(len(mu))
    turnout = np.where(any_call, f[rows, idx], 1.0)
    passes = mu > TAU
    wrong = any_call & (accept[rows, idx] != passes)
    return turnout, wrong


def rule_calls(f, xbar, c: float, alpha: float):
    """Our rule in a large community: theta ~ Beta(1 + c f xbar, 1 + c f (1 - xbar)), and
    the credibility is the probability that theta exceeds the tipping share."""
    tip = (TAU - f * xbar) / (1 - f)
    cred = special.betaincc(1 + c * f * xbar, 1 + c * f * (1 - xbar), np.clip(tip, 0, 1))
    cred = np.where(tip <= 0, 1.0, np.where(tip >= 1, 0.0, cred))
    return cred >= 1 - alpha, cred <= alpha


def curve_calls(f, xbar, r: float):
    s = np.sqrt(TAU * (1 - TAU))
    need = r * s * np.sqrt((1 - f) / f)
    lead = xbar - TAU
    accept = (lead > need) | (f * xbar > TAU)
    reject = (-lead > need) | (f * (1 - xbar) >= 1 - TAU)
    return accept, reject


def families() -> dict:
    """{family: {parameter: {ratio: (turnout at call, wrong)}}}"""
    alphas = (0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01, 0.005,
              0.002, 0.001)
    rs = np.round(np.concatenate([np.arange(0.02, 0.6, 0.02), [0.6, 0.7, 0.8, 0.9, 1.0]]), 3)
    out = {f"ours c={c:g}": {a: {} for a in alphas} for c in (2.0, 5.0, 10.0, 20.0, 50.0)}
    out["curve"] = {float(r): {} for r in rs}
    for w in RATIOS:
        mu, f, xbar = paths(w)
        for c in (2.0, 5.0, 10.0, 20.0, 50.0):
            tip = (TAU - f * xbar) / (1 - f)
            cred = special.betaincc(1 + c * f * xbar, 1 + c * f * (1 - xbar), np.clip(tip, 0, 1))
            cred = np.where(tip <= 0, 1.0, np.where(tip >= 1, 0.0, cred))
            for a in alphas:
                t, wrong = first_call(cred >= 1 - a, cred <= a, mu, f)
                out[f"ours c={c:g}"][a][w] = (float(t.mean()), float(wrong.mean()))
        for r in rs:
            t, wrong = first_call(*curve_calls(f, xbar, float(r)), mu, f)
            out["curve"][float(r)][w] = (float(t.mean()), float(wrong.mean()))
    return out


def turnout_at(points, target: float) -> float:
    """Smallest mean turnout with which a family reaches the target probability of a wrong
    call, interpolating on a logarithmic scale along its undominated points."""
    keep = []
    for t, e in sorted(points):
        if not keep or e < keep[-1][1]:
            keep.append((t, e))
    es = np.array([e for _, e in keep])
    ts = np.array([t for t, _ in keep])
    ok = es > 0
    if ok.sum() < 2 or target > es[ok].max() or target < es[ok].min():
        return float("nan")
    return float(np.interp(np.log(target), np.log(es[ok][::-1]), ts[ok][::-1]))


def report(data: dict) -> list[str]:
    lines = ["Large-community limit: share of the community (%) that has voted at the call, on average,",
             "for a given probability of a wrong call. Members in favour uniform; one side more eager."]
    for name, ratios in SETS.items():
        lines += ["", f"  {name}", "    " + f"{'family':14s}" + "".join(f"{100 * t:>8.1f}%" for t in TARGETS)]
        for fam, params in data.items():
            pts = [(float(np.mean([p[w][0] for w in ratios])), float(np.mean([p[w][1] for w in ratios])))
                   for p in params.values()]
            row = [turnout_at(pts, t) for t in TARGETS]
            lines.append("    " + f"{fam:14s}" + "".join(f"{100 * v:9.1f}" if v == v else f"{'-':>9s}" for v in row))
    lines += ["", "  Our rule, c = 10, 90% level, and the curve at r = 0.3 (turnout %, wrong %):"]
    for name, ratios in SETS.items():
        for fam, key in (("ours c=10", 0.1), ("curve", 0.3)):
            p = data[fam][key]
            lines.append(f"    {name:9s} {fam:10s} {100 * np.mean([p[w][0] for w in ratios]):6.1f} "
                         f"{100 * np.mean([p[w][1] for w in ratios]):7.3f}")
    return lines


if __name__ == "__main__":
    text = report(families())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "limit_report.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
