"""Read the sweeps written by ``frontier_sweep.py`` and compare the rule families at
equal error: the fewest votes with which each family reaches a given probability of a
wrong call. Run ``python frontier_sweep_report.py`` from this folder."""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import frontier as fr

OUT = Path(__file__).resolve().parent.parent / "paper" / "tables" / "frontier"
SETS = {"random order": (1.0,), "up to 2x": (0.5, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0),
        "up to 4x": (0.25, 0.5, 1.0, 2.0, 4.0), "up to 8x": (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
        "supporters 2x": (2.0,), "supporters 4x": (4.0,)}
TARGETS = (0.05, 0.02, 0.01, 0.005, 0.002, 0.001)


def load(N: int) -> dict:
    """{(family, variant, parameter): {ratio: (votes, wrong)}}"""
    rows = defaultdict(dict)
    for path in sorted(OUT.glob(f"sweep_N{N}.csv")) + sorted(OUT.glob(f"sweep_N{N}_part*.csv")):
        with open(path) as handle:
            for r in csv.DictReader(handle):
                rows[(r["family"], r["variant"], float(r["parameter"]))][float(r["ratio"])] = (
                    float(r["votes"]), float(r["wrong"]))
    return rows


def mix(point: dict, ratios) -> tuple[float, float]:
    got = [min(point, key=lambda k: abs(k - w)) for w in ratios]
    if any(abs(k - w) > 1e-3 for k, w in zip(got, ratios)):
        return (float("nan"), float("nan"))
    return (float(np.mean([point[k][0] for k in got])), float(np.mean([point[k][1] for k in got])))


def votes_at(points, target: float) -> float:
    """Fewest votes with which the family reaches the target, interpolating on a
    logarithmic error scale along the family's undominated points; nan if out of range."""
    pts = sorted(points)
    keep = []
    for a, e in pts:                       # drop dominated points
        if not keep or e < keep[-1][1]:
            keep.append((a, e))
    es = np.array([e for _, e in keep])
    vs = np.array([a for a, _ in keep])
    if len(keep) < 2 or target > es.max() or target < es.min() or es.min() <= 0:
        positive = es > 0
        if positive.sum() < 2 or target > es[positive].max() or target < es[positive].min():
            return float("nan")
        es, vs = es[positive], vs[positive]
    return float(np.interp(np.log(target), np.log(es[::-1]), vs[::-1]))


def report(N: int) -> list[str]:
    data = load(N)
    families = defaultdict(list)
    for (family, variant, parameter), point in data.items():
        families[f"{family} {variant}".strip()].append(point)
    lines = [f"Community of {N}: votes (share of the community, %) needed for a given probability of a wrong call"]
    front = fr.frontier(N, np.geomspace(1e-8, 0.5, 121)) if N <= 400 else None
    strong = OUT / "frontier_curves_strong.npz"
    found = {"up to 2x": np.load(OUT / "frontier_curves.npz")["selection"]} if N == 100 else {}
    if N == 100 and strong.exists():
        saved = np.load(strong)
        found.update({"up to 4x": saved["w4"], "up to 8x": saved["w8"]})
    order = ["ours c=2", "ours c=5", "ours c=10", "ours c=20", "ours c=50", "ours c=100", "ours, best c",
             "curve", "sample", "audit", "fixed"]
    for name, ratios in SETS.items():
        lines += ["", f"  {name}", "    " + f"{'family':14s}" + "".join(f"{100 * t:>8.1f}%" for t in TARGETS)]
        if name == "random order" and front is not None:
            row = [fr.frontier_votes_at(front, t) for t in TARGETS]
            lines.append("    " + f"{'frontier':14s}" + "".join(f"{100 * v / N:9.1f}" for v in row))
        if name in found:
            f = found[name]
            row = [float(np.interp(np.log(t), np.log(f[::-1, 1][f[::-1, 1] > 0]), f[::-1, 0][f[::-1, 1] > 0]))
                   for t in TARGETS]
            lines.append("    " + f"{'best found':14s}" + "".join(f"{100 * v / N:9.1f}" for v in row))
        for fam in order:
            if fam not in families:
                continue
            pts = [mix(p, ratios) for p in families[fam]]
            if any(a != a for a, _ in pts):
                continue
            row = [votes_at(pts, t) for t in TARGETS]
            lines.append("    " + f"{fam:14s}" + "".join(f"{100 * v / N:9.1f}" if v == v else f"{'-':>9s}" for v in row))
    return lines


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [N for N in (100, 400, 1000) if list(OUT.glob(f"sweep_N{N}*.csv"))]
    text = []
    for N in sizes:
        text += report(N) + [""]
    (OUT / "sweep_report.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
