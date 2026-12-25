"""Arrival-process quorum on Wikipedia Requests for Adminship (SNAP wiki-RfA).

Usage:  python arrivals_rfa.py /path/to/wiki-RfA.txt.gz [output_dir]

Data: https://snap.stanford.edu/data/wiki-RfA.html (West et al., TACL 2014).
Prints every number quoted in the arrival section of the paper and writes
the tables as CSV files to output_dir (default: current directory).

Design
------
* A candidacy is a (candidate, year, result) group of support/oppose votes
  with a readable timestamp; neutral votes are dropped.  Records with no
  date, or a date in neither of the two formats the data use, are dropped
  and counted (see the first lines of the output).
* Deadline D = 7 days after the first vote (the nominal RfA term).  Only
  candidacies that ran the full term are kept: at least 20 votes in the 7
  days and a last vote 6 to 10 days after the first.  Votes after day 7 are
  not counted.
* Arrival curves are learned on candidacies from 2007 or earlier and every
  test is run on candidacies from 2008 or later.
* Truth for a call is the side of the threshold tau on which the 7-day tally
  falls (not the bureaucrats' decision).
* The full-term filter looks at the whole candidacy, so it uses information
  a live rule would not have: candidacies withdrawn or closed early are
  not in the replay.
"""

from __future__ import annotations

import gzip
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arrivals as ar  # noqa: E402

DEADLINE = 7.0
CHECKPOINTS = np.array([0.5, 1, 2, 3, 4, 5, 6], dtype=float)
CALL_DAYS = np.array([1, 2, 3, 4, 5, 6], dtype=float)
LEVEL = 0.9
# Gap-bound rule: the bound is this percentile of past gaps and the forecast
# must clear the same level, so that the two error terms add up to 1 - LEVEL.
GAP_LEVEL = 1 - (1 - LEVEL) / 2


def load(path: str) -> list[dict]:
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
            if k in ("TGT", "VOT", "RES", "YEA", "DAT"):
                cur[k] = v
    if cur:
        rows.append(cur)
    rfa = pd.DataFrame(rows)
    for c in ("VOT", "RES", "YEA"):
        rfa[c] = rfa[c].astype(int)
    dat = rfa.DAT.fillna("").str.strip()
    rfa["t"] = pd.to_datetime(dat, format="%H:%M, %d %B %Y", errors="coerce")
    short = pd.to_datetime(dat, format="%H:%M, %d %b %Y", errors="coerce")     # "4 Mar 2005", common before 2006
    rfa["t"] = rfa.t.fillna(short)
    rfa["eid"] = rfa.TGT + "|" + rfa.YEA.astype(str) + "|" + rfa.RES.astype(str)
    n_empty = int((dat == "").sum())
    print(f"vote records {len(rfa)} | no date {n_empty} | date not readable {int(rfa.t.isna().sum()) - n_empty} | "
          f"with a timestamp {int(rfa.t.notna().sum())} ({rfa.t.notna().mean():.3f})")
    votes = rfa[rfa.VOT != 0]
    untimed = votes[votes.t.isna()].groupby("eid").size()
    out = []
    for eid, d in votes[votes.t.notna()].groupby("eid"):
        d = d.sort_values("t", kind="stable")
        days = (d.t - d.t.iloc[0]).dt.total_seconds().to_numpy() / 86400
        keep = days <= DEADLINE
        if keep.sum() < 20 or not 6.0 <= days[-1] <= 10.0:
            continue
        out.append(dict(eid=eid, year=int(d.YEA.iloc[0]), days=days[keep],
                        yes=(d.VOT.to_numpy()[keep] == 1),
                        timed=len(d), untimed=int(untimed.get(eid, 0))))
    return out


def side_pairs(votes: list[dict], day: float, min_side: int = 10):
    """Share of each side's 7-day votes in by ``day``, one pair per past vote."""
    gy, gz = [], []
    for e in votes:
        y, t = e["yes"], e["days"]
        if y.sum() < min_side or (~y).sum() < min_side:
            continue
        gy.append((t[y] <= day).mean())
        gz.append((t[~y] <= day).mean())
    return np.array(gy), np.array(gz)


def gap_against_leader(e: dict, day: float, tau: float):
    m = e["days"] <= day
    if m.sum() < 5 or (~m).sum() < 5:
        return None
    early, late = e["yes"][m].mean(), e["yes"][~m].mean()
    return (early - late) if early > tau else (late - early)


def calibration(R: pd.DataFrame, outdir: str, tau: float = 0.7) -> None:
    """[5] Is the stated credibility right?  Credibility of the current leader
    against how often that leader held at the deadline, one curve against two."""
    bins = [0.0, 0.5, 0.7, 0.9, 0.99, 1.0000001]
    R = R[R.tau == tau]
    out = []
    for rule in ("one", "two"):
        for t, d in R[R.day <= 3].groupby("day"):
            # below one half the model expects the current leader to lose
            for lo, hi in zip(bins[:-1], bins[1:]):
                b = d[(d[rule] >= lo) & (d[rule] < hi)]
                if len(b):
                    ci = stats.binomtest(int(b.held.sum()), len(b)).proportion_ci(method="wilson")
                    out.append(dict(rule=rule, day=t, bin=f"{lo:.2f}-{min(hi, 1):.2f}", n=len(b),
                                    stated=b[rule].mean(), held=b.held.mean(), lo95=ci.low, hi95=ci.high))
    tab = pd.DataFrame(out)
    print(f"\n[5] Stated credibility of the current leader against how often it held, tau = {tau}")
    print(tab.round(3).to_string(index=False))
    tab.to_csv(os.path.join(outdir, "rfa_calibration.csv"), index=False)
    R[["day", "held", "one", "two"]].to_csv(os.path.join(outdir, "rfa_credibilities.csv"), index=False)


def main(path: str, outdir: str = ".") -> None:
    rng = np.random.default_rng(7)
    E = load(path)
    train = [e for e in E if e["year"] <= 2007]
    test = [e for e in E if e["year"] >= 2008]
    print(f"full-term candidacies {len(E)} | train (<=2007) {len(train)} | test (>=2008) {len(test)}")
    for lab, sub in (("all kept", E), ("train", train), ("test", test)):
        u, k = sum(e["untimed"] for e in sub), sum(e["timed"] for e in sub)
        print(f"support/oppose records without a timestamp in {lab} candidacies: {u} of {u + k} ({u / (u + k):.4f})")

    # ---- 1. arrival curve --------------------------------------------------
    curve = ar.ArrivalCurve(DEADLINE).fit([e["days"] for e in train])
    later = ar.ArrivalCurve(DEADLINE).fit([e["days"] for e in test])
    nd_train = np.array([len(e["days"]) for e in train])
    nd_test = np.array([len(e["days"]) for e in test])
    lbar = nd_train.mean()
    print("\n[1] Arrival curve: share of 7-day votes in by day t")
    tab = pd.DataFrame(dict(day=CHECKPOINTS, train=curve(CHECKPOINTS), test=later(CHECKPOINTS),
                            train_p05=[np.percentile(curve.shares(t), 5) for t in CHECKPOINTS],
                            train_p95=[np.percentile(curve.shares(t), 95) for t in CHECKPOINTS]))
    print(tab.round(3).to_string(index=False))
    print(f"deadline totals: train mean {lbar:.1f} median {np.median(nd_train):.0f} | "
          f"test mean {nd_test.mean():.1f} median {np.median(nd_test):.0f}")
    tab.to_csv(os.path.join(outdir, "rfa_arrival_curve.csv"), index=False)

    # ---- 2. forecast of the deadline total ---------------------------------
    print("\n[2] Forecast of votes still to come on test candidacies")
    rows = []
    for t in CHECKPOINTS:
        g, sh = float(curve(t)), curve.shares(t)
        pace, fixed, c1, c2 = [], [], [], []
        for e in test:
            n = int((e["days"] <= t).sum())
            nd = len(e["days"])
            if n == 0:
                continue
            d = ar.forecast_remaining(n, g)
            pace.append(abs(n + d.mean() - nd) / nd)
            fixed.append(abs(n + lbar * (1 - g) - nd) / nd)
            c1.append(d.ppf(0.05) <= nd - n <= d.ppf(0.95))
            c2.append(ar.forecast_quantile(0.05, n, sh) <= nd - n <= ar.forecast_quantile(0.95, n, sh))
        rows.append(dict(day=t, g=g, relerr_pace=np.median(pace), relerr_fixed_average=np.median(fixed),
                         cover90_single_curve=np.mean(c1), cover90_mixture=np.mean(c2)))
    tab = pd.DataFrame(rows)
    print(tab.round(3).to_string(index=False))
    tab.to_csv(os.path.join(outdir, "rfa_forecast.csv"), index=False)

    # ---- 3. one arrival process or two? ------------------------------------
    print("\n[3] Do support and oppose votes share one arrival process?")
    rows = []
    for e in E:
        y, t = e["yes"], e["days"]
        ny, nz = int(y.sum()), int((~y).sum())
        if ny < 5 or nz < 5:
            continue
        u, p = stats.mannwhitneyu(t[y], t[~y], alternative="two-sided")
        auc = 1 - u / (ny * nz)       # P(a support vote arrives before an oppose vote)
        rows.append(dict(eid=e["eid"], year=e["year"], ny=ny, nz=nz, share=ny / (ny + nz), auc=auc, p=p,
                         z=(auc - 0.5) / np.sqrt((ny + nz + 1) / (12 * ny * nz)),
                         med_y=np.median(t[y]), med_z=np.median(t[~y]),
                         gy1=(t[y] <= 1).mean(), gz1=(t[~y] <= 1).mean()))
    T = pd.DataFrame(rows)
    boot = [T.auc.sample(len(T), replace=True, random_state=int(s)).mean() for s in rng.integers(0, 1e9, 2000)]
    print(f"candidacies with >=5 votes on each side: {len(T)} of {len(E)}")
    print(f"P(support before oppose): mean {T.auc.mean():.3f} (bootstrap 95% {np.percentile(boot, 2.5):.3f} to "
          f"{np.percentile(boot, 97.5):.3f}); support earlier in {np.mean(T.auc > 0.5):.3f} of candidacies")
    print(f"individually significant at 5%: {np.mean(T.p < 0.05):.3f} (support earlier {np.mean((T.p < 0.05) & (T.auc > 0.5)):.3f}, "
          f"oppose earlier {np.mean((T.p < 0.05) & (T.auc < 0.5)):.3f}); z mean {T.z.mean():.2f} sd {T.z.std():.2f}")
    print(f"median arrival (days): support {T.med_y.median():.2f}, oppose {T.med_z.median():.2f}; "
          f"in by day 1: support {T.gy1.mean():.3f}, oppose {T.gz1.mean():.3f}")
    by = T.groupby(pd.cut(T.year, [2003, 2007, 2013], labels=["<=2007", ">=2008"]), observed=True).auc.agg(["mean", "size"])
    print("by period:", by.round(3).to_dict("index"))
    print("by year:", T.groupby("year").auc.agg(["mean", "size"]).query("size >= 20").round(3).to_dict("index"))
    rows = []
    for lab, sub in (("train", train), ("test", test)):
        for t in CHECKPOINTS:
            gy, gz = side_pairs(sub, t)
            rows.append(dict(period=lab, day=t, n=len(gy), g_support=gy.mean(), g_oppose=gz.mean(), ratio=gy.mean() / gz.mean()))
    tab = pd.DataFrame(rows)
    print("share of each side's votes in by day t (candidacies with >=10 votes per side):")
    print(tab.round(3).to_string(index=False))
    tab.to_csv(os.path.join(outdir, "rfa_side_curves.csv"), index=False)
    T.to_csv(os.path.join(outdir, "rfa_timing_test.csv"), index=False)

    # two-curve correction of the predicted final support share
    rows = []
    for t in CHECKPOINTS:
        gy, gz = side_pairs(train, t)
        gy, gz = gy.mean(), gz.mean()
        e1, e2 = [], []
        for e in test:
            m = e["days"] <= t
            if m.sum() < 10:
                continue
            y = e["yes"][m].sum()
            z = m.sum() - y
            final = e["yes"].mean()
            e1.append(y / (y + z) - final)
            e2.append((y / gy) / (y / gy + z / gz) - final)
        rows.append(dict(day=t, bias_one=np.mean(e1), bias_two=np.mean(e2), mae_one=np.mean(np.abs(e1)),
                         mae_two=np.mean(np.abs(e2)), n=len(e1)))
    tab = pd.DataFrame(rows)
    print("error in predicted final support share on test candidacies, one curve against two:")
    print(tab.round(4).to_string(index=False))
    tab.to_csv(os.path.join(outdir, "rfa_one_vs_two_prediction.csv"), index=False)

    # gap between votes so far and votes still to come
    rows = []
    for t in CALL_DAYS:
        gaps = np.array([x for x in (gap_against_leader(e, t, -1.0) for e in test) if x is not None])
        rows.append(dict(day=t, n=len(gaps), mean=gaps.mean(), median=np.median(gaps), p90=np.percentile(gaps, 90),
                         p95=np.percentile(gaps, 95)))
    tab = pd.DataFrame(rows)
    print("gap: support share so far minus support share of votes still to come (test):")
    print(tab.round(3).to_string(index=False))
    tab.to_csv(os.path.join(outdir, "rfa_gap.csv"), index=False)

    # ---- 4. early calls ----------------------------------------------------
    recs = []
    for tau in (0.5, 0.7):
        truth = np.array([e["yes"].mean() > tau for e in test])
        for t in CALL_DAYS:
            g, sh = float(curve(t)), curve.shares(t)
            py, pz = side_pairs(train, t)
            gb = float(np.percentile([x for x in (gap_against_leader(e, t, tau) for e in train) if x is not None],
                                     100 * GAP_LEVEL))
            # votes to come forecast from the past mean total alone, whatever the pace of this vote
            ks = np.arange(int(stats.poisson.ppf(1 - 1e-9, lbar * (1 - g))) + 2)
            past = (ks, stats.poisson.pmf(ks, lbar * (1 - g)))
            for i, (e, tr) in enumerate(zip(test, truth)):
                m = e["days"] <= t
                y = int(e["yes"][m].sum())
                z = int(m.sum() - y)
                if y + z == 0:
                    continue
                recs.append(dict(tau=tau, day=t, candidacy=i, yes=y, no=z, gap_bound=gb, n_pairs=len(py),
                                 held=((1 - tau) * y - tau * z > 0) == tr,
                                 one=ar.credibility_same(y, z, sh, tau),
                                 two=ar.credibility_two(y, z, py, pz, tau),
                                 gap=ar.credibility_gap(y, z, sh, gb, tau),
                                 any=ar.credibility_any(y, z, sh, tau),
                                 past_mean=ar.credibility_same(y, z, None, tau, forecast=past)))
    R = pd.DataFrame(recs)
    R.to_csv(os.path.join(outdir, "rfa_call_credibilities.csv"), index=False)
    levels = dict(one=LEVEL, two=LEVEL, gap=GAP_LEVEL, any=LEVEL, past_mean=LEVEL)
    rows = []
    for (tau, t), d in R.groupby(["tau", "day"]):
        for k, lev in levels.items():
            called = d[k] >= lev
            wrong = int((called & ~d.held).sum())
            rows.append(dict(tau=tau, day=t, rule=k, level=lev, gap_bound=d.gap_bound.iloc[0], n=len(d),
                             calls=int(called.sum()), called=called.mean(), wrong=wrong,
                             wrong_rate=wrong / max(1, called.sum())))
    calls = pd.DataFrame(rows)
    for tau in (0.5, 0.7):
        tab = calls[calls.tau == tau]
        passed = np.mean([e["yes"].mean() > tau for e in test])
        print(f"\n[4] Calls at {LEVEL:.0%} credibility, tau = {tau}; {len(test)} test candidacies, {passed:.3f} pass at the deadline")
        print(f"(gap rule: bound at the {100 * GAP_LEVEL:.0f}th percentile of past gaps, forecast level {GAP_LEVEL})")
        print(tab.pivot(index="day", columns="rule", values="called").round(3).to_string())
        print("wrong calls / calls:")
        print(tab.assign(w=tab.wrong.astype(str) + "/" + tab.calls.astype(str)).pivot(index="day", columns="rule", values="w").to_string())
        print("gap bound (training years):", tab.drop_duplicates("day").set_index("day").gap_bound.round(3).to_dict())
        print("pairs of side curves averaged over:", R[R.tau == tau].drop_duplicates("day").set_index("day").n_pairs.to_dict())
    calls.to_csv(os.path.join(outdir, "rfa_early_calls.csv"), index=False)

    calibration(R, outdir)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ".")
