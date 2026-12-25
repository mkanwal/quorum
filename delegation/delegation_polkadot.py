"""Delegation and learned links on Polkadot OpenGov referenda.

Usage:  python delegation_polkadot.py vote_calls.csv final_votes_sample.csv [learned_links_rfa.csv]

Data (Subsquare, https://polkadot-api.subsquare.io/, no key):
* vote_calls.csv: every timed direct vote call of every referendum
  (gov2/referendums/{n}/vote-calls), columns referendum, voter, block_time_ms,
  is_standard, is_aye, conviction, balance.
* final_votes_sample.csv: final votes of 250 random referenda including the delegating
  accounts and their delegate (gov2/referendums/{n}/votes), made by the dataset thread:
  columns referendum, account, is_delegating, delegate, aye, is_standard, balance_planck.

Everything here counts accounts, one account one vote. Polkadot itself weighs votes by
tokens and conviction, so "the result" below is the head count among direct voters and not
the referendum's official outcome.

Three questions
---------------
1. Trust. In the note a member votes as their delegate with probability gamma and
   otherwise like anyone. Take every (member, delegate) link seen in the sample and every
   referendum in which both voted directly. Agreement beyond chance,
       sum(agree - q) / sum(1 - q),   q = share of the other direct voters on the
                                          delegate's side,
   estimates gamma. Control: the same members against delegates they never chose.
2. Learned links, the replay of delegation_learned.py on these votes: the first quarter of
   a referendum's direct voters are known, each later voter is predicted.
3. Chosen against learned: for later voters whose chosen delegate is among the early
   voters, compare the prediction from the chosen delegate (gamma learned on earlier
   referenda only) with the tally, the member's lean and learned links.

Choices made here. A member's vote in a referendum is their last standard (plain aye or
nay) vote call, with its time; split and abstain calls are dropped. A link counts for the
whole period: the data show a delegation only as the state when a sampled referendum
closed, so "chosen" means chosen at some time, on some track.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import delegation_learned as dl

TEST_FROM = 2025          # referenda whose first vote is in this year or later are predicted
THRESHOLD = 0.5


def load_calls(path: str, keep: str = "last") -> pd.DataFrame:
    c = pd.read_csv(path)
    print(f"vote calls {len(c)}, referenda {c.referendum.nunique()}, accounts {c.voter.nunique()}, "
          f"standard {int((c.is_standard == 1).sum())}")
    c = c[(c.is_standard == 1) & c.is_aye.notna() & c.voter.notna() & c.block_time_ms.notna()].copy()
    c["t"] = pd.to_datetime(c.block_time_ms, unit="ms")
    c = c.sort_values(["t", "referendum", "voter"], kind="stable")
    n_pairs = len(c.drop_duplicates(["referendum", "voter"]))
    first = c.drop_duplicates(["referendum", "voter"], keep="first")
    last = c.drop_duplicates(["referendum", "voter"], keep="last")
    both = first.merge(last, on=["referendum", "voter"], suffixes=("_first", "_last"))
    changed = (both.is_aye_first != both.is_aye_last).mean()
    print(f"account-referendum pairs with a standard vote {n_pairs}; calls per pair {len(c) / n_pairs:.2f}; "
          f"pairs whose last call differs in side from the first {changed:.4f}")
    v = (last if keep == "last" else first).rename(columns={"voter": "account"})
    v["yes"] = v.is_aye.astype(float)
    return v[["referendum", "account", "t", "yes"]]


def elections(v: pd.DataFrame) -> tuple[list[dict], int]:
    counts = v.account.value_counts()
    active = {u: k for k, u in enumerate(counts[counts >= dl.MIN_VOTES].index)}
    out = []
    for ref, d in v.groupby("referendum", sort=False):
        if len(d) < dl.MIN_SIZE:
            continue
        out.append(dict(eid=ref, start=d.t.iloc[0], end=d.t.iloc[-1],
                        idx=np.array([active.get(u, -1) for u in d.account]),
                        yes=d.yes.to_numpy(), acc=d.account.to_numpy()))
    out.sort(key=lambda e: e["start"])
    years = pd.Series([e["start"].year for e in out]).value_counts().sort_index()
    share = np.array([e["yes"].mean() for e in out])
    print(f"referenda with at least {dl.MIN_SIZE} direct yes or no votes: {len(out)} (by year of first vote: {years.to_dict()}); "
          f"members who can have links (at least {dl.MIN_VOTES} votes): {len(active)} of {len(counts)}")
    print(f"direct voters per referendum: median {np.median([len(e['yes']) for e in out]):.0f}; aye share by head count: "
          f"median {np.median(share):.3f}, between 0.3 and 0.7 in {int(((share > .3) & (share < .7)).sum())} referenda")
    return out, len(active)


def trust_cases(v: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Referenda in which both ends of a pair voted directly, with the chance of matching by luck."""
    g = v.groupby("referendum").yes
    n_t, y_t, start = g.size(), g.sum(), v.groupby("referendum").t.min()
    m = v.merge(pairs, on="account").rename(columns={"yes": "xi", "t": "ti"})
    m = m.merge(v.rename(columns={"account": "delegate", "yes": "xj", "t": "tj"}), on=["referendum", "delegate"])
    m = m[m.account != m.delegate].copy()
    n, y = n_t.reindex(m.referendum).to_numpy(), y_t.reindex(m.referendum).to_numpy()
    m = m[n > 2].copy()
    n, y = n_t.reindex(m.referendum).to_numpy(), y_t.reindex(m.referendum).to_numpy()
    m["pi"] = (y - m.xi - m.xj) / (n - 2)
    m["q"] = np.where(m.xj == 1, m.pi, 1 - m.pi)
    m["agree"] = (m.xi == m.xj).astype(float)
    m["maj"] = (m.xi == (m.pi > .5)).astype(float)
    m["year"] = start.reindex(m.referendum).dt.year.to_numpy()
    return m.reset_index(drop=True)


def kappa(m: pd.DataFrame) -> float:
    return float((m.agree - m.q).sum() / (1 - m.q).sum())


def trust_report(m: pd.DataFrame, tag: str, rng, boot: int = 2000) -> float:
    code = pd.factorize(m.account)[0]
    num = np.bincount(code, (m.agree - m.q).to_numpy())
    den = np.bincount(code, (1 - m.q).to_numpy())
    pick = rng.integers(0, len(num), size=(boot, len(num)))
    lo, hi = np.percentile(num[pick].sum(1) / den[pick].sum(1), [2.5, 97.5])
    k = kappa(m)
    print(f"  {tag}: cases {len(m)}, members {m.account.nunique()}, delegates {m.delegate.nunique()} | agree {m.agree.mean():.3f}, "
          f"chance {m.q.mean():.3f}, with the majority {m.maj.mean():.3f} | trust {k:.3f} [{lo:.3f}, {hi:.3f}]")
    return k


def chosen_against_learned(els, detail, links: pd.DataFrame, gamma: float) -> None:
    by = {e["eid"]: e for e in els}
    chosen = links.groupby("account").delegate.apply(set).to_dict()
    rows = []
    for d in detail:
        e = by[d["eid"]]
        k = d["k"]
        early = dict(zip(e["acc"][:k], e["yes"][:k]))
        for pos, a in enumerate(e["acc"][k:]):
            votes = [early[j] for j in chosen.get(a, ()) if j in early]
            if votes:
                rows.append((d["y"][pos], np.mean(votes), d["tally"][pos], d["lean"][pos], d["links"][pos], d["both"][pos], a))
    r = pd.DataFrame(rows, columns=["y", "dvote", "tally", "lean", "links", "both", "account"])
    if r.empty:
        print("  no later voter with a chosen delegate among the early voters")
        return
    r["chosen"] = gamma * r.dvote + (1 - gamma) * r.tally
    r["chosen_lean"] = gamma * r.dvote + (1 - gamma) * r.lean
    print(f"  later voters whose chosen delegate had voted early: {len(r)} cases, {r.account.nunique()} members; "
          f"member agrees with that delegate {float((r.y == r.dvote).mean()):.3f}; trust used {gamma:.3f} (learned before {TEST_FROM})")
    print("  Brier score per vote: " + ", ".join(
        f"{name} {float(((r[name] - r.y) ** 2).mean()):.4f}" for name in ("tally", "lean", "links", "both", "chosen", "chosen_lean")))
    per = r.groupby("account").size()
    print(f"  cases per member: median {per.median():.0f}, largest {per.max()}; without the largest member: " + ", ".join(
        f"{name} {float(((r[name] - r.y) ** 2)[r.account != per.idxmax()].mean()):.4f}"
        for name in ("tally", "lean", "links", "both", "chosen", "chosen_lean")))


def paired(path: str, a: str, b: str, boot: int = 4000, seed: int = 20261225) -> str:
    """Difference in Brier score between two predictors, bootstrap over votes."""
    r = pd.read_csv(path)
    w = (r.n - r.early).to_numpy()
    da, db = (r[f"brier_{a}"] * w).to_numpy(), (r[f"brier_{b}"] * w).to_numpy()
    g = np.random.default_rng(seed).integers(0, len(r), size=(boot, len(r)))
    lo, hi = np.percentile((da[g].sum(1) - db[g].sum(1)) / w[g].sum(1), [2.5, 97.5])
    return f"Brier {a} minus {b}: {(da.sum() - db.sum()) / w.sum():+.4f} [{lo:+.4f}, {hi:+.4f}]"


if __name__ == "__main__":
    calls_path, sample_path = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(20261225)
    dl.TEST_FROM = TEST_FROM
    v = load_calls(calls_path)

    sample = pd.read_csv(sample_path)
    fin = sample[(sample.is_delegating == 0) & sample.aye.notna()]
    chk = fin.merge(v, on=["referendum", "account"], how="left")
    print(f"check against the final votes of the 250 sampled referenda: {chk.yes.notna().mean():.4f} of final direct voters have a "
          f"timed call, and the last call has the final side in {float((chk.yes == chk.aye)[chk.yes.notna()].mean()):.4f} of them")
    links = sample[sample.is_delegating == 1][["account", "delegate"]].drop_duplicates()
    print(f"links seen in the sample: {len(links)} ({links.account.nunique()} members, {links.delegate.nunique()} delegates)")

    print("== 1. trust: does a chosen delegate predict the member's own direct vote? ==")
    own = trust_cases(v, links)
    trust_report(own, "chosen delegate, all referenda", rng)
    trust_report(own[(own.pi > .3) & (own.pi < .7)], "chosen delegate, contested (aye share 0.3 to 0.7)", rng)
    trust_report(own[own.tj < own.ti], "chosen delegate voted before the member", rng)
    trust_report(own[own.tj > own.ti], "chosen delegate voted after the member", rng)
    members = links[["account"]].drop_duplicates()
    other = members.merge(pd.DataFrame({"delegate": links.delegate.unique()}), how="cross")
    other = other.merge(links.assign(chosen=1), on=["account", "delegate"], how="left")
    ctl = trust_cases(v, other[other.chosen.isna()][["account", "delegate"]])
    key = set(zip(own.referendum, own.account))
    ctl = ctl[[kk in key for kk in zip(ctl.referendum, ctl.account)]]
    trust_report(ctl, "control: delegates the member never chose, same member and referendum", rng)
    trust_report(ctl[(ctl.pi > .3) & (ctl.pi < .7)], "control, contested", rng)
    gamma_train = trust_report(own[own.year < TEST_FROM], f"chosen delegate, referenda before {TEST_FROM} (used in part 3)", rng)
    trust_report(own[own.year >= TEST_FROM], f"chosen delegate, referenda from {TEST_FROM}", rng)
    # Look-ahead: a link is known from a sampled referendum that may be later than the vote compared.
    # First sighting = first vote of the earliest sampled referendum that lists the link.
    ref_start = v.groupby("referendum").t.min()
    seen = sample[sample.is_delegating == 1][["referendum", "account", "delegate"]].copy()
    seen["seen"] = ref_start.reindex(seen.referendum).to_numpy()
    first_seen = seen.groupby(["account", "delegate"]).seen.min().reset_index()
    own = own.merge(first_seen, on=["account", "delegate"], how="left")
    after = (ref_start.reindex(own.referendum).to_numpy() > own.seen.to_numpy())
    print(f"  cases in referenda that began after the link was first seen: {int(after.sum())} of {len(own)}")
    trust_report(own[~after], "votes in referenda up to the first sighting of the link", rng)
    trust_report(own[after], "votes in referenda after the first sighting of the link", rng)
    trust_report(own[after & (own.year < TEST_FROM)], f"after the first sighting, before {TEST_FROM}", rng)
    trust_report(own[after & (own.year >= TEST_FROM)], f"after the first sighting, from {TEST_FROM}", rng)

    print("== 2. learned links ==")
    els, n_active = elections(v)
    detail: list = []
    res = dl.replay(els, n_active, detail=detail)
    dl.report(res, f"first {dl.EARLY:.0%} of direct voters known, LAMBDA = {dl.LAMBDA}, M = {dl.M}, directional chance, "
                   f"referenda from {TEST_FROM}", threshold=THRESHOLD)
    contested = res[(res.final > .3) & (res.final < .7)]
    dl.report(contested, "same, only referenda whose final aye share is between 0.3 and 0.7", threshold=THRESHOLD)
    res.drop(columns=["eid"]).to_csv("learned_links_polkadot.csv", index=False)
    print("== every variant tried (same test referenda); Brier score per later vote ==")
    for kw in [dict(chance_rule="symmetric"), dict(ordered=True), dict(lam=0.5), dict(lam=2.0), dict(lam=5.0),
               dict(m=0.5), dict(m=2.0), dict(m=5.0), dict(early=0.5), dict(early=0.1)]:
        r = dl.replay(els, n_active, **kw)
        wts = r.n - r.early
        print(f"  {kw}: " + ", ".join(f"{name} {float((r[f'brier_{name}'] * wts).sum() / wts.sum()):.4f}"
                                       for name in ("tally", "lean", "links", "both"))
              + f"; bias of links {float((r.share_links - r.late).mean()):+.4f}, coverage {r.coverage.mean():.3f}")
    print("== the same replay with each member's first vote call in place of the last ==")
    els_first, n_first = elections(load_calls(calls_path, keep="first"))
    r = dl.replay(els_first, n_first)
    wts = r.n - r.early
    print("  first call: " + ", ".join(f"{name} {float((r[f'brier_{name}'] * wts).sum() / wts.sum()):.4f}"
                                     for name in ("tally", "lean", "links", "both")))
    print(f"== member positions in a few dimensions (fixed split at {TEST_FROM}) ==")
    for rank in (2, 5, 10):
        dl.factor_test(els, n_active, rank=rank)

    print("== 3. chosen delegates against learned links ==")
    chosen_against_learned(els, detail, links, gamma_train)

    print("== differences between predictors, bootstrap over votes (4000 draws) ==")
    files = [("Polkadot", "learned_links_polkadot.csv")] + ([("Wikipedia", sys.argv[3])] if len(sys.argv) > 3 else [])
    for name, path in files:
        for a, b in (("links", "tally"), ("lean", "tally"), ("both", "lean"), ("both", "links")):
            print(f"  {name}: {paired(path, a, b)}")
