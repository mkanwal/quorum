"""Numbers quoted in the working paper.

Everything here is exact (no random sampling):

* ``tipping_table`` gives, for each example tally, the turnout, the lead, the three
  tipping points and the credibility under the 2018 formula and under random arrival;
* ``live_watching`` gives the probability that a rule watched after every vote calls
  the wrong side, by dynamic programming over the tallies a vote can pass through;
* ``check_tempered_monotone`` and ``check_curve_rule_monotone`` verify the
  participation property on a full grid of tallies.

Run ``python paper_tables.py [output_folder]`` from this folder.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import gammaln

import statquorum as sq

# (label, yes, no, population)
TALLIES = [("35-0 of 100", 35, 0, 100), ("15-5 of 100", 15, 5, 100),
           ("21-10 of 100", 21, 10, 100), ("41-39 of 100", 41, 39, 100),
           ("Brexit 2016", 17410742, 16141241, 46500001),
           ("US 2016 popular vote", 65853516, 62984825, 230585915)]


def tipping_table(c: float = 10.0) -> list[dict]:
    rows = []
    for label, yes, no, pop in TALLIES:
        t = sq.tipping_points(yes, no, pop)
        rows.append({
            "tally": label, "turnout": t.turnout, "yes_share": t.yes_share, "lead": t.lead,
            "nonvoter_yes_share_to_flip": t.nonvoter_yes_share, "gap_to_flip": t.gap,
            "correlation_to_flip": t.correlation, "early_bloc_to_flip": t.early_bloc,
            "credibility_rule_c10": sq.rule_credibility(yes, no, pop, c=c),
            "credibility_2018_c10": sq.legacy_credibility(yes, no, pop, c=c, leading=False),
            "credibility_random_arrival": sq.random_arrival_credibility(yes, no, pop, leading=False),
        })
    return rows


# ---------------------------------------------------------------------------
# Rules watched after every vote
# ---------------------------------------------------------------------------

ACCEPT, REJECT, WAIT = 1, -1, 0


def _log_posterior(yes: int, no: int, n: int) -> np.ndarray:
    """Log posterior of the number of yes members M, uniform prior, random arrival."""
    m = np.arange(n + 1)
    with np.errstate(invalid="ignore"):
        logp = (gammaln(m + 1) - gammaln(m - yes + 1) - gammaln(yes + 1)
                + gammaln(n - m + 1) - gammaln(n - m - no + 1) - gammaln(no + 1))
    logp[(m < yes) | (m > n - no)] = -np.inf
    return logp - np.logaddexp.reduce(logp[np.isfinite(logp)])


def decision_tables(n: int, alpha: float, majority: float = 0.5,
                    c: float = 10.0) -> dict[str, np.ndarray]:
    """Decision of each rule at every tally (yes, no) with yes + no < n."""
    passing = np.arange(n + 1) > majority * n          # which M make the proposal pass
    out = {name: np.zeros((n + 1, n + 1), dtype=int)
           for name in ("random arrival", "rule", "2018 formula", "every population")}
    for yes in range(n + 1):
        for no in range(n + 1 - yes):
            if yes + no in (0, n):
                continue
            cred = {"random arrival": sq.random_arrival_credibility(yes, no, n, majority=majority, leading=False),
                    "rule": sq.rule_credibility(yes, no, n, c=c, majority=majority),
                    "2018 formula": sq.legacy_credibility(yes, no, n, majority=majority, c=c, leading=False)}
            for name, value in cred.items():
                out[name][yes, no] = ACCEPT if value >= 1 - alpha else REJECT if value <= alpha else WAIT
            # prior-posterior ratio: a value of M is ruled out once its posterior falls
            # below alpha times its prior, 1 / (n + 1)
            alive = _log_posterior(yes, no, n) > math.log(alpha / (n + 1))
            if not alive[~passing].any():
                out["every population"][yes, no] = ACCEPT
            elif not alive[passing].any():
                out["every population"][yes, no] = REJECT
    return out


def live_watching(n: int, yes_members: int, table: np.ndarray, majority: float = 0.5,
                  eagerness: float = 1.0) -> dict[str, float]:
    """Exact operating characteristics of a rule watched after every vote.

    ``eagerness`` is how many times more likely a yes member is to cast the next vote
    than a no member (1 = random arrival). If the rule never calls, the full count
    decides at the last vote.
    """
    truth = ACCEPT if yes_members > majority * n else REJECT
    reach = np.zeros((n + 1, n + 1)); reach[0, 0] = 1.0
    wrong = called_early = votes = 0.0
    for cast in range(n + 1):
        for yes in range(max(0, cast - (n - yes_members)), min(cast, yes_members) + 1):
            no = cast - yes
            p = reach[yes, no]
            if p == 0.0:
                continue
            call = table[yes, no] if cast < n else truth
            if call != WAIT:
                votes += p * cast
                if cast < n:
                    called_early += p
                if call != truth:
                    wrong += p
                continue
            yes_left, no_left = yes_members - yes, n - yes_members - no
            p_yes = eagerness * yes_left / (eagerness * yes_left + no_left)
            if yes_left:
                reach[yes + 1, no] += p * p_yes
            if no_left:
                reach[yes, no + 1] += p * (1 - p_yes)
    return {"wrong": wrong, "votes": votes, "called_early": called_early}


def live_watching_table(n: int = 100, alpha: float = 0.10,
                        yes_shares=(0.30, 0.40, 0.45, 0.49, 0.50, 0.51, 0.55, 0.60, 0.70),
                        eagerness=(1.0, 2.0)) -> list[dict]:
    tables = decision_tables(n, alpha)
    rows = []
    for w in eagerness:
        for share in yes_shares:
            m = int(round(share * n))
            for name, table in tables.items():
                r = live_watching(n, m, table, eagerness=w)
                rows.append({"members": n, "alpha": alpha, "eagerness": w, "yes_members": m,
                             "rule": name, "wrong_call": r["wrong"], "mean_votes_at_call": r["votes"],
                             "called_before_last_vote": r["called_early"]})
    return rows


def prior_averaged_error(n: int = 100, alpha: float = 0.10) -> dict[str, float]:
    """Wrong calls among early calls when the population is drawn from the uniform prior."""
    tables = decision_tables(n, alpha)
    out = {}
    for name, table in tables.items():
        wrong = early = 0.0
        for m in range(n + 1):
            r = live_watching(n, m, table)
            wrong += r["wrong"] / (n + 1); early += r["called_early"] / (n + 1)
        out[name] = wrong / early
    return out


# ---------------------------------------------------------------------------
# Participation property
# ---------------------------------------------------------------------------

def check_tempered_monotone(n: int, eta_of_k, majority: float = 0.5, tol: float = 1e-12) -> int:
    """Count tallies where an extra no vote raises, or an extra yes vote lowers, P(pass)."""
    cred = lambda y, z: sq.tempered_credibility(y, z, n, eta_of_k(n - y - z), majority) \
        if y + z < n else (1.0 if y > majority * n else 0.0)
    bad = 0
    for yes in range(n):
        for no in range(n - yes):
            here = cred(yes, no)
            bad += cred(yes, no + 1) > here + tol
            bad += cred(yes + 1, no) < here - tol
    return int(bad)


def legacy_participation_violations(n: int, c: float, majority: float = 0.5,
                                    tol: float = 0.0) -> list[tuple[int, int, float, float]]:
    """Tallies where one more no vote raises the 2018 credibility of acceptance.

    Returns (yes, no, credibility before, credibility after). The learning rate c / K of
    the 2018 formula grows as votes come in, so a new vote reweights all earlier ones;
    this is what the fixed-rate theorem excludes.
    """
    cred = lambda y, z: sq.legacy_credibility(y, z, n, majority=majority, c=c, leading=False)
    out = []
    for yes in range(n):
        for no in range(n - yes - 1):
            before, after = cred(yes, no), cred(yes, no + 1)
            if after > before + tol:
                out.append((yes, no, before, after))
    return out


def curve_rule_accepts(yes: int, no: int, n: int, rho: float, majority: float = 0.5) -> bool:
    """Bounded-correlation rule: absolute majority, or a lead above the curve."""
    cast = yes + no
    if yes > majority * n:
        return True
    if cast == 0:
        return False
    return yes / cast - majority > sq.lead_required_bounded_correlation(cast / n, rho, majority)


def check_curve_rule_monotone(n: int, rho: float, majority: float = 0.5) -> int:
    """Count tallies where a no vote creates acceptance or a yes vote destroys it."""
    bad = 0
    for yes in range(n):
        for no in range(n - yes):
            here = curve_rule_accepts(yes, no, n, rho, majority)
            bad += (not here) and curve_rule_accepts(yes, no + 1, n, rho, majority)
            bad += here and not curve_rule_accepts(yes + 1, no, n, rho, majority)
    return int(bad)


def fixed_quorum_violations(n: int, quorum: float, majority: float = 0.5) -> list[tuple[int, int]]:
    """Tallies where one more no vote turns 'not valid' into 'passed' under a fixed quorum."""
    passed = lambda y, z: (y + z) >= quorum * n and y > majority * (y + z)
    return [(y, z) for y in range(n) for z in range(n - y)
            if not passed(y, z) and passed(y, z + 1)]


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main(folder: str = ".") -> None:
    out = Path(folder); out.mkdir(parents=True, exist_ok=True)
    write_csv(tipping_table(), out / "tipping_points.csv")
    write_csv(live_watching_table(), out / "live_watching.csv")
    print("wrote", out / "tipping_points.csv", "and", out / "live_watching.csv")


if __name__ == "__main__":
    main(*sys.argv[1:2])
