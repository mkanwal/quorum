# Kusama test of the learned-links rule: written before any Kusama vote was seen

Written 2026-12-25, about 22:45 UTC, by the delegation thread. At this time no Kusama
vote, tally or referendum list has been downloaded or looked at by this thread. The git
commit that adds this file is the time stamp.

## Why

The independent check of the delegation note found that the allowance for learned links
was designed after Polkadot's referenda from 2025 had been looked at, so the Polkadot
table is not a clean confirmation. The same settings held on Wikipedia, but the link
estimator had been shaped on Wikipedia. Kusama has taken no part in anything.

## Data

- Source: Subsquare, `https://kusama-api.subsquare.io/gov2/referendums/{n}/vote-calls`,
  every OpenGov referendum from index 0 to the newest (`fetch_kusama_vote_calls.py`).
- Votes: standard aye or nay calls only. One account, one vote (head count, not tokens).
  Each account's last call in a referendum counts (primary); its first call is a
  secondary run.
- Referenda: those with at least 30 direct aye or nay votes. Members who may have links:
  accounts with at least 15 votes in the whole file (this looks ahead a little; it is the
  rule as it was run on Polkadot and stays unchanged).

## Rule (nothing is chosen on Kusama)

- Script `delegation_fixed_allowance.py`, run once with `last half`.
- Members of a referendum are the accounts that end up voting directly; the full result
  is their final head count; threshold one half; c = 10.
- Links are learned only from referenda that had ended before the one at hand, with the
  estimator of the note (agreement beyond directional chance, shrinkage 1, base weight 1).
- Margin (allowance) fixed at the values chosen on Polkadot's second half of 2024: all
  links (sparseness 0), full strength (1), shared-deviation correlation 1.
- Scored referenda: the later half by time of first vote (at or after the median first
  vote of the referenda with at least 30 votes). The earlier half only teaches links.
- Credibility is computed after every direct vote. A call is made the first time it is at
  least the level or at most one minus the level; the call is wrong if it is on the other
  side from the final head count.

## Measures and what counts as a pass

- A, forecast. Log loss of the credibility (clipped at 0.0001, averaged within a
  referendum and then over referenda) for the rule with links and the allowance, minus the
  same for the rule without delegation. Pass if the 95% bootstrap interval over referenda
  (4,000 draws, seed 20261226) lies below zero.
- B, reliability. Share of wrong calls with links and the allowance at levels 0.9, 0.95
  and 0.99. Pass if the share is at most 10%, 5% and 1% respectively, all three.
- C, the problem the allowance answers. Links without the allowance at level 0.99: is the
  share of wrong calls above 1%? Reported, not a pass or fail of the allowance.
- Also reported, not pass or fail: the share of votes in at the call for each rule and
  level; the same run with first vote calls.
- If fewer than 100 referenda are scored, the test is reported as too small to settle
  anything.

## What will be reported

The output of the one run, whichever way it goes, with A and B stated as pass or fail.
Anything looked at afterwards on Kusama (other settings, other splits) will be labelled
as exploration after the fact.
