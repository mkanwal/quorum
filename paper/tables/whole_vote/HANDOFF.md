# The whole-vote rule: hand-off for the paper (26 Dec 2026)

Max's decision (voice, 02:15 UTC): "let's go with the simplest one where everyone counts as
a single person, so that the math is clean." He did not name an allowance. All numbers
below are in `numbers.txt` beside this file; `map_k*.csv` and `live_k*.csv` hold the curves.

## 1. Definition, in the paper's notation

N members, threshold tau, tally (Y, Z), n = Y + Z, K = N - n silent members, S the number
of silent members in favour; the proposal passes in full when Y + S > tau N.

**Base case (allowance 1).** It is Definition `def:rule` with w = 1 and nothing else:
theta ~ Beta(1 + Y, 1 + Z), S | theta ~ Bin(K, theta), C(Y, Z) = P(Y + S > tau N), quorum
at level 1 - alpha when C >= 1 - alpha (accept) or C <= alpha (reject). Equivalently S is
BetaBin(K; 1 + Y, 1 + Z). It is the exact posterior when every number of members in favour
is equally likely beforehand and votes arrive in random order. This is the rule the paper
has called the random-sample rule; it now leads.

**The one added idea (allowance k > 1).** Early voters may not be typical: each member in
favour is w times as likely as each member against to cast the next vote (Wallenius'
noncentral hypergeometric), and log w is spread evenly on [-log k, log k], independently
of the number M in favour, because it is not known which side is the eager one. The
credibility is C_k(Y, Z) = P(M > tau N | tally) under that belief. It has no closed form
in small communities; it is an exact table (sum over M and over 41 values of w).
k = 1 gives the base case. In a very large community, with a, b the yes and no votes as
shares of the community, the tally passes for every eagerness up to k exactly when
a > (1 - (1 - 2b)^k) / 2 (the independent check's formula).

## 2. How a community sets it

The bar 1 - alpha is the price of a wrong call in votes. The allowance is the only other
number. It cannot be fitted as a belief from past votes (that test failed, note Section 8).
What the data support: a fixed allowance, checked by a backtest where the record is long
and stable (Wikipedia: 4.8 in both halves; Polkadot: unstable). A community with no record
should start cautious (8) and lower it only when its record shows fewer wrong calls than
stated.

## 3. Numbers (community of 100, simple majority)

| | allowance 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Figure 1: credibility of 35 to 0 | > 0.999999 | > 0.999999 | > 0.999999 | 0.99996 |
| Figure 1: credibility of 18 to 17 | 0.553 | 0.529 | 0.512 | 0.506 |
| unanimous first votes that settle, 90% / 99% | 3 / 6 | 3 / 7 | 4 / 10 | 5 / 16 |
| votes needed at a two-to-one split, 90% | 15 | 27 | 63 | 75 |
| votes needed at a three-to-two split, 90% | 35 | 65 | 85 | 85 |
| 90%, own belief: votes; stated; made | 9.5; 7.06%; 7.06% | 14.4; 7.60%; 6.95% | 24.7; 8.09%; 6.51% | 35.5; 7.37%; 5.32% |
| 90%, random order: votes; made | 9.5; 7.06% | 14.9; 4.74% | 27.7; 2.23% | 42.5; 0.46% |
| 90%, supporters 2x as eager: made | 13.70% | 10.87% | 4.36% | 1.48% |
| 90%, supporters 4x as eager: made | 24.30% | 21.93% | 13.80% | 6.27% |
| 99%, own belief: votes; stated; made | 26.4; 0.69%; 0.69% | 35.9; 0.66%; 0.56% | 47.4; 0.61%; 0.45% | 55.2; 0.48%; 0.34% |
| 99%, supporters 2x as eager: made | 6.03% | 1.68% | 0.11% | 0.00% |
| worst split, random order, 90% | 44.7% at 51 | 26.1% at 50 | 13.2% at 51 | 2.9% at 50 |
| 40 in favour, supporters 2x, 90% | 57.6% after 23 votes | 40.6% after 42 | 14.8% after 69 | 5.7% after 83 |
| 20 proposals, 600 votes, 90%: decided; wrong | 20.0; 1.39 (190 votes used) | 20.0; 0.96 (299) | 18.1; 0.44 (513) | 11.5; 0.09 (597) |
| votes to decide all 20, 90% | 190 | 299 | 552 | 849 |

Fixed 30% quorum on the same draws: 600 votes, 1.2 wrong of 20; 50% quorum: 1000 votes, 0.8 wrong.
The 99% level for many proposals and a community of 400 are at the end of `numbers.txt`.

Real votes, all votes of each data set, wrong calls stated / made (community = those who
voted, size known in hindsight; a wrong call is one the final count overturns):

| | Wikipedia 90% | Wikipedia 99% | Polkadot 90% | Polkadot 99% |
|---|---|---|---|---|
| allowance 1 | 141 / 241 | 13.2 / 117 | 18.9 / 56 | 2.0 / 28 |
| allowance 2 | 161 / 220 | 13.6 / 83 | 21.0 / 50 | 2.0 / 19 |
| allowance 4 | 161 / 156 | 11.7 / 32 | 23.3 / 37 | 1.9 / 12 |
| allowance 8 | 142 / 74 | 10.0 / 4 | 22.9 / 24 | 1.5 / 3 |
| old rule, c = 10 | 165 / 63 | 13.0 / 13 | 25.5 / 15 | 2.2 / 6 |

At equal wrong calls on Wikipedia all of these use about the same share of the votes
(5%: 33 to 35; 2%: 47 to 49; 1%: 52 to 57), within about 4 either way.

## 4. What the paper must say openly

- The base case is exactly calibrated under its own belief and badly overconfident on real
  votes (Wikipedia 99%: 13 stated, 117 made). The paper's own story (voters may not be
  typical) is the reason, and the allowance is the answer. Of the four allowances only 8
  kept its word on both data sets, and it was looked at after seeing those votes.
- A few unanimous first votes settle a proposal at any community size (3 at 90%, 6 at 99%
  in the base case; 5 and 16 at allowance 8). It is a number of votes, not a share.
  Max dislikes a separate minimum, so the paper states the property and does not add one.
- One fixed level is near the frontier, not on it (base case, 90%: 9.5 votes where 9.1
  suffice).

## 5. Which results survive

| Result | Base case (allowance 1) | Allowance k > 1 |
|---|---|---|
| Definition and closed form | survive: `def:rule` at w = 1 | exact table; large-community formula above |
| No reward for staying home (`prop:rulemonotone`) | proved (the proposition holds for every constant w, so for w = 1) | computed, not proved: holds for k = 2, 4, 8 at 100 members and at 400 with 41 values of w; fails on a five-value grid at 400. State as computed and state the grid. |
| Calibration under its own belief | exact (7.06% stated and made at 90%) | near: stated slightly above made, because the tally does not carry all the order's information |
| Identity, tipping gap, audit theorem, impossibility, late votes, attention theorem, frontier theorem | unaffected (attention numbers change) | unaffected |
| "A participation requirement nobody had to choose" (17% turnout) | lost; replace by the unanimous-votes property | lost |
| "Why caution should not shrink with size", UK referendum 0.65, eq. `rulecorr` | lost for the main rule; belongs with the old rule in the appendix. With whole votes the referendum's credibility is 1 at allowance 1 and flips if Leave voters were more than 1.17 times as eager | |
| "What our rule is for", worked example (40 in favour) | numbers change: see the table | |

The old rule (c = 10) goes to the appendix with these facts: it is whole votes with N/c
imaginary votes a side in its predicted share only; it asks for a share of the community
(17 of 100 unanimous); it is about 10 votes in 100 inside the idealised frontier and about
0 to 5 on Wikipedia; cautious at 90% and exact at 99% on Wikipedia, too confident at 99%
on early Polkadot votes.

## 6. Code entry points (`code/whole_vote.py`, tests in `test_whole_vote.py`)

- `tally_credibility(yes, no, N, k=1, tau=0.5)`: Figure 1's probabilities; replaces `sq.rule_credibility(y, z, N, c=C)`.
- `credibility(N, k, tau)`: the whole table C[Y, Z] (cached).
- `rule_table(N, k, level, tau)`: +1 / -1 / 0 table, the same convention as `attention.py` and `paper_tables.decision_tables`, so `attention.illustration(rng, table, q)` and `paper_tables.live_watching(N, m, table, eagerness=...)` take it as is.
- `share_needed(N, k, level)`: the map curve (votes cast, fewest yes accepted, share, interpolated crossing), the same quantity as `fig_story._share_needed`.
- `live(N, k, level, supporters)`: wrong calls and mean votes for every split, for Figure 3.
- `stated_and_made(N, k, level, world)`, `own_world(k)`: averages with stated against made.
- `unanimous(N, k, level)`, `is_monotone(N, k)`.
- `python whole_vote.py wiki-RfA.txt.gz polkadot_calls_300.pkl` rewrites `numbers.txt` and the csv files (about four minutes). Data: `/mnt/project-files/vote-arrival-data/`.
- For k = 1, `sq.random_arrival_credibility(y, z, N, leading=False)` gives the same values as `tally_credibility` (checked on six tallies, equal to 15 digits), so the paper's existing code for the random-sample rule already draws the base case.
