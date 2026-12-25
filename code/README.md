# Statistical quorum: reference code

`statquorum.py` is the Python reference implementation.

- `legacy_*` functions port the Mathematica notebook `Statistical Quorum.nb` (the 2018 formulation) so that its results stay reproducible.
- The other functions implement the quantities the theory paper builds on: the identity that links a tally to the full-membership result, the lead needed at each turnout under each assumption about non-voters, and the tipping points of an observed tally.

Run the tests with:

```
pip install numpy scipy pytest
cd code && python -m pytest -q
```

Two things the tests document about the 2018 draft:

- Table 1 (Brexit 59.8%, US 2016 52.6%) and the notebook's dynamic-quorum output were computed with `c = 1`, while the notebook's code and its other outputs use `c = 10`. With `c = 10` the table values are 75.9% and 57.2%.
- The notebook's stored output for the competing-proposals cell (0.99925) predates a later correction to that formula; the code as it stands gives a value indistinguishable from 1 for that input.

## Working paper (December 2026)

The working paper is `paper/statistical-quorum-working-paper.tex` (PDF beside it).

- `paper_tables.py` computes the paper's two tables and the participation checks. All of
  it is exact: the wrong-call probabilities come from dynamic programming over tallies,
  not from random simulation. `python paper_tables.py ../paper/tables` writes the CSVs.
- `fig_quorum_map.py` draws Figure 1. `python fig_quorum_map.py ../paper/figures/quorum_map.png`.
- `statquorum.py` now also has the tempered-posterior credibility (`tempered_credibility`,
  of which random arrival and the 2018 formula are the cases `eta = 1` and `eta = c / K`)
  and Polkadot's adaptive quorum biasing curve.
- `fig_vote_unfolding.py` draws Figure 2 (one simulated vote, fixed seed).
  `python fig_vote_unfolding.py ../paper/figures/vote_unfolding.png`.

## Correction after the independent proof check (25 December 2026)

The 2018 formula is not participation-monotone: with `c = 1` and 150 members, a 15th vote
against a 75 to 14 tally raises the credibility of acceptance by about 8e-9
(`test_2018_formula_is_not_participation_monotone`; `paper_tables.legacy_participation_violations`
lists all such tallies for a given size). An earlier grid check up to 101 members had
found none. A learning rate fixed during the vote does not have the defect.

## Arrivals section (25 December 2026)

`paper/arrivals.tex` is pulled into the working paper with `\input{arrivals}` as its
Section 7. Its code is `arrivals.py` (36 tests in `test_arrivals.py`), `arrivals_rfa.py`,
`arrivals_rfa_figure.py` and `arrivals_polkadot.py`; its tables are in
`paper/tables/arrivals/`. To build the paper, compile
`paper/statistical-quorum-working-paper.tex` from the `paper/` folder.

## One main rule (25 December 2026)

The paper's main text now carries one rule, `statquorum.rule_credibility`: every vote
cast counts as `c / N` of a random draw from the non-voters, with `c = 10` in the
examples. What is fixed is the evidence weight of a vote; an early vote still moves the
predicted result more, because it stands in for more non-voters. The 2018 formula
(`legacy_credibility`, weight `c / K`) and random arrival (weight 1) are variants,
compared in the paper's Appendix A. Tables and both figures use the rule; the CSV tables
keep a column for the 2018 formula.

## Attention section (25 December 2026)

`attention.py` holds the checks and numbers for `paper/attention.tex` (Section "Attention
as a fixed resource"): the cost of one decision under the rule (large-community limit) and
under the bounded-correlation curve, level attention with early closing against a fixed
quorum on the same votes, and a simulation of steering policies. `python attention.py`
prints every number the section quotes (about 4 minutes, fixed seed); a record of that
output is `paper/tables/attention/attention_numbers.txt`. `test_attention.py` checks the
counting results on random instances and that the rule table agrees with `paper_tables.py`.
