# Plan for the second version of the EC 2027 paper (statistical-quorum-ec27-v2.tex)

The first version (statistical-quorum-ec27.tex, commit d6b68c0) stays untouched and builds on its own.

## Section order
1. Introduction: democracy and its shortcuts; attention as a fixed budget; when has a community heard enough; a quorum of 35 treats 35-0 like 18-17; votes as evidence about the silent; the catch and the two extremes; six steps.
2. What a decision process is judged by: attention, reliability, decisiveness, fairness of attention; dominance and the frontier; reliability judged against what a rule states (calibration).
3. A partial vote is evidence about the silent members: identity, tipping gap, credibility, two readings.
4. Every quorum rule is a belief about the silent members: the map; the main rule (WAITS for the fitted-belief rule); no reward for staying home.
5. Calling a vote while it runs: guarantee on average, the audit rule, impossibility (numbers WAIT).
6. Deadlines and late voters: one clock, tipping number of late votes, why one clock can fail, two clocks from hidden groups, Wikipedia.
7. Attention across many proposals: early closing against a fixed quorum; steering (counterintuitive; near ties pay).
8. The frontier: three ways to do better (onto, along, outward); many questions (numbers WAIT).
9. Related work (to be cut to about one page).
10. Limitations and conclusion.

## Figures (at most six)
1. The idea: two tallies, same turnout, a quorum of 35 treats them alike (probabilities WAIT).
2. The map: every rule is a curve, every curve a belief (our curve WAITS).
3. Calling a vote live: wrong calls stated against made (redraw WAITS). Candidate to merge into figure 6 if space is short.
4. Time: opposition arrives late; add wrong calls expected against made in panel c.
5. Attention across proposals (our rule's curve WAITS).
6. New closing picture: the frontier of votes against wrong calls, with a fixed quorum inside it (arrow onto), one family of levels along it, and the curve with better information outside it (WAITS for the rule and the frontier thread's data).

## Space
The body is at 18 pages with the pending notes and without figure 6. To make room: cut related work to one page, shorten "Bounds in between" and the size paragraph in Section 4, and move the attention theorem's proof sketch to the appendix.

## State on 2026-12-26, 01:55 UTC

- The fitted-belief rule failed its test, so the main rule is NOT switched. Max's choice
  (keep the current rule with the frontier as yardstick, or whole votes with a fixed
  allowance) is open; seven `\pending{}` notes in the draft wait for it.
- Done without the rule: Figure 4 panel c shows wrong calls stated against made
  (`figures/story_4_time_stated.png`; the current paper keeps `story_4_time.png`);
  Figure 6, the closing frontier figure (`figures/story_6_frontier.png`, data
  `tables/frontier/closing_figure.csv`); frontier proofs in `ec27-frontier.tex`
  (Appendix G); the frontier thread's check of Section 8 applied; related work shortened;
  Wald (1945) and Arrow, Blackwell and Girshick (1949) cited for part (b) of the frontier
  theorem (DOIs checked, papers not read for this); proof of the late-votes theorem moved
  to Appendix F.
- Body: 18 pages with all six figures. Shared files (`bibliography.tex`,
  `ec27-attention-theorem.tex`) change only where `\narrativeversion` is defined, so the
  current paper builds as before (46 pages, body 16).
- Still owed: the rule-dependent passages, then the independent check of the whole draft.
