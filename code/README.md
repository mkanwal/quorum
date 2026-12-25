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
