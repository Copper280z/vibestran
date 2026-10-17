# CPENTA15 formulation prototype

numpy prototype of the CPENTA15 formulations compared in `CPENTA15_FORMULATION.md`
(needs pyNastran, numpy, scipy; `MYSTRAN/.venv/bin/python` has them). `penta15.py`
holds the element: `full` (standard), `red` (3x2 integration) and the projected
assumed-strain variants in `SPECS`; `asw` is the one implemented in
`src/elements/solid_penta15.cpp`.

* `checks.py full,asw` - element rank, patch, constant-stress consistency,
  relabelling and rotation invariance.
* `split_hexa20.py`, `make_patch.py` - write the decks of
  `tests/integration/data/penta15_reference`.
* `bench.py deckdir full,asw` - benchmark table.
* `ref_values.py` - the prototype values that
  `tests/integration/test_penta15_reference.cpp` checks vibestran against.

`run_deck.py` imports `../hex20_prototype/hex20.py` for decks with CHEXA20s.
