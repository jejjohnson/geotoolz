# geotoolz-contracts (`geocontracts`) — agent rules

The shared vocabulary of the readers and the operators. The root
[`AGENTS.md`](../../AGENTS.md) applies too; this file adds what is specific
to `geocontracts`.

- **It is the bottom of the workspace.** It depends on numpy and pandas only
  and imports no other workspace package. Carriers are read by their `dims`,
  `attrs`, `data` and `fill_value`. xarray is imported only inside the
  functions that build an xarray object. An import-linter contract, ruff's
  `TID251` and `tests/test_contract.py` enforce this.
- **What belongs here:** what data must be (a variable, a contract) and what
  a request asks for (a box, a time range). Computing new values belongs in
  `geoops` or `xrops`, and reading files in the readers.

| Module | Holds |
|---|---|
| `_src/variable.py` | `Variable`, the named entries, `REGISTRY`, `resolve`, `register` |
| `_src/validation.py` | `validate_variable`, `validate_dataset`, `apply_cf_attrs`, `ValidationReport` |
| `_src/contract.py` | `Level`, `Stage`, `Shape`, `Contract`, and the named contracts (`L1_RADIANCE_SCENE`, …) |
| `_src/geometry.py`, `_src/time.py`, `_src/levels.py` | `BBox`, `TimeRange`, `DepthRange`, `PressureLevels` |
| `_src/subset.py` | `subset_bbox`, `subset_time`, `subset_where` |
| `_src/cf.py` | public as `geocontracts.cf`: coordinate validators and renames |

- **A new variable** goes in `_src/variable.py`, in its section and in
  `REGISTRY`, with the CF standard name where one exists and canonical units.
  Export it from `__init__.py`.
- **An issue code names the field that fails** (`missing_units`,
  `wrong_shape`, `missing_fwhm`), so a caller can match on it.
- **Keyed by level, variable and shape, not by reader.** Which contract a
  product meets is declared by its reader.
