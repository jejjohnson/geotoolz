"""Satellite L2 files already on disk, opened as `xarray.Dataset` (``[local]``).

- `LocalL2Source`: the openers below by short name (`LOCAL_DATASETS`), with
  bounding-box, time and quality screening.
- Methane scenes: `open_tropomi_ch4_l2`, `open_emit_ch4_l2b`,
  `open_av3_ch4_l2b`, `open_ghgsat_ch4_l2`.
- The EMIT L2A mask, and EMIT's lookup table: `open_emit_l2a_mask`,
  `orthorectify`.
- Plume complexes: `open_ch4_plume_complexes`, `plume_outline`.
- Gridded emission inventories: `open_ch4_inventory`.
- `CONTRACTS`: what each opener returns (level, quantity, shape and the
  provider's level), by the opener's name.
- `ProductGridError`, `MissingPropertyError`.
"""

from __future__ import annotations

from geoproducts.local._src.catalog import LOCAL_DATASETS
from geoproducts.local._src.contracts import CONTRACTS
from geoproducts.local._src.errors import MissingPropertyError, ProductGridError
from geoproducts.local._src.openers import (
    open_av3_ch4_l2b,
    open_ch4_inventory,
    open_ch4_plume_complexes,
    open_emit_ch4_l2b,
    open_emit_l2a_mask,
    open_ghgsat_ch4_l2,
    open_tropomi_ch4_l2,
    orthorectify,
    plume_outline,
)
from geoproducts.local._src.source import LocalL2Source


__all__ = [
    "CONTRACTS",
    "LOCAL_DATASETS",
    "LocalL2Source",
    "MissingPropertyError",
    "ProductGridError",
    "open_av3_ch4_l2b",
    "open_ch4_inventory",
    "open_ch4_plume_complexes",
    "open_emit_ch4_l2b",
    "open_emit_l2a_mask",
    "open_ghgsat_ch4_l2",
    "open_tropomi_ch4_l2",
    "orthorectify",
    "plume_outline",
]
