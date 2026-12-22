"""Bathymetry and topography of a box: GEBCO 2026 and ETOPO 2022 (``[gebco]``).

- `GEBCOSource`: fetch a bounding box of a 15 arc-second global grid, without a
  login, or read it from a global file on disk, as an `xarray.Dataset` of
  ``bathymetry`` (m, positive down), ``land_mask`` and ``elevation``.
- `GEBCO_DATASETS`: the grids it knows, with the server each one comes from.
"""

from __future__ import annotations

from geoproducts.gebco._src.catalog import GEBCO_DATASETS
from geoproducts.gebco._src.source import GEBCOSource


__all__ = ["GEBCO_DATASETS", "GEBCOSource"]
