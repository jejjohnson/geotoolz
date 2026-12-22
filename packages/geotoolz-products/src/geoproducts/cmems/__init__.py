"""Copernicus Marine Data Store: `CMEMSSource` (``[cmems]``).

- `CMEMSSource`: subset, download or open a dataset as an `xarray.Dataset`.
- `CMEMSCredentials`, `load_cmems`: the user name and password.
"""

from __future__ import annotations

from geoproducts.cmems._src.credentials import CMEMSCredentials, load_cmems
from geoproducts.cmems._src.source import CMEMSSource


__all__ = [
    "CMEMSCredentials",
    "CMEMSSource",
    "load_cmems",
]
