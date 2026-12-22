"""AEMET OpenData: station observations of the Spanish weather service (``[aemet]``).

- `AemetSource`: inventory, daily, hourly, monthly, normals, extremes and
  pollution, each as an `xarray.Dataset` on ``(station, time)``.
- `AemetArchive` / `ArchiveCoverage`: a local GeoParquet archive that keeps
  itself up to date from the API.
- `AEMETCredentials`, `load_aemet`: the API key.
- `AEMET_DATASETS`: what the source serves.
- `AemetError`, `AemetAuthError`, `AemetRateLimitError`.
"""

from __future__ import annotations

from geoproducts.aemet._src.archive import AemetArchive, ArchiveCoverage
from geoproducts.aemet._src.catalog import AEMET_DATASETS
from geoproducts.aemet._src.credentials import AEMETCredentials, load_aemet
from geoproducts.aemet._src.source import (
    AemetAuthError,
    AemetError,
    AemetRateLimitError,
    AemetSource,
)


__all__ = [
    "AEMET_DATASETS",
    "AEMETCredentials",
    "AemetArchive",
    "AemetAuthError",
    "AemetError",
    "AemetRateLimitError",
    "AemetSource",
    "ArchiveCoverage",
    "load_aemet",
]
