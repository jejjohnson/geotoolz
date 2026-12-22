"""Climate Data Store: ERA5 (``[cds]``) and in-situ stations (``[cds-insitu]``).

- `CDSSource`: download and open a dataset as an `xarray.Dataset`; its form
  comes from a `CDSFormProfile` (`REANALYSIS`, `INSITU`). GRIB output needs
  the ``[grib]`` extra.
- `CDSInsituArchive` / `ArchiveCoverage`: a local GeoParquet archive of the
  in-situ datasets, by preset (`PRESET_TO_DATASET`).
- `CDSCredentials`, `load_cds`: the URL and key.
"""

from __future__ import annotations

from geoproducts.cds._src.archive import (
    PRESET_TO_DATASET,
    ArchiveCoverage,
    CDSInsituArchive,
)
from geoproducts.cds._src.credentials import CDSCredentials, load_cds
from geoproducts.cds._src.profiles import INSITU, REANALYSIS, CDSFormProfile
from geoproducts.cds._src.source import CDSSource


__all__ = [
    "INSITU",
    "PRESET_TO_DATASET",
    "REANALYSIS",
    "ArchiveCoverage",
    "CDSCredentials",
    "CDSFormProfile",
    "CDSInsituArchive",
    "CDSSource",
    "load_cds",
]
