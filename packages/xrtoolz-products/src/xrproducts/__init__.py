"""xrproducts — authenticated archive readers for xarray geodata.

``xrproducts`` turns a typed :class:`Request` into a service-specific payload
and downloads or opens an :class:`xarray.Dataset` from external geoscience
archives (CMEMS, CDS, AEMET). The typed request vocabulary
(:class:`~geocontracts.BBox`, :class:`~geocontracts.TimeRange`,
:class:`~geocontracts.Variable`, ...) lives in :mod:`geocontracts`; this
namespace exports the reader API flat.

Reader API:

- :class:`DataSource`, :class:`DatasetInfo`, :class:`DatasetKind`
- Adapters: :class:`CMEMSSource`, :class:`CDSSource`, :class:`AemetSource`,
  :class:`LocalL2Source` (files already on disk; TROPOMI / EMIT / AVIRIS-3 /
  GHGSat methane L2 openers :func:`open_tropomi_ch4_l2`,
  :func:`open_emit_ch4_l2b`, :func:`open_av3_ch4_l2b`,
  :func:`open_ghgsat_ch4_l2`; plume-complex outlines through
  :func:`open_ch4_plume_complexes` and :func:`plume_outline`; gridded
  emission inventories through :func:`open_ch4_inventory`; errors
  :class:`ProductGridError`, :class:`MissingPropertyError`).
- Credentials: :class:`CMEMSCredentials`, :class:`CDSCredentials`,
  :class:`AEMETCredentials`, :func:`load_cmems`, :func:`load_cds`,
  :func:`load_aemet`.
- Catalog: :data:`CATALOG`, :class:`CatalogEntry`, :func:`all_entries`,
  :func:`describe`.
- AEMET extras: :class:`AemetArchive`, :class:`AemetError`,
  :class:`AemetAuthError`, :class:`AemetRateLimitError`,
  :class:`ArchiveCoverage`.
- CDS extras: :class:`CDSInsituArchive`, :class:`CDSFormProfile`,
  :data:`INSITU`, :data:`REANALYSIS`.

Request types of the readers:

- :class:`Request`, composed of `geocontracts` types.
- Stations: :class:`Station`, :class:`StationCollection`.
"""

from xrproducts._src.aemet import (
    AemetArchive,
    AemetAuthError,
    AemetError,
    AemetRateLimitError,
    AemetSource,
    ArchiveCoverage,
)
from xrproducts._src.base import DatasetInfo, DatasetKind, DataSource
from xrproducts._src.catalog import CATALOG, CatalogEntry, all_entries, describe
from xrproducts._src.cds import (
    INSITU,
    REANALYSIS,
    CDSFormProfile,
    CDSInsituArchive,
    CDSSource,
)
from xrproducts._src.cmems import CMEMSSource
from xrproducts._src.credentials import (
    AEMETCredentials,
    CDSCredentials,
    CMEMSCredentials,
    load_aemet,
    load_cds,
    load_cmems,
)
from xrproducts._src.local import (
    LocalL2Source,
    MissingPropertyError,
    ProductGridError,
    open_av3_ch4_l2b,
    open_ch4_inventory,
    open_ch4_plume_complexes,
    open_emit_ch4_l2b,
    open_ghgsat_ch4_l2,
    open_tropomi_ch4_l2,
    plume_outline,
)
from xrproducts._src.request import Request
from xrproducts._src.station import Station, StationCollection


__version__ = "0.5.1"  # x-release-please-version

__all__ = [
    "CATALOG",
    "INSITU",
    "REANALYSIS",
    "AEMETCredentials",
    "AemetArchive",
    "AemetAuthError",
    "AemetError",
    "AemetRateLimitError",
    "AemetSource",
    "ArchiveCoverage",
    "CDSCredentials",
    "CDSFormProfile",
    "CDSInsituArchive",
    "CDSSource",
    "CMEMSCredentials",
    "CMEMSSource",
    "CatalogEntry",
    "DataSource",
    "DatasetInfo",
    "DatasetKind",
    "LocalL2Source",
    "MissingPropertyError",
    "ProductGridError",
    "Request",
    "Station",
    "StationCollection",
    "__version__",
    "all_entries",
    "describe",
    "load_aemet",
    "load_cds",
    "load_cmems",
    "open_av3_ch4_l2b",
    "open_ch4_inventory",
    "open_ch4_plume_complexes",
    "open_emit_ch4_l2b",
    "open_ghgsat_ch4_l2",
    "open_tropomi_ch4_l2",
    "plume_outline",
]
