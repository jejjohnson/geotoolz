"""`geoproducts` — readers for Earth-observation data products and archives.

One subpackage per mission or provider, and the geometry of what is read
picks the carrier. One acquisition on an affine grid is a lazy
`geoarray.RasterSource` whose reads return a `geoarray.GeoArray`, a swath is a
`geoarray.GeoSwath`, and cubes over time, station series, profiles and
along-track data are an `xarray.Dataset`. The package installs without the
operator libraries; georeader is only its internal engine (map-coordinate
windows, reprojection), never in its API.

Public surface:

- `ProductReader` — the ABC for product readers: a `geoarray.RasterSource`
  (``grid``, ``read_window``, ``load``) plus ``read_from_bounds`` /
  ``read_from_center_coords``, band names and track; subclasses implement
  ``_read_window(PixelWindow)``. File formats and object storage come from
  geotoolz-cloud, through each reader's extra.
- `ProductContract` — what a product holds: its level, quantities, units and
  shape (`geocontracts.Contract`) and the provider's own level. A reader has
  it as ``contract``, an archive dataset as ``DatasetInfo.contract``, and a
  reader that is a function is in its subpackage's ``CONTRACTS``.
- `stack` — several readers' bands on one reference grid.
- Per-sensor / per-provider subpackages, each exposing ``Reader``,
  ``BANDS`` / ``CONSTANTS`` and ``presets`` (keyword arguments for geoops
  operators, with the product's band names filled in):
  ``toy_sensor`` is the in-memory reference reader; ``goes`` reads
  GOES-R ABI L1b radiances and L2 products (``[goes]`` extra) and
  ``himawari`` Himawari-8 / -9 AHI HSD segments and L2 cloud products,
  both finding them in NOAA's public buckets; ``sentinel1`` reads a
  Sentinel-1 GRD SAFE product into its annotation and calibration arrays and
  a `geoarray.Scene` of digital numbers; ``emit`` reads an EMIT L1B
  radiance granule into a `geoarray.Scene` in sensor geometry, with its
  GLT (``[emit]`` extra).
- Archive services, each a `DataSource` that turns a request into the
  service's own query and opens an `xarray.Dataset`: ``cmems`` (Copernicus
  Marine), ``cds`` (Climate Data Store), ``aemet`` (AEMET OpenData),
  ``gebco`` (GEBCO and ETOPO bathymetry) and ``local`` (methane L2 files on
  disk), behind the extras of the same names.
  The types of a request (`BBox`, `TimeRange`, `Variable`, …) are in
  `geocontracts`.
- `DataSource`, `DatasetInfo`, `DatasetKind`, `Request`, `Station`,
  `StationCollection` — what every archive source takes and describes.
- `CATALOG`, `CatalogEntry`, `all_entries`, `describe` — archive datasets by
  short name (``"era5.single_levels"``).
"""

from __future__ import annotations

from geoproducts import (
    aemet,
    cds,
    cmems,
    emit,
    gebco,
    goes,
    himawari,
    local,
    sentinel1,
    toy_sensor,
)
from geoproducts._src.archive import DatasetInfo, DatasetKind, DataSource
from geoproducts._src.base import ProductReader
from geoproducts._src.catalog import CATALOG, CatalogEntry, all_entries, describe
from geoproducts._src.contracts import ProductContract
from geoproducts._src.request import Request
from geoproducts._src.stack import stack
from geoproducts._src.station import Station, StationCollection


__version__ = "0.9.0"  # x-release-please-version

__all__ = [
    "CATALOG",
    "CatalogEntry",
    "DataSource",
    "DatasetInfo",
    "DatasetKind",
    "ProductContract",
    "ProductReader",
    "Request",
    "Station",
    "StationCollection",
    "__version__",
    "aemet",
    "all_entries",
    "cds",
    "cmems",
    "describe",
    "emit",
    "gebco",
    "goes",
    "himawari",
    "local",
    "sentinel1",
    "stack",
    "toy_sensor",
]
