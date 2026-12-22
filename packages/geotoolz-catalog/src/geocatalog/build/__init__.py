"""`geocatalog.build` — index raster, array and vector files into a catalog.

- `build_raster_catalog` — GeoTIFF / COG footprints, CRS and resolution,
  with the time parsed from the filename (``filename_regex`` +
  ``date_format``).
- `build_xarray_catalog` — NetCDF / Zarr variables (``[xarray-raster]``
  extra; loads lazily).
- `build_vector_catalog` — vector files (``[vector]`` extra; loads
  lazily).
- `build_state_catalog` — model states (analyses, forecasts, ensemble
  members): NetCDF / Zarr files with the run time, member, kind,
  producer and parents read into reserved columns (``[xarray-raster]``
  extra; loads lazily). Query and load them with `geocatalog.states`.
- `create_collection` — a new Icechunk collection (a versioned Zarr
  store whose groups carry their own rows), described by a
  `CollectionSchema`: the spatial cell size, the longest interval and
  the fields to index (``[icechunk]`` extra).
- `ingest_virtual` — COGs and NetCDF-4 files as scenes of such a
  collection, by reference: their pixels stay where they are
  (``[virtual]`` extra). `VirtualIngestError` names a file that cannot be.
  `SwathGeoreference` places EMIT L1B swaths by their LOC files (``[swath]``
  extra).
- `append_files` — add files to an existing GeoParquet catalog without
  rebuilding it.

```python
from glob import glob

from geocatalog.build import build_raster_catalog

catalog = build_raster_catalog(
    sorted(glob("scenes/*.tif")),        # e.g. scenes/S2_20240601.tif
    filename_regex=r"_(?P<date>\\d{8})",
    date_format="%Y%m%d",
)
```
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from geocatalog._src._lazy import lazy_getattr
from geocatalog._src.backends.icechunk.create import create_collection
from geocatalog._src.backends.icechunk.schema import CollectionSchema
from geocatalog._src.backends.icechunk.virtual import (
    SwathGeoreference,
    VirtualIngestError,
    ingest_virtual,
)
from geocatalog._src.formats.raster import build_raster_catalog
from geocatalog._src.storage.streaming import append_files


if TYPE_CHECKING:
    from geocatalog._src.formats.states import build_state_catalog
    from geocatalog._src.formats.vector import build_vector_catalog
    from geocatalog._src.formats.xarray_backend import build_xarray_catalog


__all__ = [
    "CollectionSchema",
    "SwathGeoreference",
    "VirtualIngestError",
    "append_files",
    "build_raster_catalog",
    "build_state_catalog",
    "build_vector_catalog",
    "build_xarray_catalog",
    "create_collection",
    "ingest_virtual",
]


# Extras-gated names resolve lazily (`geocatalog._src._lazy.LAZY`).
__getattr__ = lazy_getattr(
    globals(),
    [
        "build_state_catalog",
        "build_vector_catalog",
        "build_xarray_catalog",
    ],
)
