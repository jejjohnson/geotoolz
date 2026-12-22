<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geotoolz/main/docs/assets/packages/geotoolz-catalog/logo-dark.svg">
    <img alt="geocatalog" src="https://raw.githubusercontent.com/jejjohnson/geotoolz/main/docs/assets/packages/geotoolz-catalog/logo-light.svg" width="388">
  </picture>
</p>

# geocatalog
> Part of the [geotoolz monorepo](https://github.com/jejjohnson/geotoolz) — ships as the `geotoolz-catalog` distribution; the import name is unchanged.

[![Tests](https://github.com/jejjohnson/geotoolz/actions/workflows/ci.yml/badge.svg)](https://github.com/jejjohnson/geotoolz/actions/workflows/ci.yml)
[![Lint](https://github.com/jejjohnson/geotoolz/actions/workflows/lint.yml/badge.svg)](https://github.com/jejjohnson/geotoolz/actions/workflows/lint.yml)
[![Type Check](https://github.com/jejjohnson/geotoolz/actions/workflows/typecheck.yml/badge.svg)](https://github.com/jejjohnson/geotoolz/actions/workflows/typecheck.yml)
[![Deploy Docs](https://github.com/jejjohnson/geotoolz/actions/workflows/pages.yml/badge.svg)](https://github.com/jejjohnson/geotoolz/actions/workflows/pages.yml)
[![codecov](https://codecov.io/gh/jejjohnson/geotoolz/branch/main/graph/badge.svg)](https://codecov.io/gh/jejjohnson/geotoolz)
[![PyPI version](https://img.shields.io/pypi/v/geotoolz-catalog.svg)](https://pypi.org/project/geotoolz-catalog/)
[![Python versions](https://img.shields.io/pypi/pyversions/geocatalog.svg)](https://pypi.org/project/geotoolz-catalog/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

> **A spatiotemporal index over geospatial files.** Ask *"what overlaps this AOI between these dates?"* and get an answer in milliseconds — without opening a single file.

<p align="center"><img src="../../docs/assets/diagrams/catalog-flow.png" alt="geocatalog: sources are built into an InMemory or DuckDB catalog, queried with a GeoSlice, and only the hits are loaded as a GeoArray or a patcher RasterField" width="100%"></p>

## 30-second pitch

You have thousands (or millions) of GeoTIFFs / NetCDFs / Zarrs / shapefiles
spread across local disk, S3, or a STAC API. You want to ask:

- *"Which scenes touch this bbox between June and September?"*
- *"Which label tiles overlap which Sentinel-2 chips?"*
- *"Stream me 10⁶+ files lazily, from a remote GeoParquet, without loading them all into RAM."*

`geocatalog` indexes them once and answers all three — fast. Three backends
share one `GeoCatalog` Protocol: `InMemoryGeoCatalog` (a GeoDataFrame +
R-tree, sub-millisecond queries up to ~10⁵ rows), `DuckDBGeoCatalog`
(GeoParquet 1.1 with bbox-column predicate pushdown, scales to 10⁶+ rows
and queryable straight from `s3://` URIs) and `IcechunkGeoCatalog` (rows
stored with their data in a versioned Zarr store, read at one snapshot).

## Quickstart

```python
import pandas as pd
from geoarray import GeoArray

from geocatalog import GeoSlice
from geocatalog.backends import InMemoryGeoCatalog
from geocatalog.build import build_raster_catalog
from geocatalog.load import load_raster

catalog: InMemoryGeoCatalog = build_raster_catalog(
    filepaths=["s2_20240605.tif", "s2_20240612.tif", "s2_20240801.tif"],  # 4-band uint16, EPSG:32611
    filename_regex=r"s2_(?P<date>\d{8})\.tif",                          # time from the file name
    crs="EPSG:32611",
)                                                                        # 3 rows · footprints, times, paths

aoi = GeoSlice(
    bounds=(502_000, 4_302_000, 507_000, 4_307_000),                     # 5 km × 5 km, UTM 11N metres
    interval=pd.Interval(pd.Timestamp("2024-06-01"), pd.Timestamp("2024-06-30"), closed="both"),
    resolution=(10.0, 10.0),                                             # → grid (H, W) = (500, 500)
    crs="EPSG:32611",
)

hits: InMemoryGeoCatalog = catalog.query(aoi)                            # 2 rows — no file opened
scene: GeoArray = load_raster(hits, aoi, band_indexes=[1, 2, 3])        # (3, 500, 500) uint16 on aoi.grid
```

`hits` is itself a catalog, so queries chain and set-combine; only
`load_raster` (or `load_vector`) opens files, and only the ones that
overlap. Loaders return a [`geoarray.GeoArray`](../geotoolz-array/README.md)
on the slice grid (`scene.grid == aoi.grid`), its nodata in `fill_value`. From STAC, the same flow starts with
`geocatalog.sources.from_stac_search(client, collections=["sentinel-2-l2a"], bounds=..., datetime="2024-06", asset_key="B04")`.

## Where things live

The root holds `GeoCatalog`, `GeoSlice`, `open_catalog` and
`query` / `intersect` / `union`; everything else has exactly one home,
named for the step it serves:

| Step | Namespace | Main names |
|---|---|---|
| discover | `geocatalog.sources` | `STACSource`, `CMRSource`, `EarthAccessSource`, `GEESource`, `from_stac_search` |
| index | `geocatalog.build` | `build_raster_catalog`, `build_xarray_catalog`, `build_vector_catalog`, `build_state_catalog`, `append_files`, `create_collection`, `CollectionSchema` |
| hold | `geocatalog.backends` | `InMemoryGeoCatalog`, `DuckDBGeoCatalog`, `IcechunkGeoCatalog`, `CatalogRow`, the errors |
| join | `geocatalog.matchup` | `matchup`, `MatchupRow`, the spatial / temporal strategies |
| coverage | `geocatalog.coverage` | `counts` per day, H3 cell and sensor, `aggregate` |
| read | `geocatalog.load` | `load_raster`, `aload_raster`, `load_raster_timeseries`, `load_xarray`, `load_vector`, `load_tree` |
| model states | `geocatalog.states` | `load_states`, `forecasts`, `ensemble_at`, `forecast_chain`, `lead_window`, `at_time`, `latest_analysis`, `CF_NAMES` |
| save / share | `geocatalog.storage` | `to_geoparquet` / `from_geoparquet`, `StreamingParquetWriter`, `to_stac_collection`, `CatalogBundle` |
| stage | `geocatalog.staging` | `stage` (into a `geocloud.cache.LocalCache`) |
| patch | `geocatalog.patch` | `field_for`, `CatalogDomain` |
| grids | `geocatalog.grid` | `slice_to_window`, `is_grid_aligned`, `count_steps` |
| helpers | `geocatalog.utils` | `parse_uri`, `retry_transient_io`, UTC time helpers |

## Bridging to a patcher

`geocatalog.patch.field_for` (the `[patch]` extra) mosaics the rows a
`GeoSlice` selects into one `GeoArray` and wraps it as a
`geopatcher.RasterField`, which `geopatcher.SpatialPatcher` chips with
`split` and reassembles with `merge` (`materialize=False` gives one lazy
field per file instead):

```python
import geocatalog as gc
import geopatcher as gp

field: gp.RasterField = gc.patch.field_for(hits, aoi)      # domain (4, 500, 500) uint16, the slice grid
patches: list[gp.Patch] = list(patcher.split(field))       # see the geopatcher quickstart
```

`CatalogDomain` is the lighter option: it walks a catalog as one
`GeoSlice` per row (`domain.slices()`) for code that loads each slice
itself.

## Install

```bash
pip install geotoolz-catalog
```

Or with `uv`:

```bash
uv add geotoolz-catalog
```

| Extra | Adds | When you need it |
| --- | --- | --- |
| *(base)* | InMemory backend, raster + vector loaders, GeoParquet roundtrip | Local files, <10⁵ rows |
| `[duckdb]` | `DuckDBGeoCatalog`, streaming `build_*` (`engine="duckdb"`) | 10⁶+ rows, remote artifacts |
| `[streaming]` | Same as `[duckdb]` (the streaming writer itself is pyarrow) | Streaming builds |
| `[xarray-raster]` | `build_xarray_catalog`, `load_xarray` (NetCDF / Zarr) | xarray data |
| `[stac]` | `STACSource`, `from_stac_search`, `from_stac_items` | STAC API ingestion |
| `[earthaccess]` / `[gee]` | `EarthAccessSource` / `GEESource` | NASA Earthdata / Earth Engine ingestion |
| `[sources-all]` | `[earthaccess]` + `[stac]` + `[gee]` | Every source adapter |
| `[cloud]` | `s3://`, `gs://`, `az://`, `https://`, `hf://` reads in the builders and loaders (`geocloud.fs`) and `stage()` of remote URIs (`geocloud.files`): one client pool and the credentials in `geocloud.credentials` (geotoolz-cloud) | Cloud object storage, local caches of cloud assets |
| `[icechunk]` | `geocatalog.build.create_collection`, `IcechunkGeoCatalog` (geotoolz-cloud with its `[icechunk]` extra, geotoolz-ops with its `[zarr]` extra) | Icechunk collections |
| `[virtual]` | `geocatalog.build.ingest_virtual` (VirtualiZarr, virtual-tiff, h5py, with `[icechunk]`) | COGs and NetCDF-4 files in an Icechunk collection, by reference |
| `[swath]` | `geocatalog.build.SwathGeoreference` (geotoolz-products with its `[emit]` extra, with `[virtual]`) | EMIT L1B granules in an Icechunk collection, by reference |
| `[patch]` | `geocatalog.patch.field_for` — bridge to `geopatcher` (plus georeader, the engine of its lazy `materialize=False` fields) | Patcher / tiling workflows |
| `[coverage]` | `geocatalog.coverage` (H3 cells) | Counting scenes per day and cell |
| `[full]` | All of the above | One-shot install |

## Next steps

- **[Docs site](https://jejjohnson.github.io/geotoolz/index-3/)** — concepts, quickstart, API
- **[Concepts](https://jejjohnson.github.io/geotoolz/concepts-2/)** — mental model, backend comparison, set algebra
- **[Quickstart](https://jejjohnson.github.io/geotoolz/quickstart-1/)** — 15-minute Lake Tahoe Sentinel-2 walkthrough
- **[Recipes](https://jejjohnson.github.io/geotoolz/large-archives/)** — large archives, STAC ingestion, staging & bundles
- **[End-to-end notebook](https://jejjohnson.github.io/geotoolz/end-to-end-lake-tahoe/)** — discover Sentinel-2 over Lake Tahoe, query it and load it onto one grid (with [geotoolz](https://github.com/jejjohnson/geotoolz) and [geopatcher](https://github.com/jejjohnson/geotoolz/tree/main/packages/geotoolz-patcher))
- **[API reference](https://jejjohnson.github.io/geotoolz/reference/catalog/api/reference/)** — full mkdocstrings-generated reference

## Development

```bash
uv run poe install   # uv sync --all-groups + pre-commit
uv run poe test      # pytest
uv run poe format    # ruff format + ruff check --fix
uv run poe lint      # ruff check .
uv run poe typecheck # ty check src/geocatalog
uv run poe docs-serve # build and serve the docs site
```

## License

MIT — see `LICENSE`.
