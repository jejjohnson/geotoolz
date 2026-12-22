<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geotoolz/main/docs/assets/packages/geotoolz-products/logo-dark.svg">
    <img alt="geoproducts" src="https://raw.githubusercontent.com/jejjohnson/geotoolz/main/docs/assets/packages/geotoolz-products/logo-light.svg" width="416">
  </picture>
</p>

# geoproducts
> Part of the [geotoolz monorepo](https://github.com/jejjohnson/geotoolz) — ships as the `geotoolz-products` distribution; the import name is `geoproducts`.

[![Tests](https://github.com/jejjohnson/geotoolz/actions/workflows/ci.yml/badge.svg)](https://github.com/jejjohnson/geotoolz/actions/workflows/ci.yml)
[![Lint](https://github.com/jejjohnson/geotoolz/actions/workflows/lint.yml/badge.svg)](https://github.com/jejjohnson/geotoolz/actions/workflows/lint.yml)
[![Type Check](https://github.com/jejjohnson/geotoolz/actions/workflows/typecheck.yml/badge.svg)](https://github.com/jejjohnson/geotoolz/actions/workflows/typecheck.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Every Earth-observation product, read into the carrier its geometry needs.**
> A scene is a lazy `geoarray.RasterSource` read into a `GeoArray`, a swath is a `GeoSwath`, and an archive's cubes and station series are an `xarray.Dataset`.

<p align="center"><img src="../../docs/assets/diagrams/products-architecture.png" alt="geoproducts: one namespace per product (Reader, bucket or API helpers, BANDS, recipes, presets), built on a shared toolkit and the ProductReader contract, produces GeoArrays for geoops and geopatcher" width="100%"></p>

## 30-second pitch

Every mission ships its own format, band naming, calibration tables and,
for provider APIs, its own authentication and catalogue quirks. That
churn belongs in one place, not scattered across analysis code.
`geoproducts` gives each product a reader that hides it: `ProductReader`
is a `geoarray.RasterSource` with a lazy windowed read, named bands and an
optional pooled cloud byte-range path, and each sensor ships as a small
namespace (`Reader`, `BANDS`, `CONSTANTS`, `presets`). Mission readers
such as **GOES-R ABI** and **Himawari AHI** recover the native grid and calibrate from the
file's own coefficients; provider clients such as **Carbon Mapper** turn
REST and STAC responses into typed records and lazy rasters. The package
never depends on the operator library, so readers release on their own
schedule while their output drops straight into the operators and the
patcher. georeader stays inside, as the engine for map-coordinate windows
and reprojection; no `GeoTensor` crosses the public API.

## Install

```bash
pip install geotoolz-products                    # readers (geoarray; georeader as the engine)
pip install 'geotoolz-products[goes]'            # GOES-R ABI readers + goes.aws (geotoolz-cloud[hdf5])
pip install 'geotoolz-products[himawari]'        # Himawari L2 products + himawari.aws (geotoolz-cloud[hdf5])
pip install 'geotoolz-products[carbonmapper]'    # Carbon Mapper plume catalogue + STAC
pip install 'geotoolz-products[emit]'            # EMIT L1B radiance swath (geotoolz-cloud[hdf5], xarray, dask)
pip install 'geotoolz-products[cmems]'           # Copernicus Marine (copernicusmarine, xarray)
pip install 'geotoolz-products[cds]'             # Climate Data Store / ERA5 (cdsapi, xarray)
pip install 'geotoolz-products[cds-insitu]'      # CDS stations + their GeoParquet archive
pip install 'geotoolz-products[aemet]'           # AEMET OpenData + its GeoParquet archive
pip install 'geotoolz-products[grib]'            # GRIB output of the CDS (cfgrib / ecCodes)
pip install 'geotoolz-products[gebco]'           # GEBCO and ETOPO bathymetry (netcdf4, xarray)
pip install 'geotoolz-products[local]'           # methane L2 files on disk (netcdf4, pyproj, xarray)
```

| Extra | Pulls in | Needed for |
|---|---|---|
| *(base)* | geotoolz-array, geotoolz-contracts, georeader, numpy, pandas, rasterio | `ProductReader`, `toy_sensor`, `stack`, every sensor's `recipes` and `presets` |
| `[goes]` | geotoolz-cloud with h5py | `geoproducts.goes.Reader` (local or `s3://`, ranged reads), the `goes.aws` bucket helpers |
| `[himawari]` | h5py, geotoolz-cloud | `geoproducts.himawari.L2Reader`, the `himawari.aws` bucket helpers (the HSD `Reader` needs no extra) |
| `[carbonmapper]` | requests, pydantic, shapely, geopandas, pandas | `geoproducts.carbonmapper` |
| `[emit]` | geotoolz-cloud with h5py, xarray, dask | `geoproducts.emit.read_l1b` / `open_l1b` |
| `[cmems]` | copernicusmarine, xarray | `geoproducts.cmems.CMEMSSource` |
| `[cds]`, `[cds-insitu]`, `[grib]` | cdsapi, netcdf4, xarray; geopandas, pyarrow, loguru; cfgrib | `geoproducts.cds.CDSSource`, `CDSInsituArchive`, `format="grib"` |
| `[aemet]` | httpx, geopandas, pyarrow, loguru, netcdf4, xarray | `geoproducts.aemet.AemetSource`, `AemetArchive` |
| `[gebco]` | netcdf4, xarray | `geoproducts.gebco.GEBCOSource`: GEBCO 2026, ETOPO 2022 |
| `[local]` | netcdf4, pyproj, xarray | `geoproducts.local`: TROPOMI, EMIT, AVIRIS-3, GHGSat, inventories |

## Quickstart — a sensor reader

`toy_sensor` is the in-memory reference reader that exercises the full
`ProductReader` contract:

```python
import numpy as np
from geoarray import GeoArray, PixelWindow

from geoproducts import ProductReader, toy_sensor

data: np.ndarray = np.random.default_rng(0).random((4, 256, 256), dtype=np.float32)  # (4, 256, 256)
reader: ProductReader = toy_sensor.Reader("scene", data=data)   # shape (4, 256, 256) · crs EPSG:4326

window = PixelWindow(col_off=0, row_off=0, width=64, height=64)
chip: GeoArray = reader.read_window(window)                      # (4, 64, 64) float32
chip.attrs["band_names"]                                         # ('blue', 'green', 'red', 'nir')
scene: GeoArray = reader.load()                                  # (4, 256, 256) float32
```

Because `chip` names its bands, geotoolz operators resolve them by name
(`gz.NDVI(nir="nir", red="red")(chip)` → `(64, 64)`), and because
`reader` is a `geoarray.RasterSource` (`grid`, `read_window`, `load`),
geopatcher tiles it window by window without loading the scene. A
georeader `GeoTensor` / `GeoData` is refused with a `TypeError`: convert
it with `geoarray.interop.georeader.from_georeader` /
`source_from_georeader`.

## GOES-R ABI

GOES-16 … GOES-19, L1b radiances and every L2 product, straight from NOAA's
public, anonymous AWS buckets. Every file sits on the `+proj=geos` fixed
grid; windows decompress only the chunks they touch:

```python
from pathlib import Path

from geoarray import GeoArray

import geoops as gz
from geocontracts import TimeRange
from geoproducts import goes, stack
from geoproducts.goes import aws

files: list[aws.ABIFile] = aws.list_files(
    satellite="G19", product="ABI-L1b-RadC",                  # GOES-East, CONUS sector
    time=TimeRange.parse("2026-10-07T18:00", "2026-10-07T18:10"),
    channel=13,                                               # 10.3 µm clean IR window
)                                                             # 2 scans · ~4 MB each
reader: goes.Reader = goes.Reader(
    aws.download(files[0], "data/goes"), calibration="brightness_temperature"
)                                                             # (1, 1500, 2500) · 2 km
bt: GeoArray = reader.read_from_bounds(
    (-100.0, 30.0, -95.0, 35.0), crs_bounds="EPSG:4326"
)                                                             # (1, 219, 266) float32 K

cmi: goes.L2Reader = goes.L2Reader(mcmip_path)                # (16, 500, 500) C01 … C16, calibrated
acm: goes.L2Reader = goes.L2Reader(acm_path)                  # (2, 500, 500) uint8 BCM, ACM
acha: goes.L2Reader = goes.L2Reader(acha_path)                # (1, 250, 250) cloud-top height, 4 km
scene: GeoArray = stack([cmi, acm, acha])                     # (19, 500, 500) on one grid
rgb: GeoArray = gz.viz.RGBRecipe(**goes.recipes.DAY_CLOUD_PHASE.kwargs)(scene)   # (3, 500, 500) float32 in [0, 1]
```

<p align="center"><img src="../../docs/assets/figures/goes-recipes.jpg" alt="True colour, natural colour, day cloud phase and fire temperature RGBs of one GOES-19 mesoscale scan" width="100%"></p>

Calibration uses the coefficients in each file. The RGB composites
are data in `goes.recipes` (`gz.viz.RGBRecipe(**goes.recipes.TRUE_COLOR.kwargs)`),
and `goes.presets` holds the ABI settings of other geotoolz operators:
`NDVI`, `SYNTHETIC_GREEN`, `MASK_CLOUDS` and `PARALLAX`. Neither needs the
operators installed until you build one.

## Himawari AHI

Himawari-8 / -9 at 140.7°E. JMA's binary HSD segments are decoded natively
(numpy + standard library), straight from NOAA's public buckets (the
`[himawari]` extra brings the bucket helpers); the
segments of a band assemble onto the `+proj=geos` grid, and a window
decodes only the segments it overlaps:

```python
from geocontracts import TimeRange

from geoproducts import himawari
from geoproducts.himawari import aws

segments: list[aws.Segment] = aws.list_segments(
    time=TimeRange.parse("2026-10-07T03:00", "2026-10-07T03:09"),
    band=13, segments=[5, 6],                                 # 10°N – 10°S strips
)                                                             # 2 files · ~3 MB each
reader: himawari.Reader = himawari.Reader(
    [aws.download(s, "data/ahi") for s in segments], calibration="brightness_temperature"
)                                                             # (1, 5500, 5500) · 2 km
bt: GeoArray = reader.read_from_bounds(
    (110.0, -5.0, 120.0, 5.0), crs_bounds="EPSG:4326"
)                                                             # (1, 546, 477) float32 K
mask: himawari.L2Reader = himawari.L2Reader(cmsk_path)        # (2, 5500, 5500) int8 NOAA cloud mask
```

<p align="center"><img src="../../docs/assets/figures/himawari-japan.jpg" alt="Himawari-9 Japan area: true colour, day cloud phase and the NOAA L2 cloud mask on one grid" width="100%"></p>

The same recipes and presets as GOES, on AHI band names: `himawari.recipes`
(true colour uses a hybrid green) and `himawari.presets` (`NDVI`,
`HYBRID_GREEN`, `MASK_CLOUDS`, `PARALLAX`).

## Carbon Mapper

```python
from geoarray import GeoArray
from geocontracts import BBox

from geoproducts import carbonmapper as cm

config: cm.CarbonMapperConfig = cm.CarbonMapperConfig.load()     # ~/.geoproducts/auth_carbonmapper.json or env
token: str = config.get_token() or config.refresh_access_token()

permian: BBox = BBox(lon_min=-104.5, lon_max=-103.5, lat_min=31.5, lat_max=32.5)
plumes: list[cm.CMRawPlume] = cm.list_plumes(token, bbox=permian, limit=50)
image: cm.CMPlumeImage = cm.CMPlumeImage.from_plume_id(plumes[0].plume_id, token=token)
cmf: GeoArray = image.tile_cmf(pad_px=64)                        # (1, h, w) — L2B retrieval around the plume

sources: list[cm.CMSource] = cm.list_sources(token, bbox=permian, sectors=["1B2"])
labels: GeoArray = cm.rasterize_sources_like(sources, cmf, buffer_m=150.0)  # (h, w) uint8 on cmf's grid
```

Credentials resolve from `~/.geoproducts/auth_carbonmapper.json`, or from
`CARBONMAPPER_TOKEN` / `CARBONMAPPER_EMAIL` + `CARBONMAPPER_PASSWORD`;
the file is written with owner-only permissions, and the token is only
ever sent to Carbon Mapper's API host. Without the `[carbonmapper]`
extra, `import geoproducts.carbonmapper` raises an `ImportError` naming
it.

## Archives: CMEMS, CDS, AEMET

An archive source turns a typed request into the service's own query and
opens the answer as an `xarray.Dataset`:

```python
import xarray as xr
from geocontracts import BBox, TimeRange

from geoproducts import CATALOG, cmems

source: cmems.CMEMSSource = cmems.CMEMSSource()                  # credentials from the environment or ~/.cmems
glorys: xr.Dataset = source.open(
    CATALOG["glorys12.daily"].dataset_id,                        # a short name; describe(name) says what it holds
    variables=["thetao", "so"],
    bbox=BBox(lon_min=-80, lon_max=-50, lat_min=30, lat_max=45),  # Gulf Stream
    time=TimeRange.parse("2020-01-01", "2020-01-31"),
)
```

`cds.CDSSource` reads ERA5 the same way, `aemet.AemetSource` the Spanish
weather stations, `gebco.GEBCOSource` the sea floor of a box, and
`local.LocalL2Source` methane L2 files already on disk.
These readers were the package `xrproducts` until it moved here.

## Next steps

- **Products docs:** [home](https://jejjohnson.github.io/geotoolz/index-5/) ·
  [adding a product reader](https://jejjohnson.github.io/geotoolz/product-readers/) ·
  [GOES-R ABI](https://jejjohnson.github.io/geotoolz/goes/) ·
  [Himawari AHI](https://jejjohnson.github.io/geotoolz/himawari/) ·
  [Carbon Mapper](https://jejjohnson.github.io/geotoolz/carbonmapper/) ·
  [archives](https://jejjohnson.github.io/geotoolz/archives/) ·
  [API reference](https://jejjohnson.github.io/geotoolz/reference/products/api/).
- **The whole stack:** the root [README](https://github.com/jejjohnson/geotoolz#readme)
  walks a Carbon Mapper + Sentinel-2 methane example through all four packages.

## License

MIT — see [LICENSE](../../LICENSE).
