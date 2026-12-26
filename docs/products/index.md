# geotoolz-products

> **Every Earth-observation product, read into the carrier its geometry needs.**
> A scene is a lazy `geoarray.RasterSource` read into a `GeoArray`, a swath is
> a `GeoSwath`, and an archive's cubes and station series are an
> `xarray.Dataset` — imported as `geoproducts`.

## Where it comes from

Every mission ships its own format, band names and calibration tables.
Provider APIs add their own authentication and catalogue quirks. When
that churn leaks into analysis code, each notebook carries its own copy of
the decoder, and a format change breaks all of them.

`geoproducts` keeps the churn in one place: one namespace per product,
each with a reader that hides its format. The reader of a scene is a
`ProductReader` — a `geoarray.RasterSource` with a lazy windowed read,
named bands and calibrated values, whose reads return a `GeoArray`. The
package never depends on the operator library: readers release on their
own schedule, and their output drops straight into the operators and the
patcher. georeader is only the engine inside (map-coordinate windows,
reprojection); no `GeoTensor` crosses the public API.

The archive services (Copernicus Marine, the Climate Data Store, AEMET) and
[methane L2 files on disk](local-methane.md) are a `DataSource` each: a typed
request goes in, an `xarray.Dataset` comes out. See
[Archive services](archives.md).

![geoproducts: one namespace per product (Reader, bucket or API helpers, BANDS, recipes, presets), built on a shared toolkit and the ProductReader contract, produces GeoArrays for geoops operators and geopatcher fields](../assets/diagrams/products-architecture.png)

## Install

```bash
pip install geotoolz-products                    # readers (geoarray; georeader as the engine)
pip install 'geotoolz-products[goes]'            # GOES-R ABI reader + goes.aws
pip install 'geotoolz-products[himawari]'        # Himawari L2 products + himawari.aws
pip install 'geotoolz-products[carbonmapper]'    # Carbon Mapper plume catalogue + STAC
pip install 'geotoolz-products[emit]'            # EMIT L1B radiance swath
pip install 'geotoolz-products[cmems,cds,aemet]' # the archive services, one extra each
pip install 'geotoolz-products[local]'           # methane L2 files on disk
```

| Extra | Pulls in | Needed for |
|---|---|---|
| *(base)* | geotoolz-array, geotoolz-contracts, georeader, numpy, pandas, rasterio | `ProductReader`, `stack`, `toy_sensor`, `himawari.Reader` (HSD), every sensor's `recipes` and `presets` (settings for geoops operators, as data) |
| `[goes]` | geotoolz-cloud with h5py | `goes.Reader`, `goes.L2Reader` (local or `s3://`, ranged reads) and the `goes.aws` bucket helpers |
| `[himawari]` | geotoolz-cloud with h5py | `himawari.L2Reader` and the `himawari.aws` bucket helpers |
| `[carbonmapper]` | requests, pydantic, shapely, geopandas, pandas | `geoproducts.carbonmapper` |
| `[emit]` | geotoolz-cloud with h5py, xarray, dask | `emit.read_l1b`, `emit.open_l1b` |
| `[cmems]`, `[cds]`, `[cds-insitu]`, `[grib]`, `[aemet]`, `[local]` | the service's client and xarray | [the archive services](archives.md#extras) |

## Quickstart

`toy_sensor` is the in-memory reference reader. It exercises the whole
`ProductReader` contract and runs offline.

```python
import numpy as np
from geoarray import GeoArray, PixelWindow

from geoproducts import ProductReader, toy_sensor

data: np.ndarray = np.random.default_rng(0).random((4, 256, 256), dtype=np.float32)  # (4, 256, 256) float32
reader: ProductReader = toy_sensor.Reader("scene", data=data)    # lazy · EPSG:4326

window = PixelWindow(col_off=0, row_off=0, width=64, height=64)
chip: GeoArray = reader.read_window(window)                      # (4, 64, 64) float32
names: tuple[str, ...] = chip.attrs["band_names"]                # ('blue', 'green', 'red', 'nir')
scene: GeoArray = reader.load()                                  # (4, 256, 256) float32
```

Because `chip` names its bands, geotoolz operators resolve them by name:
`gz.NDVI(nir="nir", red="red")(chip)` gives `(64, 64) float32`. Because
`reader` is a `geoarray.RasterSource`, geopatcher tiles it window by
window without loading the scene.

## Sensors

| Sensor | Products | Extra | Data source |
|---|---|---|---|
| [GOES-R ABI](goes.md) (GOES-16 … 19) | L1b radiances, every L2 product, RGB recipes | `[goes]` | NOAA `noaa-goes16` … `noaa-goes19` (public S3) |
| [Himawari AHI](himawari.md) (Himawari-8 / 9) | L1b HSD segments, NOAA L2 cloud products, RGB recipes | none (HSD) · `[himawari]` (L2, buckets) | NOAA `noaa-himawari8` / `noaa-himawari9` (public S3) |
| [Carbon Mapper](carbonmapper.md) | plume and source catalogue, L3A plume and L2B scene rasters | `[carbonmapper]` | Carbon Mapper REST + STAC API (account) |
| [EMIT](emit.md) | L1B radiance as a swath in sensor geometry, with its GLT and angles | `[emit]` | local L1B RAD, LOC and OBS granules |
| `toy_sensor` | in-memory reference reader | none | — |

## What's inside

| Namespace | Use it to… | Guide |
|---|---|---|
| `geoproducts.ProductReader` | build a reader: a `geoarray.RasterSource` | [Concepts](concepts.md#the-productreader-contract) |
| `geoproducts.ProductContract` | read what a product holds: level, quantity, units, shape | [Concepts](concepts.md#what-a-product-holds) |
| `geoproducts.stack` | put several readers' bands on one grid | [Concepts](concepts.md#one-grid-stack) |
| `geoproducts.goes` | read GOES-R ABI L1b and L2, find files on NOAA's buckets | [GOES-R ABI](goes.md) |
| `geoproducts.himawari` | read Himawari AHI HSD segments and L2 cloud products | [Himawari AHI](himawari.md) |
| `geoproducts.carbonmapper` | query Carbon Mapper plumes and sources, read their rasters | [Carbon Mapper](carbonmapper.md) |
| `geoproducts.toy_sensor` | see the contract in the smallest reader | [Add a product reader](product-readers.md) |

## Next steps

- [Concepts](concepts.md) — the `ProductReader` contract, `stack`, recipes and presets.
- Sensors: [GOES-R ABI](goes.md) · [Himawari AHI](himawari.md) · [Carbon Mapper](carbonmapper.md).
- [Add a product reader](product-readers.md) — the subpackage layout and the shared toolkit.
- Tutorials: [GOES-19 mesoscale](notebooks/goes_mesoscale.ipynb) · [Himawari over Japan](notebooks/himawari_japan.ipynb) · [Gulf Stream bathymetry](notebooks/gebco_gulf_stream.ipynb).
- [API reference](https://jejjohnson.github.io/geotoolz/reference/products/api/).
- The whole stack: [How the packages interlock](../geostack.md).
