# Concepts

Every product is read the same way. A reader is a `geoarray.RasterSource`
whose reads return a `geoarray.GeoArray`, `stack` puts readers on one grid, and recipes and presets turn bands into
pictures and masks. The sensor pages build on these three ideas.

## The ProductReader contract

A reader is a `geoproducts.ProductReader`, which is a
`geoarray.RasterSource`. It answers metadata without reading pixels, and
decodes only the window you ask for.

| Part | What it gives you |
|---|---|
| `grid` (`crs`, `transform`, `res`, `bounds`), `shape`, `dtype` | the grid, known at construction (`grid` is a hashable `geoarray.Grid`) |
| `bands`, `dims`, `coords`, `fill_value`, `attrs` | band names; the reads' dims (`("band", "y", "x")`) and their `SpectralAxis` (band names and centre wavelengths, so `read.coord("band").names == reader.bands`); the nodata value; the 0.2 `attrs["band_names"]`, kept for one release |
| `read_window(PixelWindow)`, `load()` | a `GeoArray`; with `boundless=True` (the default) windows past the grid are padded with the fill |
| `read_from_bounds`, `read_from_center_coords` | a `GeoArray` for map coordinates (in any CRS, `crs_bounds=`), windows placed exactly as georeader places them |
| `contract` | what the reads hold ([below](#what-a-product-holds)) |
| `read_scene(window=None)` | the same read as a `geoarray.Scene`, with the file's name, its UTC time and the sensor |
| `track` | `"A"` for a clean affine grid; `"B"` for irregular per-pixel geolocation |

Every product reader shipped today is Track A: GOES and Himawari recover
the geostationary fixed grid, Carbon Mapper rasters are GeoTIFFs. The
Track B shape, sensor geometry with a latitude / longitude per pixel, is
`toy_sensor.SwathReader`, whose reads are a `geoarray.GeoSwath`
(`("band", "row", "col")`). Because a
reader is a `RasterSource`, the patcher and geotoolz's `io` operators
accept it as it is, and a loaded `GeoArray` is a `RasterSource` too. A
georeader `GeoTensor` / `GeoData` is refused with a `TypeError` naming
`geoarray.interop.georeader.from_georeader` / `source_from_georeader`,
which convert it.

```python
import numpy as np
from affine import Affine
from geoarray import GeoArray, PixelWindow, RasterSource

from geoproducts import ProductReader, toy_sensor

reader: ProductReader = toy_sensor.Reader(
    "scene",
    data=np.random.default_rng(0).random((4, 256, 256), dtype=np.float32),
    transform=Affine(0.001, 0.0, 10.0, 0.0, -0.001, 45.0),
)                                                        # (4, 256, 256) float32 · EPSG:4326
assert isinstance(reader, RasterSource)
track: str = reader.track                                # 'A'
tile: GeoArray = reader.read_window(
    PixelWindow(col_off=0, row_off=0, width=100, height=100)
)                                                        # (4, 100, 100) float32
box: GeoArray = reader.read_from_bounds((10.0, 44.9, 10.1, 45.0))  # (4, 100, 100) float32
assert box.grid == tile.grid                             # the same pixels, by bounds
```

How to write one — the layout, the toolkit and the tests — is in
[Add a product reader](product-readers.md).

## What a product holds

Every product states what it returns as a `geoproducts.ProductContract`: one
`geocontracts.Contract` for each quantity (its level, units, shape and required
metadata) and the provider's own name for the level.

```
provider's file ───► reader ───► what comes out ───► operator
"L3" along-track     .contract   L2 · sla · collection
sea level                        provider_level = "L3"
```

The level says what the data holds, so it can differ from the provider's
label. Copernicus Marine sells along-track sea level as L3, and it is one value
per measurement, so L2; the gridded map made from it is L4. The label is kept
as `provider_level`, since that is what you search the provider's site for.

| Where a product comes from | Where its contract is |
|---|---|
| a reader object (`goes.Reader`, `himawari.Reader`) | `reader.contract`, which follows the calibration you chose |
| an archive dataset (ERA5, DUACS) | `geoproducts.describe("era5.single_levels").contract` |
| a function, or a Carbon Mapper raster | `CONTRACTS` of its subpackage: `emit.CONTRACTS["read_l1b"]` |

`check` compares data with it:

```python
import numpy as np

from geoproducts import describe, toy_sensor

reader = toy_sensor.Reader("scene", data=np.ones((4, 8, 8), dtype="float32"))
report = reader.contract.check(reader.load())
assert report.errors() == []

wind = [c for c in describe("era5.single_levels").contract.contracts][2]
(wind.level, wind.variable.name, wind.shape)  # ('L4', 'u10', 'field')
```

ERA5 files spell `m s-1` as `m s**-1`; `CDSSource.open` writes the canonical
spelling. `CMEMSSource.open` returns the file as it is, and some of its files
use other units than the contract (GLORYS temperature is in °C, not K), so run
`check` before you mix sources.

## One grid: `stack`

`geoproducts.stack(readers)` puts several readers' bands on the grid of
one reference reader (the first, or `like=`). It reads every other reader
only where it overlaps that grid and warps it there (georeader is the
engine). Any `RasterSource` stacks: a reader, a `geocloud.cog.CogSource`,
a loaded `GeoArray`.

- **Finer float grids** are averaged; **coarser** ones interpolated
  bilinearly.
- **Integer readers** (masks, classes) are resampled with `mode` /
  `nearest` and stay integer when every reader is integer.
- **Mixed** integer and float stacks decode integer fills to `NaN`.

```python
import numpy as np
from affine import Affine
from geoarray import GeoArray

import geoproducts
from geoproducts import toy_sensor

rng: np.random.Generator = np.random.default_rng(0)
fine: toy_sensor.Reader = toy_sensor.Reader(
    "fine", data=rng.random((4, 256, 256), dtype=np.float32),
    transform=Affine(0.001, 0.0, 10.0, 0.0, -0.001, 45.0),
)                                                        # (4, 256, 256) float32
coarse: toy_sensor.Reader = toy_sensor.Reader(
    "coarse", data=rng.random((4, 128, 128), dtype=np.float32),
    transform=Affine(0.002, 0.0, 10.0, 0.0, -0.002, 45.0),
)                                                        # (4, 128, 128) float32

scene: GeoArray = geoproducts.stack([fine, coarse])      # (4 + 4, 256, 256) float32 on fine's grid
```

Pass `bounds=` (with `crs_bounds=`) to read only an area of the
reference grid. The result names every band, in reader order.

## Recipes and presets

A **recipe** is data: three band expressions, each stretched between
fixed bounds and gamma-corrected. Recipes live in `<sensor>.recipes`,
follow the published quick guides, and need no extra.

A **preset** is data too: a read-only mapping of keyword arguments for one
named geotoolz operator, with the sensor's band names filled in.
`goes.presets.NDVI` is `{"red": "C02", "nir": "C03"}`, for
`gz.indices.NDVI`. `geoproducts` never imports the operators, so you build
them: `gz.indices.NDVI(**goes.presets.NDVI)`, or
`gz.viz.RGBRecipe(**recipe.kwargs)` for a recipe. Merge to change one
setting.

```python
import numpy as np
from affine import Affine
from geoarray import GeoArray
from pipekit_ops import Operator

import geoops as gz
from geoproducts import goes

spec: goes.recipes.Recipe = goes.recipes.TRUE_COLOR      # red C02 · synthetic green · blue C01
needs: tuple[str, ...] = spec.channels                   # ('C01', 'C02', 'C03')

scene: GeoArray = GeoArray(
    np.random.default_rng(0).random((3, 64, 64), dtype=np.float32),
    Affine(0.02, 0.0, -100.0, 0.0, -0.02, 40.0), "EPSG:4326",
    fill_value=np.nan, attrs={"band_names": ("C01", "C02", "C03")},
)                                                        # (3, 64, 64) float32 reflectance
true_color: Operator = gz.viz.RGBRecipe(**spec.kwargs)
rgb: GeoArray = true_color(scene)                        # (3, 64, 64) float32 → (3, 64, 64) float32 in [0, 1]
ndvi: GeoArray = gz.indices.NDVI(**goes.presets.NDVI)(scene)          # (3, 64, 64) → (64, 64) float32
linear: Operator = gz.viz.RGBRecipe(**{**spec.kwargs, "gamma": (1.0, 1.0, 1.0)})   # one setting changed
```

Presets resolve bands by name. They work on any stack with the right
`band_names`: L1b reads, L2 imagery, or a `stack` of both. An operator that is genuinely new belongs in a geotoolz
family; a preset only holds settings.
