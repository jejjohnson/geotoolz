<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geotoolz/main/docs/assets/packages/geotoolz-array/logo-dark.svg">
    <img alt="geoarray" src="https://raw.githubusercontent.com/jejjohnson/geotoolz/main/docs/assets/packages/geotoolz-array/logo-light.svg" width="333">
  </picture>
</p>

# geotoolz-array

One georeferenced array for the geotoolz stack (import name `geoarray`): a
`GeoArray` holds a NumPy or a JAX array with its affine transform, CRS,
fill value and metadata, and knows which pixel sits where.

A raster is an array plus where its pixels are. georeader's `GeoTensor`
keeps the two together by subclassing `np.ndarray`, which JAX arrays cannot
do: the first `jnp` call drops the georeferencing. `GeoArray` *holds* its
array instead, so the same carrier works on both backends. It is a JAX
pytree whose leaves are the data and a float64 transform, so `jit` reuses
compiled code across scenes and `grad` reaches the georeferencing.

<p align="center"><img src="../../docs/assets/diagrams/geoarray-carrier.png" alt="A GeoArray: the data (..., H, W) and the (6,) float64 transform are pytree leaves, traced by jit, grad and vmap; the dims, coordinates, CRS, fill value and attrs are static and part of the compile cache key; the Grid is the transform, CRS and (H, W) without data, and a PixelWindow is a rectangle of pixels on it" width="100%"></p>

<p align="center"><img src="../../docs/assets/diagrams/geoarray-verbs.png" alt="What geoarray does and what geoops does: geoarray re-indexes (isel, sel, crop, read_window, pad), joins (stack, concatenate, concat), carries your function (combine, map_over, map), re-describes (dims, coords, grid, pixel_coords, footprint) and locates pixels (to_pixel); its two documented exceptions, valid_mask and astype, compute; geoops computes new values on the same grid, new grids, values at points (interp_at, InterpAt) and nodata-aware reductions (reduce, argreduce)" width="100%"></p>

## Install

```bash
pip install geotoolz-array              # NumPy carriers, Grid, PixelWindow
pip install 'geotoolz-array[jax]'       # + JAX carriers and the pytree
pip install 'geotoolz-array[vector]'    # + footprint as a shapely polygon
pip install 'geotoolz-array[georeader]' # + GeoTensor <-> GeoArray
pip install 'geotoolz-array[xarray]'    # + to_xarray / from_xarray (CF spatial_ref)
```

| Extra | Pulls in | Needed for |
|---|---|---|
| *(base)* | numpy, pyproj, affine, pipekit, pipekit-array | `GeoArray`, `GeoSwath`, `GeoPoints` on NumPy data, `geoarray.coords`, `geoarray.types`, the dim-level functions, `Grid`, `PixelWindow`, `FrozenAttrs` |
| `[jax]` | jax | JAX data, `GeoArray.to_jax`, `jit` / `grad` / `vmap` over carriers |
| `[vector]` | shapely | `footprint` |
| `[georeader]` | georeader-spaceml | `geoarray.interop.georeader` (`from_georeader`, `to_georeader`) |
| `[xarray]` | xarray | `to_xarray` / `from_xarray`, `to_dataset`, `to_datatree`; readable types on `DataArray`s |

A JAX carrier keeps its transform in float64, so it needs
`jax.config.update("jax_enable_x64", True)`; the data keeps its own dtype.

## Quickstart

Wrap a Sentinel-2 chip in UTM 13N, read its grid, then move it to JAX and
jit a function of it.

```python
import jax
import numpy as np

from geoarray import GeoArray, Grid
from geoarray.coords import SpectralAxis

jax.config.update("jax_enable_x64", True)

# Shapes: C = 2 bands (B11, B12), H × W = 600 × 600 pixels of 20 m
chip: GeoArray = GeoArray(
    np.zeros((2, 600, 600), dtype=np.float32),  # (C, H, W) float32
    (20.0, 0.0, 600000.0, 0.0, -20.0, 3550000.0),  # (a, b, c, d, e, f)
    "EPSG:32613",
    fill_value=np.nan,
    dims=("band", "y", "x"),
    coords=(SpectralAxis(names=("B11", "B12"), wavelength_nm=(1610.0, 2190.0)),),
)
b12: GeoArray = chip.sel(band="B12")  # (H, W) float32: dims y x
grid: Grid = chip.grid  # transform, CRS, (600, 600)
grid.bounds  # (600000.0, 3538000.0, 612000.0, 3550000.0)

on_device: GeoArray = chip.to_jax()  # (C, H, W) float32 · transform float64
total = jax.jit(lambda g: g.data.sum())(on_device)  # () float32
```

Slice it, cut a window by map bounds, and crop patches inside `vmap`:
each result carries the transform of the pixels it holds.

```python
import jax
import jax.numpy as jnp
import numpy as np

from geoarray import GeoArray, PixelWindow, crop, read_window

jax.config.update("jax_enable_x64", True)

# Shapes: C = 2 bands, H × W = 600 × 600 pixels of 20 m
scene: GeoArray = GeoArray(
    np.zeros((2, 600, 600), dtype=np.float32),  # (C, H, W) float32
    (20.0, 0.0, 600000.0, 0.0, -20.0, 3550000.0),  # (a, b, c, d, e, f)
    "EPSG:32613",
    fill_value=np.nan,
    dims=("band", "y", "x"),
).to_jax()

sub: GeoArray = scene[..., 100:356, 200:456]  # (C, 256, 256): the origin moves
window: PixelWindow = scene.grid.window((604000.0, 3542880.0, 609120.0, 3548000.0))
same: GeoArray = read_window(scene, window)  # the same pixels as sub

offsets = jnp.array([[0, 0], [256, 256], [344, 344]])  # (N, 2) int
patches: GeoArray = jax.jit(jax.vmap(lambda o: crop(scene, o, (256, 256))))(offsets)
patches.batch_shape  # (3,): (N, C, 256, 256) data, one (6,) transform per patch
valid = scene.valid_mask()  # (H, W) bool: every band finite and not the fill
```

## Backends and georeader

NumPy and JAX carriers mix eagerly, as NumPy and `jnp` arrays do. Inside
`jit`, `grad` or `vmap` the data are tracers, and NumPy code on them raises
`GeoArrayTraceError` instead of JAX's generic error.

| Call | NumPy carrier | JAX carrier |
|---|---|---|
| `np.asarray(g)` | the data, no copy | a host copy; raises under a trace; `pipekit_ops.guard` reports it |
| `combine`, `stack`, `concatenate`, `write_window` with mixed inputs | — | NumPy inputs move to JAX (needs x64) |
| `from_georeader(gt)` / `to_georeader(g)` | `GeoTensor` ↔ `GeoArray`, sharing memory | `to_georeader` needs `g.to_numpy()` first |

```python
import numpy as np
from affine import Affine
from georeader.geotensor import GeoTensor

from geoarray import GeoArray
from geoarray.interop.georeader import from_georeader, to_georeader

gt: GeoTensor = GeoTensor(
    np.zeros((2, 600, 600), dtype=np.float32),  # (C, H, W) float32
    Affine(20.0, 0.0, 600000.0, 0.0, -20.0, 3550000.0),
    "EPSG:32613",
    fill_value_default=np.nan,
)
g: GeoArray = from_georeader(gt)  # (C, H, W) float32, the same memory
back: GeoTensor = to_georeader(g[..., :256, :256])  # (C, 256, 256), origin kept
```

## What's inside

| Name | Purpose |
|---|---|
| `GeoArray` | The grid carrier: data, stored dims, coordinates, transform, CRS, fill value, attrs; `sel` / `isel` by name, `grid`, `with_data`, `to_jax`, `to_numpy` |
| `GeoSwath`, `GeoPoints` | Swaths in sensor geometry (lat/lon leaves) and point sets (xy, z, time, valid); `pad_points`; `to_geoswath` for a model field on a lat-lon grid |
| `Scene` | One acquisition: a grid or swath, its per-pixel sun and view angles (`VIEWING_ANGLES`), and its id, time, sensor and snapshot |
| `geoarray.coords` | `SpectralAxis`, `VariableAxis`, `VerticalAxis`, `TimeAxis` and the grid coordinates |
| `geoarray.types` | Readable names (`GeoImage`, `GeoMapSeries`, `GeoTracks`, …) any carrier can match; `check_dims` |
| Dim-level functions | `isel`, `sel`, `transpose`, `take_along`, `map_over`, `concat`, `combine`: pipekit-array's, on every named carrier (named reductions: `geoops.compositing.reduce` / `argreduce`) |
| `to_pixel` | Map coordinates to fractional pixels, functax's kernel re-exported (H(x) itself is `geoops.geom.interp_at`) |
| `to_xarray`, `from_xarray`, `to_dataset`, `to_datatree` | Lossless xarray converters with a CF `spatial_ref` (`[xarray]`) |
| `Grid` | A pixel grid with no data; hashable, with `bounds`, `res`, `shift`, `crop`, `from_bounds`, `isclose`, `get_config` |
| `PixelWindow` | A rectangle of pixels, rasterio's `Window` without rasterio; `Grid.window` / `Grid.bounds_of` convert to and from map bounds |
| Indexing | `g[...]` and `g.isel(...)`: spatial slices move the transform, band indices select the per-band attrs; `squeeze`, `expand_dims`, `map`, `shift_origin` |
| `crop`, `read_window`, `write_window`, `pad` | Cut, read (padding with fill past the edges), write and pad pixels; `crop` takes traced offsets |
| `GeoArray.valid_mask`, `pixel_coords`, `footprint` | Which pixels hold data; each pixel's map coordinates; the outline as a shapely polygon (`[vector]`) |
| `stack`, `concatenate` | Join carriers on one grid (`GridMismatchError` otherwise) |
| `FrozenAttrs` | The immutable, hashable metadata mapping; `PER_BAND_KEYS` |
| `RasterSource`, `AsyncRasterSource` | What a lazy reader provides: its grid, and reads that return a `GeoArray` (`read_window`, `load`); a `GeoArray` is one too |
| `from_georeader`, `to_georeader` | bridge to georeader's `GeoTensor`, zero-copy, and (`source_from_georeader` / `source_to_georeader`) its lazy readers (`[georeader]`) |
| `as_transform`, `as_crs` | Coerce an `affine.Affine`, six numbers, an EPSG code or WKT |

The design, its decisions and its roadmap are in
[geoarray: one NumPy/JAX carrier for geotoolz](https://github.com/jejjohnson/geostack/blob/main/docs/design/01_geoarray.md).
