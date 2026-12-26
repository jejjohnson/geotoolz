"""`geoarray` — one georeferenced array for the geotoolz stack.

A `GeoArray` holds a NumPy or a JAX array with its affine transform, CRS,
fill value and hashable attrs. It is a JAX pytree whose leaves are the data
and a float64 transform, so ``jit`` reuses compiled code across scenes and
``grad`` reaches the georeferencing.

- `GeoArray` — the carrier: stored dims ending in ``("y", "x")``
  (``GeoArray(..., dims="band y x")``; read from the rank with a
  ``DeprecationWarning`` when omitted), coordinates per dim
  (`geoarray.coords`), `GeoArray.grid`, `GeoArray.sel` / `GeoArray.isel` by
  name, `GeoArray.to_jax` / `GeoArray.to_numpy`, `GeoArray.with_data` to
  rewrap a result, `GeoArray.from_coords`.
- The dim-level functions, shared with every named carrier (they are
  pipekit-array's: ``geoarray.isel is pipekit_array.isel``): `isel`,
  `sel`, `transpose`, `take_along`, `map_over`, `concat`, `combine`. The
  named reductions compute, so they are geoops': nodata-aware
  `geoops.compositing.reduce` / `argreduce` (GA-B6), or
  `pipekit_array.reduce` / `argreduce` as they are. geoarray's
  `GeoArrayAdapter` is registered with pipekit at import, so they, and
  pipekit-array's ``KernelOp``, run on carriers; a result that consumed
  ``y`` or ``x`` is a ``pipekit_array.DimArray`` (`to_dimarray`).
- `GeoSwath` (per-pixel lat/lon on ``row col``) and `GeoPoints` (xy, and
  optional z, time and valid on ``obs``): the carriers whose georeference
  is not an affine grid; `pad_points` pads a point set to a fixed N, and
  `to_geoswath` puts a cell-centred model field (a ``gridax.CField``) on its
  grid's lat/lon.
- `Scene` — one acquisition: a `GeoArray` or `GeoSwath`, its per-pixel sun
  and view angles (`VIEWING_ANGLES`) on the same pixels, and its id, time,
  sensor and snapshot.
- `Grid` — a pixel grid with no data: transform, CRS and ``(H, W)``;
  hashable, so it can be a warp target or static config.
- `PixelWindow` — a rectangle of pixels (``col_off``, ``row_off``,
  ``width``, ``height``): rasterio's ``Window`` without rasterio.
- `FrozenAttrs` — the immutable, hashable metadata mapping;
  `PER_BAND_KEYS` names the keys that hold one entry per band.
- Geometry: operations that read only the georeference, in three families
  (anything that writes a new grid — warp, resample, reproject — is
  geoops):

  - **re-index** — `GeoArray.__getitem__` / `GeoArray.isel` (slices move
    the transform), `crop` (traced offsets), `pad`, `read_window` /
    `write_window`, and the joins `combine`, `stack` / `concat`
    (`concatenate`, by position);
  - **re-describe** — coordinates and dims, `pixel_coords`,
    `GeoArray.valid_mask`, `GeoArray.map`, `footprint` (``[vector]``);
  - **read at** — `to_pixel` (map coordinates → fractional pixel centres).
    Reading a grid at `GeoPoints`, H(x), blends pixels, so it is geoops':
    `geoops.geom.interp_at` (GA-B6).
- `RasterSource` / `AsyncRasterSource` — what a lazy reader provides:
  its `Grid`, shape, dtype, fill and attrs, and reads that return a
  `GeoArray` (``read_window``, ``load``). A `GeoArray` is one too.
- `as_transform` / `as_crs` — coerce an ``affine.Affine``, six numbers, an
  EPSG code or WKT; `crs_label` / `res_label` show a CRS and a pixel size
  to people (``"EPSG:32613"``, ``"20 m"``), as pipekit's display does.
- Backends (C1): NumPy and JAX carriers mix eagerly. ``np.asarray(g)``
  copies JAX data to the host (and raises `GeoArrayTraceError` under a
  trace); in joins and writes NumPy inputs join JAX ones. Both are silent
  unless `pipekit_ops.guard` is on.
- `geoarray.coords` — the standard coordinates of named dims:
  `SpectralAxis`, `VariableAxis`, `VerticalAxis` / `Vertical`, `TimeAxis`,
  and the grids `PixelGrid`, `SwathGrid`, `CurvilinearGrid`, `PointAxis`.
- `geoarray.types` — readable names for the common shapes (`GeoImage`,
  `GeoMapSeries`, `GeoTracks`, …): a dims pattern and a geometry kind any
  carrier can match; `check_dims` checks them at the call, and
  ``GeoArray["band y x"]`` annotates a pattern inline.
- `to_dataset` / `to_datatree` (and ``from_*``) — several carriers on one
  grid, or several grids, as xarray (``[xarray]``, loaded on first use);
  ``GeoArray.to_xarray()`` / ``GeoArray.from_xarray()`` for one.
- `geoarray.interop.georeader` — ``from_georeader`` / ``to_georeader``,
  zero-copy bridges to georeader's ``GeoTensor``, and
  ``source_from_georeader`` / ``source_to_georeader`` for its lazy readers
  (``[georeader]``).
- Errors: `GeoArrayError` and its subclasses `X64Error`,
  `GeoArrayTraceError`, `GridMismatchError` and `LabelError`.

JAX is optional (``geotoolz-array[jax]``); without it, geoarray never
imports JAX.
"""

from __future__ import annotations

from pipekit_array import (
    combine,
    concat,
    isel,
    map_over,
    sel,
    stack_items,
    take_along,
    transpose,
)

from geoarray._src.adapter import (
    GeoArrayAdapter,
    GeoPointsAdapter,
    GeoSwathAdapter,
    to_dimarray,
)
from geoarray._src.array import DIMS, SPATIAL_DIMS, GeoArray
from geoarray._src.attrs import PER_BAND_KEYS, FrozenAttrs
from geoarray._src.carriers import GeoPoints, GeoSwath, pad_points
from geoarray._src.errors import (
    GeoArrayError,
    GeoArrayTraceError,
    GridMismatchError,
    LabelError,
    X64Error,
)
from geoarray._src.geometry import (
    concatenate,
    crop,
    footprint,
    pad,
    pixel_coords,
    read_window,
    stack,
    write_window,
)
from geoarray._src.grid import (
    Grid,
    PixelWindow,
    as_crs,
    as_transform,
    crs_label,
    res_label,
)
from geoarray._src.model import to_geoswath
from geoarray._src.sampling import to_pixel
from geoarray._src.scene import VIEWING_ANGLES, Scene
from geoarray._src.source import AsyncRasterSource, RasterSource


__version__ = "0.6.2"  # x-release-please-version

#: names that live in the [xarray] extra, loaded on first use
_XARRAY_NAMES = ("from_dataset", "from_datatree", "to_dataset", "to_datatree")


def __getattr__(name: str) -> object:
    if name in _XARRAY_NAMES:
        from geoarray._src.backend import xarray_module

        return getattr(xarray_module(), name)
    raise AttributeError(f"module 'geoarray' has no attribute {name!r}")


__all__ = [
    "DIMS",
    "PER_BAND_KEYS",
    "SPATIAL_DIMS",
    "VIEWING_ANGLES",
    "AsyncRasterSource",
    "FrozenAttrs",
    "GeoArray",
    "GeoArrayAdapter",
    "GeoArrayError",
    "GeoArrayTraceError",
    "GeoPoints",
    "GeoPointsAdapter",
    "GeoSwath",
    "GeoSwathAdapter",
    "Grid",
    "GridMismatchError",
    "LabelError",
    "PixelWindow",
    "RasterSource",
    "Scene",
    "X64Error",
    "__version__",
    "as_crs",
    "as_transform",
    "combine",
    "concat",
    "concatenate",
    "crop",
    "crs_label",
    "footprint",
    "isel",
    "map_over",
    "pad",
    "pad_points",
    "pixel_coords",
    "read_window",
    "res_label",
    "sel",
    "stack",
    "stack_items",
    "take_along",
    "to_dimarray",
    "to_geoswath",
    "to_pixel",
    "transpose",
    "write_window",
]
