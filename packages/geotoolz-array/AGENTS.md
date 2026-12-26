# geotoolz-array (`geoarray`) — agent rules

The georeferenced array every package of the stack will share. The root
[`AGENTS.md`](../../AGENTS.md) applies too; this file adds what is specific
to `geoarray`. It is the bottom of the workspace: it depends on numpy,
pyproj, affine, pipekit core (pure Python), pipekit-array and functax's
NumPy-only base only, and
never imports another workspace package or rasterio. georeader is imported by one module only, the `[georeader]`
adapter `_src/georeader.py`, and lazily (ruff's `TID251` rejects it
anywhere else).

## What lives here

- **`GeoArray`** (`_src/array.py`) — a frozen dataclass that *holds* a
  NumPy or JAX array (composition: JAX arrays cannot be subclassed) with
  its stored dims (ending in `y x`), coordinates, transform, CRS, fill
  value and attrs.
- **Coordinates** (`_src/coords.py`, public as `geoarray.coords`) —
  `SpectralAxis`, `VariableAxis`, `VerticalAxis`, `TimeAxis` and the grid
  coordinates; frozen and hashable by value, sliced with their dim.
- **The named-array adapter** (`_src/adapter.py`) — `GeoArrayAdapter`,
  registered with pipekit at import, so pipekit-array's dim-level
  functions and `KernelOp` run on carriers. geoarray re-exports those
  functions that compute nothing (`geoarray.isel is pipekit_array.isel`;
  the named reductions are geoops', GA-B6); never write a geoarray-local
  copy, add an adapter fast path instead.
- **`Grid`, `PixelWindow`** (`_src/grid.py`) — a pixel grid without data,
  and a rectangle of pixels (named apart from geopatcher's window
  *functions*, in rasterio's `Window` field order). functax owns the
  affine kernels (`functax.geometry`): `to_pixel` is its re-export and
  `Grid.window` calls its `window`; the slice maths of transforms
  (`shift_scale_transform`) lives here.
- **`FrozenAttrs`** (`_src/attrs.py`) — hashable metadata, and the
  per-band rules (`PER_BAND_KEYS`, `select_bands`, `concat_bands`) that
  keep every per-band key one entry per band.
- **Indexing and nodata** (`GeoArray.__getitem__`, `isel`, `squeeze`,
  `valid_mask`, in `_src/array.py`) — spatial slices move the transform
  through `shift_scale_transform`, the one place slice maths lives.
- **`to_geoswath`** (`_src/model.py`) — a cell-centred model field on a
  lat-lon grid as a `GeoSwath`. The field and the grid are duck-typed:
  geoarray never imports gridax.
- **`Scene`** (`_src/scene.py`) — one acquisition: a carrier, its angles on
  the same pixels and its provenance. Not a pytree (its id and time would
  recompile per scene) and not sensor-aware: units and bands are
  geocontracts' business.
- **Geometry functions** (`_src/geometry.py`) — `crop`, `read_window`,
  `write_window`, `pad`, `pixel_coords`, `footprint`, and the joins
  `combine` / `stack` / `concatenate` (`GridMismatchError`).
- **The backend dispatch** (`_src/backend.py`) — the one place that tells
  NumPy from JAX and imports JAX on demand.
- **`RasterSource`, `AsyncRasterSource`** (`_src/source.py`) — the
  protocols every lazy reader of the stack implements (grid, shape, dtype,
  fill, attrs; `read_window` / `load`, or `aread_window` / `aload`). A
  `GeoArray` is a `RasterSource`. geoarray ships no reader.
- **The georeader adapter** (`_src/georeader.py`, public as
  `geoarray.interop.georeader`) — `from_georeader` / `to_georeader` for
  carriers, `source_from_georeader` / `source_to_georeader` for lazy
  readers; the one module that imports georeader (lazily, `[georeader]`
  extra), mapping public attributes only.

The design is
[geostack's `docs/design/01_geoarray.md`](https://github.com/jejjohnson/geostack/blob/main/docs/design/01_geoarray.md);
its workstream letters (A type, B geometry, C interop) and gate IDs (GA1,
GB2, …) name the tests that enforce it.

## The membership test

```
geoarray: re-indexes and re-describes; computes no values of its own
  re-index     isel, sel, crop, read_window, write_window, pad
  join         stack, concatenate, concat        one grid
  carry        combine, map_over, GeoArray.map    one grid; your fn computes
  re-describe  dims, coords, pixel_coords, footprint, to_geoswath
  locate       to_pixel                           coordinates → pixels
  exceptions   valid_mask, astype                 documented below

geoops: computes
  new values   indices, radiometry, mask, normalize, …   same grid
  new grid     reproject, resample, warp, mosaic, rasterize
  at points    geom.interp_at, InterpAt                  H(x)
  reductions   compositing.reduce, argreduce             nodata left out
```

The test: if the output holds only input values, fills and coordinates,
it is geoarray. Otherwise it is geoops, unless it is one of the two
documented exceptions below. A new function that computes values goes to
geoops, or joins this list with its reason; never neither.

Two geoarray functions compute, each for a stated reason:

| Function | What it computes | Why it stays in geoarray |
|---|---|---|
| `GeoArray.valid_mask` | a bool per pixel: every band finite and not the fill (a reduction over bands) | it defines the nodata model: `fill_value` is a field of the carrier, and packages that may not import geoops (geoproducts, geopatcher) need it |
| `GeoArray.astype` | a cast to another dtype; float to int truncates | it changes the representation only and carries the fill; scaling and rounding are geoops' (`radiometry`, `normalize`) |

Two more used to live here and moved to geoops (geostack GA-B6): H(x),
which blends the four pixels around each point, is `geoops.geom.interp_at`
(and the `InterpAt` operator); the named reductions are
`geoops.compositing.reduce` / `argreduce`, which leave nodata out
(`pipekit_array.reduce` / `argreduce` reduce raw values).

Mosaic, CRS maths and reflective padding write new values, so they are
`geoops.geom`. `combine`, `map_over` and `GeoArray.map` align carriers
and run *your* function on their data: geoarray computes nothing itself.
`to_pixel`, `pixel_coords` and `footprint(crs=…)` compute coordinates,
not values. The nouns `sample` (an ML batch item) and `member` (an
ensemble draw) are kept for dim names, never function names.

## The pytree split

| Field | Pytree role | Changing it |
|---|---|---|
| `data` | leaf | never recompiles |
| `transform` (`(*batch, 6)` float64) | leaf | never recompiles; differentiable |
| `dims`, `coords`, `crs`, `fill_value`, `attrs` | static | recompiles |

- **Stored dims are the source of truth.** Never read a layout from
  `ndim`; code that builds a carrier passes `dims=` (library code that
  still has only the 0.2 layout passes `DIMS[-ndim:]` explicitly, so the
  `DeprecationWarning` reaches users only). The first `transform.ndim - 1`
  dims are batch dims.
- **A bare `jax.vmap` maps the leading dim only**: `_unflatten` matches the
  static dims to the leaves (`pipekit_array.named.vmapped_dims`). Map a
  named dim with `geoarray.map_over`.
- **Static fields must be hashable and compare equal when equal.** `attrs`
  go through `FrozenAttrs`; every NaN (fill or attr) is normalised to the
  one `math.nan` object, because `nan != nan` would otherwise make equal
  carriers recompile.
- **`_unflatten` never validates.** JAX unflattens with placeholder leaves
  while tracing; keep it a plain field assignment.
- **A JAX transform is float64**, so JAX carriers need `jax_enable_x64`
  (`X64Error` otherwise). Never round a transform to float32 silently.
- **Under a trace, host-side reads raise `GeoArrayTraceError`** (`grid`,
  `to_numpy`), naming the alternative. Never let JAX's generic
  `TracerArrayConversionError` reach the user from geoarray code.
- **Grid checks never skip under a trace.** Traced transforms are compared
  at run time by a `jax.debug.callback` that raises `GridMismatchError`
  (JAX re-raises it as `JaxRuntimeError`). Not `equinox.error_if` on the
  data: XLA prunes that check when nothing needs those values, as in
  `grad` with respect to another carrier (#541).

## Conventions

- **Positionally, a 4-D carrier never loses its band axis alone**: an
  integer band index (`g[:, k]`) or a squeeze that would turn
  `(time, band, y, x)` into `(time, y, x)` raises, because 0.2 code (the
  geoops kernels, `axis=-3`) reads `(T, H, W)` as `(C, H, W)`. By name
  (`isel`, `sel`) the stored dims say what is left, so it is allowed.
- **NumPy joins JAX (C1, pipekit#253).** In the joins and `write_window`
  a NumPy carrier next to a JAX one moves to JAX (`_promote` in
  `_src/geometry.py`), and `__array__` copies JAX data to the host. Both are
  silent, and both call `pipekit_ops.report_move`, so that
  `pipekit_ops.guard` reports them. Under a trace a NumPy carrier is a
  constant of the traced function, and `__array__` raises
  `GeoArrayTraceError`.
- JAX is optional. Import it through `_src/backend.py` (`import_jax`,
  `is_jax_array`) and `pipekit_ops.is_traced`; a NumPy-only install never loads it.
  Importing geoarray never imports JAX, even when it is installed (gate
  G4, #528): the pytrees are registered by `pipekit_ops.on_import("jax", …)`
  the moment anything imports JAX. Never add an import-time `import jax`.
- Transforms are (a, b, c, d, e, f), the `affine.Affine` / rasterio order,
  never GDAL's (c, a, b, f, d, e).
- georeader is LGPL-3.0 and geotoolz is MIT: write geoarray from the
  behaviour and its tests, never by copying georeader code. georeader may
  appear in tests as an oracle and behind an optional extra.

## Tests

- Run from this directory: `uv run pytest tests/test_array.py -v`.
- JAX tests use the `x64` fixture in `conftest.py`, which turns 64-bit JAX
  on for the test and restores the previous setting.
- The all-extras CI run fails on any skip, so a test that needs an extra
  uses `pytest.importorskip` and the extra is in the root dev group.
