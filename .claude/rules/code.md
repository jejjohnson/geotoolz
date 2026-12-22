---
paths:
  - "packages/*/src/**"
  - "scripts/**"
---

# Code

## Reuse before you write

| You need… | Use |
|---|---|
| An obstore client / byte-range read on `s3://` `gs://` `az://` `https://` | `geocloud.store` (`get_obstore`, `get_range_bytes`) — building obstore stores elsewhere fails lint (`TID251`) |
| Credentials for a bucket / container / host (anonymous, SAS, keys, a TOML file), the GDAL options for them, masking secrets in messages | `geocloud.credentials` (`set_credentials`, `load_credentials`, `gdal_access`, `redact`) — never set credentials in `os.environ` |
| Listing, reading, writing, downloading, uploading, copying, syncing or pre-signing objects (cloud or local) | `geocloud.files` (`ls`, `read_bytes`, `download`, `upload`, `copy`, `sync`, `rm`, `sign`); a stand-in store for tests, `geocloud.store.mount` |
| Windowed or async reads from a Cloud-Optimized GeoTIFF | `geocloud.cog.CogSource`; as a patcher field, `geopatcher.fields.CogField` |
| Writing a COG (local or to a bucket) from code | `geocloud.cog.write_cog` (validated, atomic); in a pipeline, `gz.WriteCOG` |
| HTTP API calls with retries, `Retry-After`, atomic writes of response chunks (in a reader) | `geoproducts._src.net` (`retrying`, `retry_after_seconds`, `stream_to_file`); a plain URL or object download is `geocloud.files.download` |
| Listing / downloading public S3 buckets without credentials (in a reader) | `geoproducts._src.s3` (unsigned `geocloud.files` calls) |
| Atomic file writes, owner-only credential files | `geoproducts._src.files`, `geoproducts._src.credentials` |
| A box or a time window in a request | `geocontracts.BBox`, `geocontracts.TimeRange`; for an API that cannot cross the antimeridian, `geoproducts._src.query` (`boxes_of`, `single_box`) |
| Credentials of a service with its own config file | `geoproducts._src.credentials.find_credentials` |
| HDF5 / NetCDF / HDF4 reads from any location, CF scale/offset/fill decoding | `geocloud.hdf` (`read_netcdf`, `read_hdf`, `open_hdf5`, `PackedVariable`); a product reader on one grid, `geoproducts._src.hdf.PackedGridReader` |
| A local file for a remote URI (HDF4, memory-mapped binaries) | `geocloud.cache.localize` |
| fsspec for xarray / zarr / pyarrow / geopandas | `geocloud.fs.filesystem` — never s3fs / gcsfs / adlfs |
| A geostationary fixed grid (GOES, Himawari, MTG, SEVIRI) | `geoproducts._src.geostationary` (`FixedGrid`, `geos_crs`) |
| Several readers on one grid | `geoproducts._src.stack.stack` |
| Band lookup by index or name, wavelengths | `geoops._src.bands` (`resolve_band`, `resolve_bands`) |
| Nodata handling | `geoops._src.valid` |
| Wrapping a result back into a `GeoArray` | `geoops._src.wrap.wrap_like` |
| Calling a georeader function (reprojection, mosaic, rasterize, windowed read, …) from an operator | `geoops._src.engine` (`to_engine` in, `from_engine` out); outside geoops, `geoarray.interop.georeader` |
| A georeader `GeoTensor` or reader at a boundary (user code, a downstream package) | `geoarray.interop.georeader` (`from_georeader`, `source_from_georeader`; back with `to_georeader`, `source_to_georeader`) |
| A lazy reader's interface (grid, `read_window`, `load`) | implement `geoarray.RasterSource` / `AsyncRasterSource` |
| The carrier helpers above from another package or a downstream project | `geoops.carrier` (the same objects, public); check an operator with `geoops.testing.check_operator` |
| A spatial index of files, a `GeoSlice` query, loading a mosaic | `geocatalog` (`build`, `query`, `load`) |
| Tiling, overlap-blending, stitching | `geopatcher` (`SpatialPatcher` + `spatial.*` axes) |
| Optional-dependency imports with an install hint | the package's `_src` extras helper (`geoops._src.optional`, `geoproducts._src.extras`, `geopatcher._src._extras`, `geocatalog._src._extras`, `geocloud._src.extras`) |
| Retry, fallback, branching, first-that-works | `pipekit` `Retry`, `Try`, `Branch` / `Switch`, `Coalesce` |
| Caching, side-effect taps, QC assertions | `pipekit` `Cache` / `Memoize`, `Tap` / `Sink` / `Snapshot`, `AssertShape` / `AssertDType` / `Quarantine` |
| Mapping an operator over many items | `pipekit` `ThreadMap` / `ProcessMap` / `AsyncMap` / `BatchedMap`; over patches, `geopatcher.run` |
| Saving and reloading a pipeline | `pipekit` `dumps` / `loads` (`loads_sandboxed` for untrusted input) |

## The two contracts

Everything in the stack composes because it keeps two contracts: pipekit's
`Operator` and geoarray's `GeoArray`. Code that breaks either runs fine
alone and fails the moment someone puts it in a pipeline, so treat both as
hard rules. The long form, with examples, is
[`docs/operators/concepts.md`](../../docs/operators/concepts.md) and
[`docs/operators/how-to/define-an-operator.md`](../../docs/operators/how-to/define-an-operator.md).

### pipekit `Operator`: how pieces compose

- **Subclass `pipekit_ops.Operator` and implement `_apply`.** Never override
  `__call__`. It runs `_apply` on a value, and on an `Input` / `Node` it
  records a graph node, so the same operator works eagerly, in a
  `Sequential` (`a | b`) and in a `Graph`.
- **Keyword-only constructor that holds configuration only.** Use
  `__init__(self, *, ...)` and store each argument under its own name.
  Hold scalars, band references, nested operators and similar settings,
  never a carrier. A second raster is a positional `_apply` argument, so a
  `Graph` can wire it in.
- **Let `get_config()` derive itself.** `ConfigMixin` builds it from the
  constructor. It must be strict JSON, and `Operator.from_state(op.state)`
  must rebuild an equal operator. Don't write a `get_config` that restates
  the constructor. Keep runtime-only attributes out with
  `__config_exclude__`.
- **Set `forbid_in_yaml = True` on anything holding a live object** (a
  callable, model, estimator, open handle or RNG). Its config is then a
  debug repr only, and `from_state` refuses to rebuild it.
- **Carrier in, carrier out.** An operator that returns anything else (a
  table, a number, `None`) sets `_terminal = True`, so `Sequential` accepts
  it only as the last step. A fan-out that returns a list of carriers is
  the documented exception.
- **Declare where it runs.** Set `backends = ("numpy",)`, or
  `("numpy", "jax")` when `_apply` runs on JAX carriers and under
  `jax.jit`. pipekit then refuses a carrier on another backend before
  `_apply` runs; never convert silently. The table is
  `docs/operators/api/backends.md` (`uv run poe capabilities`). An operator
  that stores what it computes on itself (a tap such as `PerBandStats`)
  sets `traceable = False`: it runs eagerly on JAX and raises a
  `TypeError` under `jax.jit` (`geoops._src.fitted.require_concrete`).
- **Learned state uses fit / transform.** `fit(x) -> self` writes
  trailing-underscore attributes (`mean_`), and `transform` is read-only.
  `_apply` never overwrites constructor attributes. Use
  `geoops._src.fitted.fit_once` to fit on first call without races.
- **Don't rebuild what pipekit already has.** Control flow, caching,
  observation, QC, parallel maps, carry-state (`StatefulOperator`) and
  serialisation are all in pipekit (see the table above). pipekit is
  carrier-agnostic: a GeoArray-specific need belongs in geotoolz, and a
  generic one upstream in pipekit.

### `GeoArray`: what flows between them

`geoarray.GeoArray` is a frozen dataclass that *holds* a NumPy or JAX
array (`data`) with its `transform` (a `(6,)` float64 array in
(a, b, c, d, e, f) order), `crs` (`pyproj.CRS`), `fill_value` and `attrs`
(an immutable `FrozenAttrs`). It is not an array subclass: no arithmetic
dunders, no ufuncs that return carriers.

- **Shape.** Dimensions are `("time", "band", "y", "x")[-ndim:]`, so a
  carrier is 2-D to 4-D. The spatial axes are the last two, and the band
  axis is always `-3`, never `0`.
  - Handle a `(T, C, H, W)` stack frame by frame
    (`geoops._src.shape.map_frames` / `over_frames`), or reject it with
    an error that names the operator.
  - A result that collapses the bands keeps a singleton band axis,
    `(T, 1, H, W)`.
- **Both carriers in, same carrier out.** Read the data with
  `np.asarray(x)`. A GeoArray input returns a GeoArray with the input's
  georeferencing, and a plain array returns a plain array.
  - Rewrap with `geoops._src.wrap.wrap_like`. Pass `transform=` for an
    output on a new grid.
  - Inside an operator, never build a `GeoArray` by hand, and never
    mutate the input.
  - For transform maths use `geoops._src.geo.affine_of(x)` (an
    `affine.Affine`) or `x.grid`; slices, crops and windows of a carrier
    (`x[..., r0:r1, c0:c1]`, `geoarray.crop`, `read_window`, `pad`) move
    the transform for you.
- **A georeader `GeoTensor` is refused.** It is an `np.ndarray` subclass,
  so `np.asarray` would silently take it as a plain array and drop its
  georeferencing. Every public function raises `TypeError` naming
  `geoarray.interop.georeader.from_georeader` (zero-copy); `wrap_like`,
  the nodata helpers and the grid checks do it for you, and anything that
  uses none of them calls `geoops._src.geo.reject_geotensor`. georeader
  remains an internal engine behind a few operators and readers, called
  only through `geoops._src.engine` / `geoarray.interop.georeader`; no
  `GeoTensor` ever leaves a public function.
- **Consistent `attrs`.** attrs are immutable; derive an output's with
  `wrap_like` (or `g.with_attrs`, `attrs.set` / `drop`). Each per-band key
  (`band_names`, `descriptions`, `wavelengths`, …) has one entry per
  output band, or is dropped; `wrap_like` and geoarray's band indexing do
  this for you. New band names go under `band_names` only. Values must be
  hashable: lists become tuples, 1-D numeric arrays tuples of numbers;
  2-D arrays are refused (store `.tolist()`, or keep them out of attrs).
- **Nodata.** `fill_value` *is* nodata; it defaults to `None` (none), so
  readers set it explicitly.
  - A pixel is invalid when any of its bands is non-finite or equals the
    fill, a NaN fill matching NaN (`geoops._src.valid`,
    `GeoArray.valid_mask`).
  - Leave invalid pixels out of statistics and fits, then write the
    output's fill back into them.
  - The output fill follows the output's dtype and meaning: `False` for
    masks, `0` for labels and counts, `NaN` for new float quantities, and
    `carried_fill` for outputs that carry the input's values.
- **Bands.** A band is referenced by integer position or by name. Resolve
  it with `geoops._src.bands.resolve_band`, which looks names up in
  `band_names`, then `descriptions`, then `bands`.
- **Masks.** `True` means drop the pixel. Region masks pick the side that
  survives with `keep=`.
- **Several carriers.** Carriers are positional and must share a pixel
  grid: the same `(H, W)`, the same CRS and an exactly equal transform
  (`geoops._src.geo.require_grid_match`). An operator that measures in
  metres requires a projected CRS (`require_projected_crs`).
- **Readers.** A reader returns a `GeoArray`, or is a lazy
  `geoarray.RasterSource` (`grid`, `shape`, `dtype`, `fill_value`,
  `attrs`, `read_window(PixelWindow)`, `load()`; `AsyncRasterSource` for
  coroutine reads). A `GeoArray` is itself a `RasterSource`.
  - The patcher's `RasterField` and geoops' `io` readers accept a lazy
    source as it is.
  - A geotoolz operator needs pixels: call `.load()` (or use an `io`
    operator) first.

`packages/geotoolz-ops/tests/test_operator_contract.py` walks every operator
class automatically and checks:

- state round-trip and JSON config;
- keyword-only constructors and the parameter vocabulary;
- graph mode;
- terminal outputs;
- carriers are never constructor arguments;
- consistent per-band `attrs` and fills that match the dtype;
- `(T, C, H, W)` stacks;
- a georeader `GeoTensor` refused, as the first carrier and as the
  second (gate GD1);
- `backends` declared and kept: a NumPy-only operator refuses a JAX
  carrier with `pipekit_ops.BackendError`, and one that lists `"jax"` matches
  its NumPy result and traces once under `jax.jit` (#532).

A new operator is covered as soon as it exists. If it can't be built with no
arguments, add it to `CTOR_KWARGS` (or `RUNTIME_CTOR_KWARGS` when it needs
live objects).

Outside geotoolz — another package of this repo, or a project built on the
stack — the same helpers are public in `geoops.carrier`, and
`geoops.testing.check_operator(op, scene)` runs the same checks (they share
`geoops._src.contract`) on one operator.

The other contracts each belong to one package, and their rules live in
that package's `AGENTS.md`:

- geopatcher's `Field`;
- geocatalog's `GeoSlice`;
- geoproducts' `ProductReader`.
