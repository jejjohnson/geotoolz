# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here, and each package
adds its own rules in `packages/<package>/AGENTS.md`.

## What this repo is

`geotoolz` is a uv workspace of six Python packages (plus a `geotoolz`
umbrella distribution that installs them and holds no code): a remote-sensing
stack on one carrier, `geoarray.GeoArray`, with the Operator / Sequential /
Graph composition core
from [`pipekit`](https://github.com/jejjohnson/pipekit). People build bigger
things on top of it, so **the packages are primitives**: new code should
compose what is here, and anything genuinely new should land where the next
person will find and reuse it.

| Package (dist) | Import | Use it for | Depends on |
|---|---|---|---|
| `geotoolz-ops` | `geoops` | Operator families on `GeoArray` (radiometry, indices, mask, geom, viz, learn, …) and the `patch_ops` bridge | geotoolz-array, pipekit, georeader (engine); `[patch]` → geotoolz-patcher |
| `geotoolz-patcher` | `geopatcher` | Split a field into patches, process, stitch back (geometry × sampler × window × aggregation) | geotoolz-array, georeader (engine); `[cog]` → geotoolz-cloud; `[pipekit]` |
| `geotoolz-catalog` | `geocatalog` | Find, index, join, load and stage files (`GeoSlice` queries, GeoParquet) | geopandas / pyarrow; `[patch]` → geotoolz-patcher; `[cloud]` → geotoolz-cloud |
| `geotoolz-cloud` | `geocloud` | Object storage: the one obstore client pool, file verbs, credentials, async COG reads | geotoolz-array, obstore, georeader (engine) |
| `geotoolz-products` | `geoproducts` | Readers for EO products (GOES, Himawari, CarbonMapper, …), each a `geoarray.RasterSource` that reads `GeoArray`s | geotoolz-array, georeader (engine); `[goes]` / `[himawari]` → geotoolz-cloud; `[operators]` → geotoolz-ops |
| `geotoolz-array` | `geoarray` | `GeoArray`, the NumPy/JAX carrier every package takes and returns; `Grid` / `PixelWindow` geometry; the `RasterSource` protocol lazy readers implement; the georeader bridge (`geoarray.interop.georeader`) | numpy, pyproj, affine, pipekit, pipekit-array, functax (NumPy-only base); `[jax]`, `[georeader]`, `[vector]` |

Dependencies point one way and every cross-package link is an optional extra
(geoarray, the bottom of the workspace, is the one base dependency they share):
`geoops` never depends on `geoproducts`, the patcher never on `geoops`,
and no package depends on `geotoolz-catalog`.

### geoarray or geoops?

Where geoarray stops and geoops starts:

```
geoarray: re-indexes and re-describes; computes no values of its own
  re-index     isel, sel, crop, read_window, write_window, pad
  join         stack, concatenate, concat        one grid
  carry        combine, map_over, GeoArray.map    one grid; your fn computes
  re-describe  dims, coords, pixel_coords, footprint, to_geoswath
  locate       to_pixel                           coordinates → pixels
  exceptions   valid_mask, astype                 in geotoolz-array/AGENTS.md

geoops: computes
  new values   indices, radiometry, mask, normalize, …   same grid
  new grid     reproject, resample, warp, mosaic, rasterize
  at points    geom.interp_at, InterpAt                  H(x)
  reductions   compositing.reduce, argreduce             nodata left out
```

The test: if the output holds only input values, fills and coordinates,
it is geoarray. Otherwise it is geoops, unless it is one of the two
documented exceptions (`valid_mask`, `astype`) in
[`geotoolz-array/AGENTS.md`](packages/geotoolz-array/AGENTS.md#the-membership-test).

## Reuse before you write

Before writing a helper, an adapter or a reader, find out whether it exists:

1. **Search the capability index.**
   [`docs/capabilities.md`](docs/capabilities.md) lists every public name in
   the six packages, once, at its home, with a one-line summary; each
   package's `__init__.py` docstring maps its namespaces.
2. **Search the private toolkits.** Shared plumbing lives in `_src/` modules
   that every family or reader of that package uses (the table below, the
   end of the capability index, and each package's `AGENTS.md`). A package
   never imports another package's `_src` — ruff's `TID251` rejects it.
3. **If it is missing, add it to the shared home** — the package's `_src/`
   toolkit, or the lowest package every caller already depends on — not inline
   in the one module that needs it today.
4. **One object, one home.** Each public object is exported from exactly one
   canonical module, under one name. Two packages never export the same name
   for different things.
   - Qualified namespaces may reuse a name for parallel things:
     `geopatcher.spatial.aggregation.Mean` and
     `geopatcher.temporal.aggregation.Mean`, or each sensor's `Reader` and
     `BANDS`.
   - Renames and removals are outright: no aliases, no shim modules. The one exception is a removed family that moved to another repo: its old module stays as a stub that only raises `ImportError` naming the new home (`geoops.plume`, `geoops.matched_filter`; `geoops._MOVED_MODULES`), and the module walkers skip it.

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
| Lon/lat bbox validation, UTC times for an API query | `geoproducts._src.query` |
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
[`docs/operators/concepts.md`](docs/operators/concepts.md) and
[`docs/operators/how-to/define-an-operator.md`](docs/operators/how-to/define-an-operator.md).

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

## Package rules

Each package's `AGENTS.md` holds its layout, conventions and the tests that
enforce them. Read it before changing that package:

- [`packages/geotoolz-ops/AGENTS.md`](packages/geotoolz-ops/AGENTS.md) — operator families, two-tier layout, parameter vocabulary
- [`packages/geotoolz-patcher/AGENTS.md`](packages/geotoolz-patcher/AGENTS.md) — axes, `Field` contract, config envelopes
- [`packages/geotoolz-catalog/AGENTS.md`](packages/geotoolz-catalog/AGENTS.md) — namespaces, `GeoSlice` contract, lazy extras
- [`packages/geotoolz-cloud/AGENTS.md`](packages/geotoolz-cloud/AGENTS.md) — the client pool and the COG engine
- [`packages/geotoolz-products/AGENTS.md`](packages/geotoolz-products/AGENTS.md) — `ProductReader`, sensor subpackages, the reader toolkit
- [`packages/geotoolz-array/AGENTS.md`](packages/geotoolz-array/AGENTS.md) — the carrier, the pytree split, the membership test

Conventions shared by all six:

- Python 3.12+, `from __future__ import annotations` in every module, type
  hints on every public function, Google-style docstrings with a short
  example for public classes and functions.
- Public API in each package's facades (`__init__.py`, re-exports only);
  implementation in `_src/`.
- Optional dependencies sit behind extras, are imported lazily, and fail at
  the point of use with an install hint naming the extra.
- Constructors do no network I/O; downloads happen on first use.
- Tests that are slow or touch the network carry a marker (`slow`,
  `integration`, `live` — see each package's `pyproject.toml`); the fast tier
  runs in CI.
- Satpy is never a dependency.

## Recipes

Step-by-step recipes for the common jobs live as plain Markdown in
`.claude/skills/<name>/SKILL.md` (Claude Code loads them automatically; any
agent can read and follow them):

| Job | Recipe |
|---|---|
| Add an operator / primitive to geotoolz | `add-operator` |
| Add a reader for a new EO product | `add-product-reader` |
| Add a catalog discovery source | `add-catalog-source` |
| Add a patcher field adapter or axis | `add-field-adapter` |
| Draw or update a docs diagram | `docs-diagram` |
| Verify before a PR | `pre-pr-check` |
| Review a change | `geotoolz-review` (+ the read-only `.claude/agents/reuse-reviewer.md`) |

Downstream users get the stack's guidance through the Claude Code plugin in
`plugins/geotoolz/` (published by `.claude-plugin/marketplace.json`) and
`docs/llms.txt`; see `docs/agents.md`. When the public API or the canonical
pipeline changes, update `plugins/geotoolz/skills/build-geo-pipeline/` too.

## Working in the repo

Always run Python tools through `uv run` (never the system Python).

```bash
uv run poe install              # uv sync --all-packages --all-groups --all-extras + hooks
uv run poe test                 # the unit tier, every package
uv run poe test-docs            # the tests that read a README, a page or a notebook
uv run poe test-extended        # the slow and integration tests (CI runs them after the merge)
uv run poe test-all             # every tier; validation needs the network
uv run poe format               # ruff format . && ruff check --fix .
uv run poe lint                 # ruff check . (entire repo) + import contracts (lint-imports)
uv run poe typecheck            # ty check, per package
uv run poe docs                 # build the docs site into public/ and check every link
uv run poe docs-serve           # build, then serve the docs at http://127.0.0.1:8000
```

Run a single test from the owning package directory so its pytest config
(markers, coverage gate) applies:

```bash
cd packages/geotoolz-catalog && uv run pytest tests/test_geoslice.py -v
```

### Before every commit

All of these must pass, from the repo root:

1. `uv run poe test` and `uv run poe test-docs` — zero failures.
2. `uv run --group lint ruff check .` — the **entire** repo, not a package
   directory (CI lints every package's `tests/`).
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` — ty runs from each package directory.
5. After changing a public API: `uv run poe capabilities` (CI checks
   `docs/capabilities.md` is current).

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card (the capability index and the docs-path checks among them). A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s. Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(64, marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation. A test that needs the network is always here, and one that calls a live API also carries `live`.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Each package runs from its own directory, so its own pytest configuration applies, as a lane of `[tool.geostack.ci]` in the root `pyproject.toml`. A pull request runs the lanes of the packages it changes and of every package that depends on them. The root `tests/` holds what reads the whole workspace (dependency rules, capability index, docs examples, family parity) or uses a package above the one it checks, and runs on any source change. Every lane but `workspace` and `geoops` fails on a skipped test, because CI installs every extra. Coverage of the unit tier, over all packages, is gated by `fail_under` in the root `pyproject.toml`; a package's own floor applies when you run its suite from its directory (`uv run poe test-cov`). `environments.yml` checks the base installs and the built distributions. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml`, `full-tests.yml`, `stack-top.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

Reproduce one job with `uv run --script .github/scripts/ci.py run unit --lane geocatalog`.

When a change touches packaging, extras or imports, also check what CI's
`environments.yml` checks (the package with no extras installed), and make
sure every new file is tracked: `git status` must not show it as ignored.

## Coding principles

1. **Think before coding.** State assumptions; if a request has several
   readings, name them instead of picking one silently; ask when unsure.
2. **Simplicity first.** The minimum code that solves the problem — no
   speculative features, no single-use abstractions.
3. **Surgical changes.** Touch only what the task needs; match the existing
   style; remove only what your change made unused.
4. **Goal-driven.** Turn the task into a check (a failing test, a reproduced
   bug) and loop until it passes.

## Git, commits and pull requests

- Never push to or merge into `main` unless explicitly told to. Work on a
  feature branch; push only when asked.
- Commit messages and PR titles follow
  [Conventional Commits](https://www.conventionalcommits.org/) with a
  lowercase subject (`feat(catalog): add …`); CI validates PR titles.
  Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- Releases are cut by release-please per package (`geotoolz-vX.Y.Z`,
  `geotoolz-patcher-vX.Y.Z`, …); don't bump versions by hand.
- Never replace an existing PR title or description; append to it.
- After fixing a review comment, resolve its thread
  (`resolveReviewThread` GraphQL mutation; list thread ids with
  `repository.pullRequest.reviewThreads`). Don't resolve threads you didn't
  address.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md).
- Plans and scratch design notes go in `.plans/` (gitignored, never
  committed); track work in GitHub issues.

## Documentation

Two tools build one site with a section per package (`docs/README.md` has the details): mystmd builds the prose and the notebooks from `docs/myst.yml`, and Zensical + mkdocstrings builds the API pages (`docs/<pkg>/api/`, and `api.md` for the single-page packages) from `mkdocs.yml` into `/reference/`. `scripts/build_docs.py` (`uv run poe docs`) builds both, points the API pages' links into prose at the MyST pages, and fails on any broken link. Link from prose to an API object with `[name](xref:api#geoops.Name)` and to an API page by its deployed URL (`https://jejjohnson.github.io/geotoolz/reference/operators/api/core/`); a relative link into an API page publishes its Markdown source as a download, and the build fails on it. The READMEs set the bar and the docs follow it:

- **Pages** follow `.github/instructions/docs-pages.instructions.md`: one
  kind per page (landing / concepts / how-to / tutorial / reference), a
  landing page shaped like the package README, and code examples that are
  typed, shape-annotated (`# (C, H, W) dtype`) and self-contained.
  `uv run poe docs-check` (CI) parses every example and resolves every stack name
  it uses.
- **Notebooks** are committed executed (`.ipynb`, see
  `.github/instructions/docs-examples.instructions.md`).
- **Diagrams** are HTML files in `docs/assets/diagrams/` rendered to PNG with
  `render.py` — edit the HTML, re-render, commit both.
