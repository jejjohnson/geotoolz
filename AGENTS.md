# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here, and each package
adds its own rules in `packages/<package>/AGENTS.md`. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

`geotoolz` is a uv workspace of seven Python packages (plus a `geotoolz`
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
| `geotoolz-catalog` | `geocatalog` | Find, index, join, load and stage files (`GeoSlice` queries, GeoParquet) | geopandas / pyarrow; `[patch]` → geotoolz-patcher; `[cloud]` → geotoolz-cloud; `[icechunk]`, `[virtual]` → geotoolz-cloud, geotoolz-ops; `[swath]` → geotoolz-products |
| `geotoolz-cloud` | `geocloud` | Object storage: the one obstore client pool, file verbs, credentials, async COG reads | geotoolz-array, obstore, georeader (engine) |
| `geotoolz-products` | `geoproducts` | Readers for EO products (GOES, Himawari, CarbonMapper, …), each a `geoarray.RasterSource` that reads `GeoArray`s, and for archives (CMEMS, CDS, AEMET, L2 files on disk), each a `DataSource` that opens an `xarray.Dataset` | geotoolz-array, geotoolz-contracts, georeader (engine); `[goes]` / `[himawari]` → geotoolz-cloud |
| `geotoolz-array` | `geoarray` | `GeoArray`, the NumPy/JAX carrier every package takes and returns; `Grid` / `PixelWindow` geometry; the `RasterSource` protocol lazy readers implement; the georeader bridge (`geoarray.interop.georeader`) | numpy, pyproj, affine, pipekit, pipekit-array, functax (NumPy-only base); `[jax]`, `[georeader]`, `[vector]` |
| `geotoolz-contracts` | `geocontracts` | What data must be: the CF `Variable` registry, `BBox` / `TimeRange`, validators, and `Contract` (level × variable × shape) | numpy, pandas; `[xarray]` |

The xarray side is two more packages, moved here from jejjohnson/xrtoolz: `xrtoolz-ops` (`xrops`, operators on xarray datasets) and the `xrtoolz` umbrella. Their rules are in [`packages/xrtoolz-ops/AGENTS.md`](packages/xrtoolz-ops/AGENTS.md).

Dependencies point one way and every cross-package link is an optional extra
(geoarray, the bottom of the workspace, is the one base dependency they share):
`geoops` never depends on `geoproducts`, nor `geoproducts` on `geoops`,
the patcher never on `geoops`,
and no package depends on `geotoolz-catalog`. `geotoolz-contracts` imports no
other workspace package, so every reader and operator can depend on it.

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

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `packages/*/src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Reuse before you write, The two contracts |
| `tests/**`, `packages/*/tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | Test tiers |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation |

## Reuse before you write

Before writing a helper, an adapter or a reader, find out whether it exists:

1. **Search the capability index.**
   [`docs/capabilities.md`](docs/capabilities.md) lists every public name in
   the seven packages, once, at its home, with a one-line summary; each
   package's `__init__.py` docstring maps its namespaces. It leaves out the
   xrtoolz packages: search `packages/xrtoolz-ops/src/xrops/` for those.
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

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Package rules

Each package's `AGENTS.md` holds its layout, conventions and the tests that
enforce them. Read it before changing that package:

- [`packages/geotoolz-ops/AGENTS.md`](packages/geotoolz-ops/AGENTS.md) — operator families, two-tier layout, parameter vocabulary
- [`packages/geotoolz-patcher/AGENTS.md`](packages/geotoolz-patcher/AGENTS.md) — axes, `Field` contract, config envelopes
- [`packages/geotoolz-catalog/AGENTS.md`](packages/geotoolz-catalog/AGENTS.md) — namespaces, `GeoSlice` contract, lazy extras
- [`packages/geotoolz-cloud/AGENTS.md`](packages/geotoolz-cloud/AGENTS.md) — the client pool and the COG engine
- [`packages/geotoolz-products/AGENTS.md`](packages/geotoolz-products/AGENTS.md) — `ProductReader`, sensor subpackages, the reader toolkit
- [`packages/geotoolz-array/AGENTS.md`](packages/geotoolz-array/AGENTS.md) — the carrier, the pytree split, the membership test
- [`packages/geotoolz-contracts/AGENTS.md`](packages/geotoolz-contracts/AGENTS.md) — the shared vocabulary, no carrier imports
- [`packages/xrtoolz-ops/AGENTS.md`](packages/xrtoolz-ops/AGENTS.md) — the two xarray packages

Conventions shared by the seven `geo*` packages:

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

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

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

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` and `uv run poe test-docs` — zero failures.
2. `uv run --group lint ruff check .` — the **entire** repo, not a package
   directory (CI lints every package's `tests/`).
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` — ty runs from each package directory.
5. After changing a public API: `uv run poe capabilities` (CI checks
   `docs/capabilities.md` is current).

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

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
  `repository.pullRequest.reviewThreads`; where GraphQL is refused, as in
  Claude's cloud sessions, use the GitHub tools the session offers). Don't
  resolve threads you didn't address.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md).
- Plans and scratch design notes go in `.plans/` (gitignored, never
  committed); track work in GitHub issues.
