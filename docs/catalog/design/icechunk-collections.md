# Design: collections that live with their data (Icechunk, virtual Zarr and a product catalog)

**Status:** Proposed, 5 Dec 2026
**Author:** jejjohnson, with Claude
**Affects:** `geocatalog`, `geocloud`, `geoops`, `geopatcher`; pipekit-experiment, pipekit-train, pipekit-ops
**Builds on:** the geostack background pages [storage formats](https://jejjohnson.github.io/geostack/storage-formats/), [versions and identity](https://jejjohnson.github.io/geostack/versions-identity/), [object storage](https://jejjohnson.github.io/geostack/object-storage/), [databases and catalogs](https://jejjohnson.github.io/geostack/databases-catalogs/) and [the geo pipeline](https://jejjohnson.github.io/geostack/geo-pipeline/); the design notes [Level 2 collections](https://jejjohnson.github.io/geostack/l2-collections/), [product catalog](https://jejjohnson.github.io/geostack/product-catalog/) and [recipe registries](https://jejjohnson.github.io/geostack/recipe-registries/); and [geotoolz#847](https://github.com/jejjohnson/geotoolz/pull/847) (windows over a `DataTree`)
**Revised by:** [Icechunk 3 collections](icechunk3-collections.md) (14 Dec 2026), which keeps the row on its group (D2) but drops `meta/`, the second commit and `reindex()`, and replaces D3 on Icechunk 3.
**Settles:** [geotoolz#663](https://github.com/jejjohnson/geotoolz/issues/663) (repo granularity, row storage, query engine) and [geotoolz#669](https://github.com/jejjohnson/geotoolz/issues/669) (one PostgreSQL or two, record field names)

Today a geocatalog catalog is a GeoParquet file that sits beside the files it lists, written by a separate call. Nothing ties a version of the table to the bytes it described, a product and its row are written in two steps that can half-happen, and no product says which recipe made it. This page puts the catalog inside an [Icechunk](https://icechunk.io/) repository, so that a scene, a product and the row that indexes it are committed together and named by one snapshot id. It also brings archives in by reference with [VirtualiZarr](https://virtualizarr.readthedocs.io/), publishes products to a catalog other people can search, and makes pipekit's four stores (model registry, cache, training data and the recipe stamp) versioned in the same way.

The three geostack design notes of 12 November proposed this work in twelve workstreams, A to L, and filed them as issues. This page is the design of record for all twelve. It re-reads the code at today's pins, measures the Icechunk behaviour the notes assumed, settles the two open design issues, and changes four of the notes' proposals where the code or a measurement disagrees with them (D6, D8, D12 and D14).

| Letter | Workstream | Issue | Owner |
|---|---|---|---|
| A | `IcechunkGeoCatalog`, the read half | [geotoolz#664](https://github.com/jejjohnson/geotoolz/issues/664) | geocatalog |
| B | the write half: `append` and `CatalogTransaction` | [geotoolz#665](https://github.com/jejjohnson/geotoolz/issues/665) | geocatalog |
| C | one `DataTree` node per scene | [geotoolz#666](https://github.com/jejjohnson/geotoolz/issues/666) | geocatalog |
| D | one Zarr georeferencing convention | [geotoolz#667](https://github.com/jejjohnson/geotoolz/issues/667) | geoops |
| E | virtual ingest of archives | [geotoolz#668](https://github.com/jejjohnson/geotoolz/issues/668) | geocatalog, geocloud |
| F | `ProductCatalog`, `publish` and the adapters | [geotoolz#671](https://github.com/jejjohnson/geotoolz/issues/671), [#672](https://github.com/jejjohnson/geotoolz/issues/672), [#673](https://github.com/jejjohnson/geotoolz/issues/673) | geocatalog |
| K | one product record, three encodings | [geotoolz#670](https://github.com/jejjohnson/geotoolz/issues/670) | geocatalog |
| L | pgstac as a synced index | [geotoolz#674](https://github.com/jejjohnson/geotoolz/issues/674) | geocatalog |
| G | the recipe stamp | [pipekit#235](https://github.com/jejjohnson/pipekit/issues/235) | pipekit-experiment |
| H | a model registry where a store is one commit | [pipekit#236](https://github.com/jejjohnson/pipekit/issues/236), [#237](https://github.com/jejjohnson/pipekit/issues/237) | pipekit-experiment |
| I | an Icechunk store for pipekit's `Cache` | [geotoolz#675](https://github.com/jejjohnson/geotoolz/issues/675) | geocloud |
| J | training data pinned to a snapshot | [pipekit#238](https://github.com/jejjohnson/pipekit/issues/238) | geopatcher, pipekit-train |

The umbrella is [geostack#169](https://github.com/jejjohnson/geostack/issues/169), with the epics [geotoolz#661](https://github.com/jejjohnson/geotoolz/issues/661) (A to E), [geotoolz#662](https://github.com/jejjohnson/geotoolz/issues/662) (F, K, L) and [pipekit#234](https://github.com/jejjohnson/pipekit/issues/234) (G to J).

## 1. Motivation

These gaps were found by reading the code at geotoolz `bbbd9545` and pipekit `70d19b1`. The five that are geocatalog's were first listed by the Level 2 collections note at geotoolz `640670c`, and none has closed since.

- **The table and the data are separate artifacts.** A catalog is written by `build_raster_catalog` ([`formats/raster.py:231`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-catalog/src/geocatalog/_src/formats/raster.py#L231)) or extended by `append_files` ([`storage/streaming.py:838`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-catalog/src/geocatalog/_src/storage/streaming.py#L838)), in calls separate from the ones that write the files. A crash between them leaves a file that no row lists, or a row that lists no file, and nothing records which version of the table matched which bytes.
- **The protocol has no write half.** `GeoCatalog` ([`base.py:204`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-catalog/src/geocatalog/_src/base.py#L204)) offers `query`, `intersect`, `union` and `iter_rows`. Writing happens in free functions outside it, so no backend can make a write atomic.
- **Rows point at whole files.** `CatalogRow.filepath` ([`base.py:88`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-catalog/src/geocatalog/_src/base.py#L88)) names a COG or a NetCDF file. A row cannot name a group of chunks inside a store, real or virtual.
- **No raster loader keeps scenes apart.** `load_raster` ([`formats/raster.py:494`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-catalog/src/geocatalog/_src/formats/raster.py#L494)) mosaics every row onto the query's grid. Only `load_states(group_by=…)` ([`formats/states.py:417`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-catalog/src/geocatalog/_src/formats/states.py#L417)) returns a tree, and only for model states.
- **Two Zarr georeferencing conventions.** `WriteZarr` ([`io/_src/operators.py:1181`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-ops/src/geoops/io/_src/operators.py#L1181)) writes one array named `values` with `crs` and `transform` as group attributes and no dimension names or coordinates. `GeoArray.to_xarray` writes a CF `spatial_ref` coordinate with `crs_wkt` and `GeoTransform`, and `GeoArray.from_xarray` reads only that.
- **A registered model is four writes.** `_ModelRegistryBase.store` ([`registry.py:123`](https://github.com/jejjohnson/pipekit/blob/70d19b1/packages/pipekit-experiment/src/pipekit_experiment/registry.py#L123)) writes `operator.json`, `weights.bin`, `metadata.json` and the tag file one after another. `LocalModelRegistry` makes each file atomic but not the set, and `S3ModelRegistry` says it is only as atomic as its bucket.
- **A dataset hash names its config, not its data.** `TrainingDataset.content_hash` ([`_datasets.py:145`](https://github.com/jejjohnson/pipekit/blob/70d19b1/packages/pipekit-train/src/pipekit_train/data/_datasets.py#L145)) hashes the class and its config, so a dataset over the same path hashes alike after the data under it changes. geopatcher's `XarrayWindowDataset` asks the user for a `store_version` string ([`integrations/train.py:188`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-patcher/src/geopatcher/integrations/train.py#L188)), and nothing derives it from the store.
- **Products do not name their recipe.** `pipeline_hash` ([`_hashing.py:95`](https://github.com/jejjohnson/pipekit/blob/70d19b1/packages/pipekit-ops/src/pipekit_ops/saving/_hashing.py#L95)) identifies a recipe, but nothing writes it next to a product, and nothing publishes products where anyone else can search them.

## 2. User stories

- **The methane analyst.** Someone runs the matched filter over every Sentinel-2 scene of a site in June and wants the 24 enhancement maps and their rows to appear together, on a branch they can throw away if the run was wrong, and under a tag they can cite.
- **The persistency modeller.** Someone fits a facility's emission rate from a year of detections and overpasses, and reruns the fit whenever the catalogue grows. They want each fit to name the exact state of the catalogue it read, so last month's posterior can be reproduced after this month's detections have been added.
- **The assimilation operator.** A nightly job runs one 10-day window of a local ETKF and writes the analysis. A window that fails must leave nothing half-written, and the next run must find what earlier windows wrote by place and time, not by folder name.
- **The emulator trainer.** Someone trains an emulator on simulated pairs and an amortized map on scenes. When the simulator changes, every model trained on the old data must be visibly stale: the training artifact should name the data's snapshot, and registering the model should either fully succeed or leave no trace.
- **The colleague with a web map.** Someone outside the stack wants to search last month's plume products by place and time in a STAC client, open one, and follow it back to the scenes and the recipe that made it.
- **The data engineer.** Someone wants a year of COGs from a public bucket readable as one Zarr collection, without copying 60 MB per band per scene.

## 3. Background maths

**A snapshot is a map from keys to bytes.** Zarr names every chunk of an array with a key κ, such as `B12/c/3/5`. An Icechunk snapshot σ is an immutable manifest that maps each key either to a chunk the repository stores itself or to a byte range of a file elsewhere:

```math
\mathrm{ref}_ \sigma(\kappa) \in \{ \text{a chunk in the repository}, (\mathrm{url}, o, \ell) \}
```

A read of a window w first turns the window into keys, then looks each key up, then fetches and decodes:

```math
x_ w = \mathrm{crop}_ w(\mathrm{decode}(\mathrm{GET}(\mathrm{ref}_ \sigma(\kappa)))) \text{ for } \kappa \in \mathcal{K}(w)
```

Here $\mathcal{K}(w)$ is the set of chunk keys the window touches. Only the middle step is Icechunk's. When the reference points into a COG, the bytes fetched are the COG's own tiles, so the read costs what a COG window read costs, plus one manifest read per session (storage formats page, "How a raster is read in chunks through Icechunk").

**A catalog query keeps the rows that meet a slice.** Let a row r have a footprint $g_ r$ and a closed time interval $[t_ {0,r}, t_ {1,r}]$, and let a slice have bounds B and an interval T. The query keeps

```math
\mathrm{keep}(r) \iff g_ r \cap B \neq \emptyset \ \wedge\ [t_ {0,r}, t_ {1,r}] \cap T \neq \emptyset
```

This is the predicate every backend implements today. An Icechunk backend evaluates it on the rows recorded at one snapshot, so a query names a state of the collection as well as a place and a time.

**A commit is one conditional pointer move.** A writable session starts from the head $\sigma_ p$ of a branch b, writes new chunks and a new manifest under keys nobody reads yet, and then moves b from $\sigma_ p$ to the new snapshot $\sigma_ n$ in one conditional write:

```math
\mathrm{commit}(b, \sigma_ p \to \sigma_ n) \text{ succeeds} \iff \mathrm{head}(b) = \sigma_ p
```

If another writer moved b first, the commit fails with a conflict. The session can then be rebased onto the new head, which succeeds when the two change sets touch disjoint nodes, or a node in a way the conflict solver accepts. The design of the write half (D2) follows from which changes rebase and which do not (§5, M2).

**A product is a recipe applied to inputs.** A product α is made by a recipe R from inputs x. It can be rebuilt and checked when its record names all three by immutable ids: the inputs by the snapshot $\sigma_ x$ they were read at, the recipe by its hash $h_ R$, and the product by the snapshot $\sigma_ \alpha$ it was committed in.

```math
\alpha = R(x)
```

```math
\mathrm{record}(\alpha) \ni (\sigma_ x, h_ R, \sigma_ \alpha)
```

Here $h_ R$ is pipekit's `pipeline_hash`, a SHA-256 over the recipe's state and weights. It covers configuration, not code, so the record also carries the package versions and a hash of the lock file (D13).

**Publishing is idempotent.** A publish upserts records by id into a product catalog C, so running it twice on the same set R of records gives the catalog it gives once, and a failed publish is retried by running it again:

```math
\mathrm{upsert}(\mathrm{upsert}(C, R), R) = \mathrm{upsert}(C, R)
```

**A dataset's identity includes its data.** A training dataset's `content_hash` is a hash of its configuration. For a dataset read from a repository, it must also cover the snapshot, so that the hash changes when the data does and only then:

```math
h_ D = \mathrm{SHA256}(\mathrm{config} \Vert \sigma)
```

## 4. Background numerics

- **Bytes.** A window read through a virtual reference fetches the same tiles as a direct COG read. For the storage page's running example (a 100 × 100 window of a 5 490 × 5 490 band in 512-pixel tiles), that is four tiles, about 2 MB, against 60 MB for the whole band. The repository adds one manifest read per session, not per window.
- **Commits.** A commit writes the new manifest and snapshot, then one conditional PUT. Two writers on one branch cannot both win. What decides whether the loser can rebase is whether both changed the same node's metadata. Appending a row to a shared 1-D array changes that array's shape, so two writers that both append rows always conflict on it, and `BasicConflictSolver` refuses the rebase (M2). Writers that add disjoint groups rebase cleanly.
- **Queries.** Reading R rows from 1-D column arrays is a handful of chunk reads. Reading them from one attribute document per group means opening R nodes. At R = 2 000 the difference is about 60 times (M3), and it grows with R.
- **Memory at scale.** Icechunk's commit memory grows with the total number of nodes in the repository ([icechunk#2449](https://github.com/earth-mover/icechunk/issues/2449), open). The Level 2 collections note estimated about 318 million nodes for a year of HLS. One repository per collection is safe for products and derived collections. It is not yet safe for a mission's whole archive of source scenes (D1, D4).
- **Virtual references.** A virtual chunk is a pointer, not a copy. It stays valid only while the original file stays where it is and stays byte-identical, and a reader must be allowed to fetch from the referenced URL prefix (a virtual chunk container). Without that permission the read fails (M5). A file format whose tiles are not independently decodable byte ranges (Sentinel-2 JPEG 2000, a striped TIFF) does not virtualise well and is written as real chunks instead.
- **Expiry.** Expiring snapshots and collecting garbage frees chunks that no snapshot points to. A product record that names an expired snapshot then points at nothing, so only tagged snapshots are published, and a tag a record references is never deleted (D11).
- **Local storage.** Icechunk's local-filesystem storage warns that it is not safe for concurrent commits. Tests and single-writer use may use it; anything with more than one writer uses an object store with conditional writes.

## 5. What was measured and what was read

The measurements ran on 5 Dec 2026 with icechunk 2.4.1, VirtualiZarr 2.8.0, virtual-tiff 0.5.0, zarr 3.4.2, xarray 2026.12.0, DuckDB 2.0.1 and rasterio 1.5.2, on local-disk repositories and synthetic data. They were run twice and gave the same results. The script and its output are kept outside the repository and are attached to the PR that adds this page.

| ID | What | Result |
|---|---|---|
| M1 | A transaction that raises before its commit, after writing a new scene group | the branch stays at its old snapshot, and the group is not visible |
| M2 | Two sessions from one head each add a scene group and its row, the second commits after the first | rows appended to shared `meta/` arrays: `ConflictError`, and `RebaseFailedError` with `BasicConflictSolver`. Rows written as each group's attributes: `ConflictError`, and the rebase succeeds |
| M3 | One query over R = 2 000 rows (a time window and a bounding box), read into Arrow and filtered with DuckDB | rows from `meta/` column arrays: 14 ms. Rows from one attribute document per group: 840 ms |
| M4 | A 1 024 × 1 024 uint16 COG in 256-pixel deflate tiles, opened with VirtualiZarr's `open_virtual_dataset` and the `VirtualTIFF` parser, written to a repository with `to_icechunk` and read back with `xr.open_zarr` | 16 virtual references; the whole band and a 100 × 100 window are bit-identical to rasterio's reads. The variable is named `0` with dims `(y, x)`, no coordinates, and the GeoTIFF tags (`model_tiepoint`, `model_pixel_scale`, …) as attributes, not a CF `spatial_ref` |
| M5 | The same repository opened without authorising its virtual chunk container | the read fails with `InvalidInputError` |
| M6 | Two scene groups on different UTM grids, each a Dataset with a CF `spatial_ref` coordinate, written with `to_zarr` into one repository and opened with `xr.open_datatree(engine="zarr")` | one node per scene, each with its own `x` coordinate; `spatial_ref` stays a coordinate with its `GeoTransform` |
| M7 | Footprints as WKB in a `variable_length_bytes` array and times in a `datetime64[ms]` array | both round-trip through a repository unchanged |

What reading the code found, beyond §1:

- **F1.** `open_catalog` ([`factory.py:27`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-catalog/src/geocatalog/_src/factory.py#L27)) picks a backend from its `engine` argument (`"auto"`, `"memory"` or `"duckdb"`), not from the URI. A third backend is a third engine value.
- **F2.** The schema reserves `filepath`, `start_time`, `end_time`, `geometry` and `bbox` ([`_schema.py:19`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-catalog/src/geocatalog/_src/_schema.py#L19)), at `SCHEMA_VERSION_CURRENT = 1`. A schema change needs a migration and an entry in `docs/catalog/schema-versions.md` (`geotoolz-catalog/AGENTS.md`). #847 proposes schema v2 for `native_crs` and `native_transform`.
- **F3.** geocatalog has no row id: `CatalogRow` holds `filepath`, `geometry`, `interval`, `crs` and `extras`. A product record needs one (K).
- **F4.** `to_stac_collection` ([`storage/stac.py:205`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-catalog/src/geocatalog/_src/storage/stac.py#L205)) already turns rows into a STAC collection and items; nothing writes to a STAC API or a database.
- **F5.** `geoarray.to_datatree` ([`xarray.py:713`](https://github.com/jejjohnson/geotoolz/blob/bbbd9545/packages/geotoolz-array/src/geoarray/_src/xarray.py#L713)) builds one node per grid, and #847's `load_tree(group_by=…)` generalises `load_states(group_by=…)` into a catalog-to-tree loader over any row column.
- **F6.** There is no Zarr reader in geoops, so no store written by `WriteZarr` today needs a reader that understands its old attributes.
- **F7.** pipekit's `Store` protocol ([`_store.py:51`](https://github.com/jejjohnson/pipekit/blob/70d19b1/packages/pipekit-ops/src/pipekit_ops/saving/_store.py#L51)) has `__contains__`, `load` and `save`, and no `close`. `store_scope` ([`_store.py:222`](https://github.com/jejjohnson/pipekit/blob/70d19b1/packages/pipekit-ops/src/pipekit_ops/saving/_store.py#L222)) binds stores but does nothing when its block ends, so "commit once when the scope exits" has nowhere to go today.
- **F8.** `provenance()` ([`provenance.py:20`](https://github.com/jejjohnson/pipekit/blob/70d19b1/packages/pipekit-experiment/src/pipekit_experiment/provenance.py#L20)) already collects package versions, the Python version, the platform and the git commit. The recipe stamp issue (pipekit#235) proposes collecting versions again.
- **F9.** The issues cite paths that have moved since they were filed: `pipekit_ops/hashing.py` is now `pipekit_ops/saving/_hashing.py`, `pipekit_ops/store.py` is `saving/_store.py`, and `CachedDataset` is at `pipekit_train/data/_datasets.py:578`. `content_hash` is a method, not the property pipekit#238 writes, and pipekit#237's `store(name, pipeline, …)` differs from today's `store(model_op, *, name, tags, weights)`.
- **F10.** The matched filter no longer lives in geoops: its old module there is a stub that raises an `ImportError` pointing to `radtrax.geo.MatchedFilter`. The notes' examples import it from geoops.
- **F11.** Icechunk 2.4 has a context manager for a whole write, `Repository.transaction(branch, *, message, rebase_with, rebase_tries)`, which commits on exit and discards on an exception (M1). The notes sketched this by hand.

## 6. What it builds on

| Need | Upstream name | State |
|---|---|---|
| A transaction on a branch, commit on exit | `icechunk.Repository.transaction`, `Session.commit(rebase_with=…)` | icechunk 2.4.1 |
| Snapshots, tags and branches | `Repository.create_tag`, `readonly_session(tag=…, snapshot_id=…)`, `lookup_branch` | icechunk 2.4.1 |
| References to existing files | `virtualizarr.open_virtual_dataset`, `virtual_tiff.VirtualTIFF`, `Dataset.vz.to_icechunk` | VirtualiZarr 2.8.0, virtual-tiff 0.5.0 |
| Authorising a URL prefix for virtual reads | `VirtualChunkContainer`, `Repository.open(…, authorize_virtual_chunk_access=…)` | icechunk 2.4.1 |
| Object-store clients and credentials | `geocloud.store.get_obstore`, `object_key`, `geocloud.credentials` | today |
| The catalog protocol, rows and slices | `GeoCatalog`, `CatalogRow`, `GeoSlice` | today |
| The query engine | DuckDB, behind geocatalog's `[duckdb]` extra | today |
| GeoParquet in and out, and the STAC export | `geocatalog.storage`, `to_stac_collection` | today |
| Carriers to and from xarray, with CF `spatial_ref` | `GeoArray.to_xarray`, `from_xarray`, `geoarray.to_datatree` | today |
| A catalog-to-tree loader | `load_tree(catalog, slice_, group_by=…)` | proposed in #847 |
| Recipe identity | `pipekit_ops.saving.pipeline_hash`, `sha256_hex` | today |
| Package versions and the git commit | `pipekit_experiment.provenance` | today |
| A registry over six storage primitives | `_ModelRegistryBase` | today, private |
| A cache over a named store | `pipekit_ops.Cache`, `Store`, `store_scope` | today |
| A training dataset with a data version | `XarrayWindowDataset(store_version=…)`; `XarrayWindowDataTree` in #847 | today; proposed |

The gaps, each with the package that owns the concept:

- **Opening a repository from a URI, and the virtual chunk containers.** geocloud, which owns object storage and credentials (`AGENTS.md`, "Reuse before you write"). geocatalog calls it. pipekit-experiment does not, because pipekit stays below geotoolz; a geotoolz user opens the repository with it and hands the repository to pipekit-experiment (D12).
- **The Icechunk backend, the write half, virtual ingest, the product record, `publish` and the adapters.** geocatalog.
- **The CF convention in `WriteZarr`.** geoops.
- **The recipe stamp and the transactional registry.** pipekit-experiment.
- **A `close` on `Store`, called when `store_scope` exits.** pipekit-ops (F7).
- **An Icechunk `Store`.** geocloud, because pipekit stays below geotoolz and leaves carrier-aware stores to its sister packages (`_store.py`, module docstring).
- **A snapshot in a dataset's hash.** geopatcher, through `store_version` (D14).

## 7. Decisions

**D1: one repository per collection.** A collection is one product family, or one family of source scenes, with one access policy and one lifetime, such as `products/mf` for a site or a campaign. Its scenes and products are groups in the repository, and one snapshot pins all of them and their rows. The alternative, one repository per MGRS tile or orbit with a thin index across them, parallelises appends but loses the single snapshot that is the point of the design, and a query spans repositories. A collection whose node count would grow past what a commit can hold in memory (§4) is split by period (`…/2026`), not by tile, so each repository still answers a place-and-time query on its own. This settles the first part of #663.

**D2: the row lives on its group, and `meta/` is an index derived from the rows.** Each scene or product group carries its row as a JSON attribute, `geocatalog:row`, written in the same commit as its data. This is the record of truth. The `meta/` group holds one 1-D array per column (§8.1) and is the index queries read. A transaction commits twice: first the groups with their rows, rebased with the default conflict solver if another writer got there first (M2: disjoint groups rebase); then the rows appended to `meta/`, retried on a fresh session if it conflicts (M2: appends to shared arrays never rebase). Between the two commits, a reader of the first snapshot sees the new groups but no query returns them, which is the same as their not having been written yet. `reindex()` rebuilds `meta/` from the groups' rows, and repairs a crash between the two commits. Rows only in `meta/` were rejected because two writers can never both commit (M2). Rows only on the groups were rejected because a query would open every group, 60 times slower at 2 000 rows (M3). A GeoParquet file beside the repository was rejected because it brings back the first gap of §1. This settles the second part of #663.

**D3: queries read `meta/` into Arrow and filter with DuckDB.** `IcechunkGeoCatalog.query` reads the columns at its snapshot into an Arrow table and evaluates the predicate of §3 with DuckDB, which geocatalog already uses for GeoParquet. The table is cached per snapshot, since a snapshot never changes. For small collections without the `[duckdb]` extra, the same filter runs on geopandas in memory, as `InMemoryGeoCatalog` does today. A GeoParquet export (`to_geoparquet`) is derived on demand for tools outside the stack and is never edited. The note's alternative engine, zarr-datafusion-search, is an early prototype and adds a dependency for what DuckDB already does. This settles the third part of #663.

**D4: products first, sources later.** Icechunk collections start with products and derived collections, where the two-step write hurts today and the scale is small. Source-scene catalogs stay on GeoParquet and DuckDB until a source collection needs to be read as Zarr or versioned. Virtual ingest of sources (E) is built, but used per site or campaign, not for a mission's archive, until the node-count limit of §4 is lifted. Moving every source catalog on day one would take on that risk for no gain the current catalogs lack.

**D5: the write half is two protocols, and only one is transactional.** `GeoCatalogWriter.append(rows)` adds rows, and the DuckDB/GeoParquet backend implements it by wrapping `append_files`. `CatalogTransaction` writes carriers and their rows and makes them visible together on `commit()`, and only `IcechunkGeoCatalog` implements it, on `Repository.transaction`. A catalog that cannot make a write atomic does not pretend to: there is no `transaction()` on the GeoParquet backend. An exception inside the `with` block discards everything (M1).

**D6: one loader builds trees, and a scene per node is one of its groupings.** The note's `load_scenes` and #847's `load_tree` are the same function with a different grouping. `load_tree(catalog, slice_, group_by="id")` gives one node per row, each read on its own native grid, and `group_by="grid"` gives one node per grid as #847 proposes. A separate `load_scenes` would be a second reader with the same job. #666 is re-scoped to "`load_tree` reads `icechunk://` rows" and lands after #847's step 2.

**D7: Zarr stores carry the CF georeference, and `WriteZarr` writes it through geoarray.** `WriteZarr` writes the Dataset that `GeoArray.to_xarray` produces: named dims, `x` and `y` coordinates, and a `spatial_ref` coordinate with `crs_wkt` and `GeoTransform`, referenced by `grid_mapping`. The variable keeps the carrier's name, or `values` when it has none. The `crs` and `transform` group attributes are dropped outright, with no fallback reader, because no reader of them exists in the stack (F6) and the repo forbids compatibility shims (`AGENTS.md`). Every store this design writes, products and virtual scenes alike, opens with `GeoArray.from_xarray`.

**D8: virtual ingest adds the CF georeference, and refuses what does not virtualise.** `ingest_virtual` opens each file with VirtualiZarr and the parser for its format (`VirtualTIFF` for TIFF and COG, the HDF5 parser for NetCDF4), then adds what the parser does not give: the `spatial_ref` coordinate and `x` and `y` coordinates computed from the file's own georeference, and the band names. The note assumed the parser output was ready to read as a carrier. It is not: the variable is named `0`, has no coordinates and carries raw GeoTIFF tags (M4). A file whose tiles are not independent byte ranges is refused with an error that names `ingest` (real chunks) as the way out. The repository's virtual chunk containers are set from the URL prefixes of the ingested files, and readers authorise them through geocloud's credentials (M5).

**D9: a row names its data as `icechunk://<repository>@<snapshot>/<group>`.** The scheme carries the repository URI and the snapshot, so a `CatalogRow` taken out of its catalog still says which bytes it means. `open_catalog("icechunk://…")` selects the Icechunk backend, and `engine="icechunk"` selects it for any URI (F1). The URI is parsed, and the repository opened, by `geocloud.icechunk`, which owns object-store clients and credentials. geocatalog never builds an Icechunk storage object itself. A product row's `parent` is its source row's `filepath`, copied as it is, so the lineage of a product names the source repository and snapshot too, and still points at the bytes it was computed from after the source branch moves on.

**D10: one product record, with geocatalog's names, renamed only at the STAC edge.** `CORE_FIELDS` defines the record once (id, collection, filepath, geometry, start and end time, crs, and the `derived_from` lineage), and the GeoParquet schema, the SQL table and the STAC item are generated from it. geocatalog's names stay where geocatalog owns the storage, because they are already in a versioned on-disk schema (F2), and they are mapped to STAC names (`assets.data.href`, `start_datetime`, `proj:code`) only when a record is rendered as an item. The id is `<collection>/<group key>`, since geocatalog has no row id (F3). This settles the second part of #669.

**D11: one PostgreSQL, two schemas; your table is the catalog of record, and pgstac is a synced index.** The products table lives in a schema your application owns, created by its own migrations and mapped by geocatalog only for the core fields. pgstac, when STAC search is wanted, lives in its own schema in the same database, is written only through its functions (`upsert_items`), and holds nothing that cannot be rebuilt from the table. A second database would add a server for no separation that two schemas do not already give, and it would make the sync a cross-database copy. Only tagged snapshots are published, and publishing refuses a branch head. This settles the first part of #669.

**D12: the registry gains a transaction hook, and its `store` keeps its signature.** `_ModelRegistryBase` gets a `_transaction(message)` context manager that does nothing by default, and `store` and `tag` run inside it. `LocalModelRegistry` implements it as a temporary directory renamed into place. `S3ModelRegistry` keeps its documented guarantee with the tag written last. `IcechunkModelRegistry` implements it on `Repository.transaction`, and takes an opened `icechunk.Repository` rather than a URI: pipekit stays below geotoolz, so it cannot call `geocloud.icechunk`, and the caller opens the repository (with `geocloud.icechunk.open_repo` in the geotoolz stack). pipekit#237's sketch of `store(name, pipeline, weights=…, tag=…)` is not adopted: the Icechunk registry keeps `store(model_op, *, name, tags, weights)` so that it passes the shared registry tests unchanged (F9).

**D13: the recipe id stays `pipeline_hash`, and the stamp records the environment beside it.** `RecipeStamp` holds the pipeline hash, the registry URI, the package versions and a hash of the lock file. It takes the versions from `provenance()` (F8) instead of collecting them again. Folding the versions into the id was rejected, because every patch release would mint a new id for an unchanged recipe and old registry entries would stop matching. The stamp is written into product rows as flat attributes (`pipekit:pipeline_hash`, `pipekit:registry`, `pipekit:lock_hash`, `processing:software`), and geocatalog receives it as a plain mapping, so geocatalog never imports pipekit-experiment.

**D14: the snapshot enters a dataset's hash through `store_version`, not through a new dataset class.** The training datasets of the stack are geopatcher's `XarrayWindowDataset` and #847's `XarrayWindowDataTree`, and both already fold a `store_version` into their `content_hash`. `geocloud.icechunk.open_dataset(uri, ref)` returns the Dataset or DataTree together with the snapshot id it resolved, and that id is passed as `store_version`. pipekit#238's `SnapshotDataset` in pipekit-train was rejected: it would be a third dataset over Zarr, it would put an Icechunk dependency in pipekit-train, and it would not reach the windowed datasets the stack trains on. pipekit#238 is re-scoped to documenting the rule that a dataset with external state folds that state into its hash. `CachedDataset` needs no change, since it keys on its source's hash.

## 8. API proposal

The sketches follow the code-sketch standard. Names checked in the repositories at the pins are marked `today`, names this page adds are marked `proposed` with their decision, and calls into Icechunk and VirtualiZarr are marked with the versions of §5 in the pin list, not in each marker. The blocks were not run as written; the behaviour they rely on is what §5 measured.

### 8.1 The repository layout (D1, D2)

```text
s2-site-products.icechunk/
├── meta/                        # the index, R rows; every array (R,), one chunking
│   ├── key                      # str: the group path, e.g. products/mf/S2A_20260601_T30SYJ
│   ├── start_time               # datetime64[ms], naive UTC
│   ├── end_time                 # datetime64[ms], naive UTC
│   ├── geometry                 # variable_length_bytes: WKB footprint in EPSG:4326
│   ├── xmin, ymin, xmax, ymax   # float64: the footprint's bounds, for the filter
│   ├── crs                      # str: the group's native CRS
│   └── extras                   # str: JSON of the row's other fields
├── scenes/<id>/                 # a source scene: (band, y, x) + spatial_ref; real or virtual chunks
├── products/<algo>/<id>/        # a product, same convention
└── cubes/<name>/                # aligned L3 and L4 datasets
```

Every group under `scenes/` and `products/` carries its row as the attribute `geocatalog:row`, and its data follows the CF convention of D7. A `meta/` row maps onto `CatalogRow` as follows.

| `meta/` column | `CatalogRow` field |
|---|---|
| `key` | `filepath = "icechunk://<repository>@<snapshot>/<key>"` (D9) |
| `geometry` | `geometry`, decoded from WKB |
| `start_time`, `end_time` | `interval`, closed on both ends |
| `crs` | `extras["native_crs"]`; the row's `crs` is EPSG:4326, the CRS of `geometry` |
| `extras` | `extras`, decoded from JSON |

### 8.2 Opening a repository (geocloud, D9)

<!-- docs-check: skip -->
```python
# geocloud/icechunk.py
"""Icechunk repositories by URI, with the stack's credentials."""
import dataclasses

import icechunk


@dataclasses.dataclass(frozen=True)
class RepoRef:
    """A repository and the state of it a reader means.

    Args:
        uri: Where the repository lives, e.g. "s3://bkt/s2-site-products".
        ref: A branch, a tag or a snapshot id; None means "main".
    """

    uri: str
    ref: str | None = None


def parse_uri(uri: str) -> tuple[RepoRef, str]:
    """Split "icechunk://<repository>@<ref>/<group>" into a RepoRef and a group."""


def open_repo(uri: str, *, virtual_prefixes: tuple[str, ...] = ()) -> icechunk.Repository:
    """Open a repository with geocloud's credentials for its storage and for
    every virtual chunk container whose prefix is in virtual_prefixes."""


def resolve(repo: icechunk.Repository, ref: str | None) -> str:
    """The snapshot id a branch, a tag or an id names, now."""


def open_dataset(uri: str, ref: str | None = None, *, group: str | None = None):
    """The Dataset (or DataTree, when group is None) at ref, and the snapshot id
    it was read at, for a dataset's store_version (D14)."""
```

### 8.3 The read half (geocatalog, A, D3, D9)

Let R be the number of rows at the snapshot and K the number a query keeps. B and T are the slice's bounds and interval, as in §3.

<!-- docs-check: skip -->
```python
import geocatalog

# Shapes: R rows in meta/ at the snapshot; K ≤ R rows kept

# proposed (D9)
catalog = geocatalog.open_catalog("icechunk://s3://bkt/s2-site-products@main")
# keep(r) ⇔ g_r ∩ B ≠ ∅ ∧ [t₀_r, t₁_r] ∩ T ≠ ∅
# proposed (D3)
# R → K rows
june = catalog.query(site_june)
# today (geocatalog), on the Icechunk backend: proposed (A)
# → (K,) CatalogRow
rows = list(june.iter_rows())
# proposed (A)
# → str, the snapshot id every row of this catalog names
snapshot_id = june.snapshot
```

The backend is a frozen dataclass, like the other host-side objects of geocatalog. It holds the repository, the snapshot it reads and an optional boolean mask of kept rows, so a query returns a new catalog without reading anything new.

<!-- docs-check: skip -->
```python
# geocatalog/_src/backends/icechunk.py
"""A GeoCatalog whose rows are the meta/ index of an Icechunk repository."""
import dataclasses

import icechunk
import numpy as np
from jaxtyping import Bool


@dataclasses.dataclass(frozen=True)
class IcechunkGeoCatalog:
    """Catalog rows read from meta/ at one snapshot.

    Args:
        repo: The repository holding meta/, the scenes and the products.
        uri: Where the repository lives, used to build each row's filepath.
        snapshot: The snapshot id every read of this catalog names.
        keep: Rows kept by earlier queries; None keeps all R rows.
    """

    repo: icechunk.Repository
    uri: str
    snapshot: str
    keep: Bool[np.ndarray, "row"] | None = None

    def query(self, slice_=None, *, bounds=None, crs=None, time=None) -> "IcechunkGeoCatalog": ...
    def iter_rows(self, *, batch_size: int = 1024): ...
    def intersect(self, other, *, spatial_only: bool = False): ...
    def union(self, other): ...
    def at(self, ref: str) -> "IcechunkGeoCatalog": ...
    def transaction(self, *, branch: str = "main", message: str) -> "CatalogTransaction": ...
    def tag(self, name: str, snapshot_id: str) -> None: ...
    def reindex(self, *, branch: str = "main") -> str: ...
    def to_geoparquet(self, path: str) -> None: ...
```

`intersect` and `union` with a catalog of another backend return an in-memory catalog, as they do between the two backends today. `union` of two Icechunk catalogs of different repositories does the same, since no single snapshot names both.

### 8.4 The write half (geocatalog, B, D2, D5)

<!-- docs-check: skip -->
```python
# geocatalog/_src/base.py
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from geoarray import GeoArray


class GeoCatalogWriter(Protocol):
    """A catalog that can take new rows: GeoParquet (append_files) and Icechunk."""

    def append(self, rows: Sequence[CatalogRow]) -> None: ...


class CatalogTransaction(Protocol):
    """Carriers and their rows, visible together after commit (Icechunk only).

    Raises:
        CatalogConflictError: If the index commit still conflicts after its retries.
    """

    def put(
        self,
        key: str,
        carrier: GeoArray["band y x"],
        row: Mapping[str, Any],
        *,
        stamp: Mapping[str, str] | None = None,
    ) -> CatalogRow: ...

    def put_virtual(self, key: str, virtual: "xr.Dataset", row: Mapping[str, Any]) -> CatalogRow: ...

    def commit(self) -> str: ...

    @property
    def snapshot(self) -> str | None: ...


class CatalogConflictError(GeoCatalogError, RuntimeError):
    """A commit lost to another writer on the same branch and could not be retried."""
```

`put` writes the carrier as a CF Dataset under `key` (D7) and the row, with the stamp's fields merged in, as the group's `geocatalog:row` attribute. `commit` does the two commits of D2 and returns the snapshot id of the second, which `snapshot` also holds afterwards. Used as a context manager, the transaction commits on a clean exit and discards on an exception.

<!-- docs-check: skip -->
```python
# Shapes: S products in one transaction; per product 1 band on its own H × W grid

# proposed (B)
with catalog.transaction(branch="mf-v0.3", message="MF v0.3, site, June 2026") as transaction:
    for scene_id, enhancement in enhancements.items():
        # proposed (B)
        # → 1 row
        transaction.put(
            f"products/mf/{scene_id}",
            enhancement,
            # parent: the source row's filepath, pinned to its snapshot (D9); parents is built as in §8.11
            row={"algo": "mf", "parent": parents[f"scenes/{scene_id}"]},
            stamp=recipe.to_attrs(),
        )
# commit 1: S groups + their rows, rebased if needed; commit 2: S rows into meta/
# proposed (D2)
# → str
snapshot_id = transaction.snapshot
```

### 8.5 One node per scene (geocatalog, C, D6)

<!-- docs-check: skip -->
```python
import geoarray
from geocatalog import load

# Shapes: K rows kept; per scene C bands on its own H_k × W_k grid

# proposed (#847, D6), reading icechunk:// rows: proposed (C)
# K rows → K nodes, each on its row's native grid
scene_tree = load.load_tree(june, site_june, group_by="id")
# today (geoarray)
# K nodes → {node path: {variable: (C, H_k, W_k)}}
scenes = geoarray.from_datatree(scene_tree)
```

A row whose `filepath` is an `icechunk://` URI is read with `xr.open_zarr` on a read-only session at the row's snapshot and converted with `GeoArray.from_xarray`, so the slice's bounds are read on the scene's own grid and nothing is reprojected (M6).

### 8.6 One Zarr convention (geoops, D, D7)

```python
import geoops as gz

# Today:
# today (geoops)
# group attrs: crs = str(crs), transform = (a, b, c, d, e, f); array "values", no dims
write = gz.WriteZarr(store="s3://bkt/out.zarr", group="products/mf/S2A_20260601")
```

<!-- docs-check: skip -->
```python
# After:
# proposed (D7)
# Dataset = GeoArray.to_xarray(): dims (band, y, x), x and y coords, spatial_ref coord
write = gz.WriteZarr(store=session.store, group="products/mf/S2A_20260601")
```

`store` takes a URI, as today, or any Zarr store object, which is what lets a transaction hand its session's store to the operator. A URI store is written as plain Zarr with no Icechunk involved.

### 8.7 Virtual ingest (geocatalog and geocloud, E, D8)

Let N be the number of files ingested and $P_ n$ the number of tiles of file n.

<!-- docs-check: skip -->
```python
from geocatalog import build

# Shapes: N files; P_n tiles of file n; C bands per file

# proposed (D8)
# per file: open_virtual_dataset → (y, x) refs, P_n of them; add spatial_ref, x, y, band
# N files → N groups scenes/<id>/ and N rows, in one transaction
snapshot_id = build.ingest_virtual(
    catalog,
    urls,
    key=lambda url: f"scenes/{scene_id_from(url)}",
    row=extract_row,
    message="S2 L2A B12, site, June 2026",
)
```

The repository's configuration gets one virtual chunk container per URL prefix of the ingested files, so a later reader opens it with `geocloud.icechunk.open_repo(uri, virtual_prefixes=…)`. A file the parser cannot reference tile by tile raises `VirtualIngestError`, and `ingest` in `geocatalog.build` (proposed beside it) writes it as real chunks instead.

### 8.8 The product record and the product catalog (geocatalog, K, F, L, D10, D11)

<!-- docs-check: skip -->
```python
# geocatalog/_src/storage/record.py
import dataclasses

import pyarrow as pa


@dataclasses.dataclass(frozen=True)
class CoreField:
    """One core field: its column name, Arrow type, SQL type name and STAC path."""

    name: str
    arrow: pa.DataType
    sql: str
    stac: str


# proposed (D10)
CORE_FIELDS: tuple[CoreField, ...] = (
    CoreField("id", pa.string(), "text", "id"),
    CoreField("collection", pa.string(), "text", "collection"),
    CoreField("filepath", pa.string(), "text", "assets.data.href"),
    CoreField("geometry", pa.binary(), "geometry(geometry, 4326)", "geometry"),
    CoreField("start_time", pa.timestamp("ms"), "timestamptz", "properties.start_datetime"),
    CoreField("end_time", pa.timestamp("ms"), "timestamptz", "properties.end_datetime"),
    CoreField("crs", pa.string(), "text", "properties.proj:code"),
    CoreField("derived_from", pa.list_(pa.string()), "text[]", "links[rel=derived_from].href"),
)


@dataclasses.dataclass(frozen=True)
class ProductRecord:
    """One product: the core fields, its properties and its lineage links."""

    id: str
    collection: str
    filepath: str
    geometry: "shapely.Geometry"
    interval: "pd.Interval"
    crs: str
    properties: dict
    derived_from: tuple[str, ...] = ()

    def to_row(self) -> dict: ...
    def to_stac_item(self) -> "pystac.Item": ...
    @classmethod
    def from_stac_item(cls, item: "pystac.Item") -> "ProductRecord": ...
```

The SQL type is held as a name, so the record module imports neither SQLAlchemy nor GeoAlchemy. The `[postgis]` extra builds the SQLAlchemy table from `CORE_FIELDS` with `core_table(name, metadata)`, mapping only the core columns and one `properties` JSONB column; the application owns the table's DDL and any other columns (D11). Lineage is a core column, not a property: `derived_from` holds the snapshot-pinned `filepath`s of a product's inputs as a `text[]`, an upsert replaces it with the record's own list as it does every other core column, and `sync_to_pgstac` renders each entry as a `derived_from` link, so the links survive the table and can be rebuilt from it.

<!-- docs-check: skip -->
```python
# geocatalog/_src/storage/products.py
from collections.abc import Sequence
from typing import Protocol


class ProductCatalog(Protocol):
    """Where products are recorded, whatever the store."""

    def upsert(self, records: Sequence[ProductRecord]) -> int: ...
    def set_collection(self, collection: "pystac.Collection") -> None: ...
    def search(self, slice_: GeoSlice, **filters) -> GeoCatalog: ...
    def get(self, product_id: str) -> ProductRecord: ...
```

| Adapter | Extra | Writes with | Issue |
|---|---|---|---|
| `GeoParquetCatalog` | none | `append_files`, with an upsert by id | #671 |
| `PostGISCatalog` | `[postgis]` | `INSERT … ON CONFLICT (id) DO UPDATE` on the core columns | #672 |
| `PgstacCatalog` | `[stac]` | `pgstac.upsert_items` | #673 |
| `StacApiCatalog` | `[stac]` | the STAC API Transactions extension | #673 |

<!-- docs-check: skip -->
```python
from geocatalog import storage

# Shapes: R rows at the tag; S of them under products/mf/

# proposed (F)
products = storage.PostGISCatalog(engine, table="products")
# r_s = (id, g, [t₀, t₁], href at σ, properties, derived_from), s = 1 … S
# upsert(upsert(C, R), R) = upsert(C, R)
# proposed (F, D11)
# → S records upserted
published = storage.publish(
    catalog,
    products,
    tag="mf-v0.3-2026-06",
    prefix="products/mf/",
    collection_id="products-mf",
)
# proposed (L)
# → S items upserted into pgstac
synced = storage.sync_to_pgstac(engine, collection="products-mf")
```

`publish` refuses a branch head, resolves the tag to its snapshot, renders one record per row under `prefix` with its `filepath` pinned to that snapshot (D9), copies the row's `parent`, which is the source row's snapshot-pinned `filepath`, into `derived_from` unchanged and refuses one that names no snapshot, copies the stamp's fields into its properties, and upserts. `search` on every adapter returns a `GeoCatalog`, so a product found in the catalog loads with `load_tree` like any scene.

### 8.9 The recipe stamp and the registry (pipekit-experiment, G, H, D12, D13)

<!-- docs-check: skip -->
```python
# pipekit_experiment/_src/stamp.py
import dataclasses


@dataclasses.dataclass(frozen=True)
class RecipeStamp:
    """The recipe behind a product: its id, where it lives, what ran it.

    Args:
        pipeline_hash: The recipe id, pipekit_ops.saving.pipeline_hash(op).
        registry_uri: The registry that holds the recipe.
        versions: Package name to installed version, from provenance().
        lock_hash: sha256 of the lock file the run used, or None.
    """

    pipeline_hash: str
    registry_uri: str
    versions: dict[str, str]
    lock_hash: str | None

    def to_attrs(self) -> dict[str, str]: ...
    @classmethod
    def from_attrs(cls, attrs: dict[str, str]) -> "RecipeStamp": ...
```

<!-- docs-check: skip -->
```python
import geocloud.icechunk
import pipekit_experiment

# Shapes: P packages recorded

# h_R = SHA256(stable_json(state) ‖ 0x00 ‖ weights)
# proposed (D13), on pipeline_hash and provenance: today (pipekit)
recipe = pipekit_experiment.stamp(
    matched_filter,
    registry_uri="s3://bkt/recipes",
    packages=("radtrax", "geotoolz-ops", "pipekit-ops"),
    lockfile="pixi.lock",
)
# proposed (D9): the caller opens the repository with geotoolz's credentials
recipes_repo = geocloud.icechunk.open_repo("s3://bkt/recipes")
# proposed (H, D12)
registry = pipekit_experiment.IcechunkModelRegistry(recipes_repo, branch="main")
# today (pipekit-experiment), as one commit on this registry: proposed (D12)
# → str, the same hash on every backend
recipe_hash = registry.store(matched_filter, name="mf-v0.3")
```

The registry keeps today's layout (`<hash>/operator.json`, `<hash>/weights.bin`, `<hash>/metadata.json`, `_tags/<name>`) as one byte array per object, so the hashes and the load-time check are the same on every backend. Registry tags stay data inside the repository; Icechunk tags mark releases of the registry only.

### 8.10 The cache store and pinned training data (geocloud, geopatcher, I, J, D14)

<!-- docs-check: skip -->
```python
import geocloud.icechunk
import pipekit_ops

# Shapes: S scenes; C bands; H × W pixels

# proposed (I)
scene_cache = geocloud.icechunk.IcechunkStore("s3://bkt/cache", branch="mf", every=64)
# today (pipekit-ops)
cached_filter = pipekit_ops.Cache(matched_filter, store="scenes")
# today (pipekit-ops); close() on exit: proposed (F7)
with pipekit_ops.store_scope(scenes=scene_cache):
    for scene in scenes:
        # α̂ = tᵀ Σ⁻¹ (y − μ) / (tᵀ Σ⁻¹ t)
        # (C, H, W) → (1, H, W)
        enhancement = cached_filter(scene)
```

`IcechunkStore` writes a `GeoArray` value as a CF group (D7) and anything else as bytes, commits every `every` saves, and commits the rest in `close()`. `store_scope` calls `close()` on every store that has one when its block ends (a change to pipekit-ops, F7). Byte entries are pickles, so they load only from repositories the caller trusts, as with `DirectoryStore` today.

<!-- docs-check: skip -->
```python
import geocloud.icechunk
import geopatcher.integrations.train as gpt

# Shapes: T time steps; C bands; H × W pixels

# proposed (D14)
# → Dataset (T, C, H, W) lazy, and the snapshot id the ref resolved to
inputs, snapshot_id = geocloud.icechunk.open_dataset("s3://bkt/s2-cube", ref="train-2026-06", group="cubes/s2")
# today (geopatcher)
# h_D = SHA256(config ‖ σ)
dataset = gpt.XarrayWindowDataset(
    {"input": inputs, "target": targets},
    stencils,
    store_version=snapshot_id,
)
```

### 8.11 End to end: a month of matched-filter products

This is the methane analyst's story with every piece above. The matched filter is radtrax's (F10). For each pixel, y is its spectrum over C bands, μ the background mean, Σ the background covariance, t the methane target signature and α̂ the enhancement.

<!-- docs-check: skip -->
```python
import geocatalog
from geocatalog import load, storage
import geocloud.icechunk
import geoarray
import pipekit_experiment
import radtrax.geo

# Shapes: R rows; K scenes kept; C bands; H_k × W_k pixels per scene

# proposed (D9)
scenes_catalog = geocatalog.open_catalog("icechunk://s3://bkt/s2-site@main")
# proposed (A)
# R → K rows
june = scenes_catalog.query(site_june)
# proposed (D9)
# K rows → {group key: filepath pinned to the scenes' snapshot}
parents = {geocloud.icechunk.parse_uri(row.filepath)[1]: row.filepath for row in june.iter_rows()}
# proposed (C, D6)
# → K nodes
scene_tree = load.load_tree(june, site_june, group_by="id")
# today (geoarray)
scenes = geoarray.from_datatree(scene_tree)
# today (radtrax)
matched_filter = radtrax.geo.MatchedFilter(target=methane_target, fit_on_call=True)
# proposed (G, D13)
recipe = pipekit_experiment.stamp(matched_filter, registry_uri="s3://bkt/recipes", packages=("radtrax",), lockfile="pixi.lock")

# proposed (D9)
products_catalog = geocatalog.open_catalog("icechunk://s3://bkt/s2-site-products@main")
# proposed (B)
with products_catalog.transaction(branch="mf-v0.3", message="MF v0.3, June 2026") as transaction:
    for node_path, carriers in scenes.items():
        scene = carriers["reflectance"]
        # α̂ = tᵀ Σ⁻¹ (y − μ) / (tᵀ Σ⁻¹ t)
        # (C, H_k, W_k) → (1, H_k, W_k)
        enhancement = matched_filter(scene)
        # proposed (B)
        transaction.put(f"products/mf{node_path}", enhancement, row={"algo": "mf", "parent": parents[f"scenes{node_path}"]}, stamp=recipe.to_attrs())
# proposed (B)
products_catalog.tag("mf-v0.3-2026-06", transaction.snapshot)
# proposed (F)
products = storage.PostGISCatalog(engine, table="products")
# proposed (F)
storage.publish(products_catalog, products, tag="mf-v0.3-2026-06", prefix="products/mf/", collection_id="products-mf")
```

| Concern | Today | After |
|---|---|---|
| Where the index lives | a GeoParquet file beside the data | `meta/` inside the repository, rebuilt from the groups' rows |
| Registering a product | `write_cog`, then `append_files`: two steps | `put`, then one transaction |
| A crash halfway | files with no rows, or rows with no files | nothing visible; the branch is unchanged |
| Two writers at once | the last write wins, silently | the second rebases its groups and retries its index rows |
| Pinning a training set | copy the Parquet file and hope the files stay | the snapshot id, as `store_version` |
| Reading a scene | open one file per row | read Zarr chunks, real or virtual |
| Which recipe made a product | not recorded | `pipekit:pipeline_hash` on its row and its record |
| Finding last month's products | list a folder | `products.search(site)`, which returns a `GeoCatalog` |

## 9. Plan

Each step is one PR, with its gate as the test that must pass. Steps in different repositories can run in parallel where their blockers allow.

1. **fix(ops): `WriteZarr` writes the CF georeference** (D, #667). Gate D1: `WriteZarr` output opens with `GeoArray.from_xarray` with an equal CRS and a transform equal to 1e-9, for a URI store and for a store object. No blockers.
2. **feat(cloud): `geocloud.icechunk`** (`open_repo`, `parse_uri`, `resolve`, `open_dataset`, behind an `[icechunk]` extra). Gate: a repository on an in-memory store and one on local disk open by URI, and a virtual container prefix is authorised with geocloud's credentials. No blockers. This step is not in the issues yet; it is filed with this page's follow-ups.
3. **feat(catalog): `IcechunkGeoCatalog`, the read half** (A, #664). Gate A1: on the same rows, `IcechunkGeoCatalog.query` and `DuckDBGeoCatalog.query` return the same keys for 100 random slices, including slices in another CRS. Blocked by step 2.
4. **feat(catalog): the write half** (B, #665). `GeoCatalogWriter` on both backends, `CatalogTransaction` and `reindex` on Icechunk. Gates: B1, a transaction that raises leaves the branch at its old snapshot with no new group or row (M1); B2, after ten later commits the first snapshot returns the same rows and bit-identical arrays; B3, two writers on one branch both land, and `meta/` holds both rows (M2); B4, a crash between the two commits is repaired by `reindex`. Blocked by steps 1 and 3.
5. **feat(catalog): `load_tree` reads `icechunk://` rows** (C, #666, re-scoped by D6). Gate C1: each node of `group_by="id"` equals a direct read of its scene bit for bit, and `from_datatree` gives a grid equal to the source's. Blocked by #847's step 2 and step 3 here.
6. **feat(catalog): `ingest_virtual`** (E, #668). Gate E1: a virtual scene group reads bit-identical to its source COG on every band (M4), opens with `GeoArray.from_xarray`, and a JPEG 2000 file is refused. Blocked by steps 1 and 4.
7. **feat(catalog): `CORE_FIELDS` and `ProductRecord`** (K, #670). Gate K1: a record written as a row, exported to GeoParquet, rendered as a STAC item and read back keeps every core field. No blockers.
8. **feat(catalog): `ProductCatalog`, `publish` and the GeoParquet adapter** (F, #671). Gates: F1, dropping a collection and publishing every tag again gives the same ids, geometries, hrefs and links; F2, a publish that fails after the commit leaves the repository valid, and a rerun gives the catalog an uninterrupted run gives. Blocked by steps 4 and 7.
9. **feat(catalog): `PostGISCatalog`** (#672), then **`PgstacCatalog` and `StacApiCatalog`** (#673), then **`sync_to_pgstac`** (L, #674). Gates: F3, `search` over the site returns rows whose `filepath`s open the same groups `load_tree` reads, on every adapter; L1, after a sync, a pgstac search returns the same ids as a PostGIS query, and a second sync changes no row. Blocked by steps 7 and 8.
10. **feat(experiment): `RecipeStamp` and `stamp`** (G, pipekit#235, adjusted by D13). Gates: G1, the recipe loaded by hash and run on the inputs at their snapshot reproduces the product bit for bit; G2, `pipeline_hash(loads(dumps(op))) == pipeline_hash(op)` for every operator of the recipe. No blockers.
11. **feat(experiment): the registry's transaction hook** (H, pipekit#236), then **`IcechunkModelRegistry`** (pipekit#237, adjusted by D12). Gates: H1, the shared registry tests pass unchanged on all three backends with equal hashes; H2, a store that raises after `operator.json` leaves the branch unchanged and the hash unknown. The second is blocked by the first.
12. **feat(ops): `Store.close` and `store_scope` calls it** (pipekit-ops, F7), then **feat(cloud): `IcechunkStore`** (I, #675). Gates: I1, one run gives the same hits, misses and outputs with `DirectoryStore` and `IcechunkStore`, and a cached `GeoArray` reads back with an equal grid; I2, a new process bound to the same branch hits every entry the first saved. Blocked by steps 1 and 2.
13. **docs(train): pin a training set to a snapshot** (J, pipekit#238 re-scoped by D14). Gate J1: `content_hash` changes when the snapshot or the config changes, and only then. Blocked by step 2.

Changes to the existing issues that this page asks for, made when it is accepted:

- [geotoolz#663](https://github.com/jejjohnson/geotoolz/issues/663) and [#669](https://github.com/jejjohnson/geotoolz/issues/669): record D1 to D3 and D10, D11 as their decisions and close them.
- [geotoolz#666](https://github.com/jejjohnson/geotoolz/issues/666): re-scope from `load_scenes` to `load_tree` reading `icechunk://` rows (D6), blocked by #847's step 2.
- [geotoolz#667](https://github.com/jejjohnson/geotoolz/issues/667): add that `store` takes a store object as well as a URI (D7).
- [geotoolz#668](https://github.com/jejjohnson/geotoolz/issues/668): add the CF georeference step and the refusal of formats that do not virtualise (D8).
- [pipekit#235](https://github.com/jejjohnson/pipekit/issues/235): take versions from `provenance()` (F8), and fix the paths of F9.
- [pipekit#237](https://github.com/jejjohnson/pipekit/issues/237): keep today's `store` signature (D12).
- [pipekit#238](https://github.com/jejjohnson/pipekit/issues/238): re-scope to the `store_version` rule and its docs (D14).
- New: `geocloud.icechunk` (step 2), and `Store.close` in pipekit-ops (step 12).

## 10. Open questions

1. **Where the threshold for splitting a collection by period sits.** D1 splits a collection by period when its node count gets too large, but the limit depends on icechunk#2449 and on the memory of the machine that commits. Recommendation: measure commit memory against node count on the first real collection, and write the threshold into `IcechunkGeoCatalog`'s docs, not into code, until it is stable.
2. **Whether `meta/` should be chunked for skipping.** D3 reads the whole index into Arrow. A collection of a few hundred thousand rows would read tens of megabytes per query. Recommendation: keep one chunk until a real collection needs more, then sort rows by time and Hilbert key, as `build_raster_catalog` does, and chunk so that a chunk acts like a Parquet row group.
3. **Whether the row attribute name is namespaced.** `geocatalog:row` is a new attribute name in every group. Recommendation: keep the prefix, as the STAC Zarr convention namespaces its keys, and record the attribute in `docs/catalog/schema-versions.md` as part of #847's schema v2 rather than a separate bump.
4. **Who expires snapshots.** Expiry and garbage collection free space but can break records and pinned training sets. Recommendation: nothing in the stack expires snapshots automatically; a maintenance command that refuses to expire any snapshot a tag names comes later, with its own design.
5. **Whether `publish` should also accept a branch for private use.** D11 refuses branch heads. Recommendation: keep the refusal; a private dry run publishes to a GeoParquet catalog from a tag on a scratch branch, which is cheap.

## 11. References

- Icechunk documentation, [icechunk.io](https://icechunk.io/), and the Python API of icechunk 2.4.1 (`Repository.transaction`, `Session.commit`, `BasicConflictSolver`, `VirtualChunkContainer`).
- [icechunk#2449](https://github.com/earth-mover/icechunk/issues/2449): commit peak memory is O(total nodes in store).
- VirtualiZarr documentation, [virtualizarr.readthedocs.io](https://virtualizarr.readthedocs.io/), and [virtual-tiff](https://virtual-tiff.readthedocs.io/).
- The [Zarr v3 specification](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html), the [STAC specification](https://stacspec.org/) and the [CF conventions](https://cfconventions.org/) on grid mappings.
- "Level 2 Data Collections in Zarr", CNG Forum 2026 (T. Nicholas and S. Harkins), as summarised by the Level 2 collections note.
- geostack background pages and design notes, linked in the header, at geostack `94a8850`.
- Code read at geotoolz `bbbd9545`, pipekit `70d19b1` and radtrax `8c49ff1`.
