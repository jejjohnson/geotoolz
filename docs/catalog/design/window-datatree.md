# Design: training windows over a DataTree (`XarrayWindowDataTree`)

**Status:** Proposed, 2 Dec 2026
**Author:** jejjohnson, with Claude
**Affects:** `geocatalog`, `geopatcher`
**Builds on:** pipekit-train's design for what the loop reads, [pipekit#364](https://github.com/jejjohnson/pipekit/pull/364)

geopatcher's training dataset, `XarrayWindowDataset`, reads windows from exactly two sources, an input and a target, and each source is one `xarray.Dataset` on one grid. Training data in the stack rarely looks like that. A Sentinel-2 scene has bands at 10 m, 20 m and 60 m, a meteorological field comes on a 0.25° grid, and a forecast archive holds one producer per grid. This page proposes a window dataset over an `xarray.DataTree` with one node per grid, a loader in geocatalog that builds that tree from a catalog by grouping its rows by CRS and resolution, and a union and an intersection for combining several trees. The dataset is a `TrainingDataset` that pipekit-train batches itself, and its block reader is an iterable of batches that `TrainingLoop` reads as given (pipekit#364), so it trains like any other dataset.

## 1. Motivation

Today a user with sources on several grids has two choices, and neither is good.

- **Resample everything onto one grid first.** This throws away the native resolution of the finer sources, or inflates the coarser ones, and it writes a second copy of the archive.
- **Write their own dataset.** This repeats the sampling, splitting, hashing and block-reading work that `XarrayWindowDataset` already does.

The pieces of a better path already exist on `main`.

- `XarrayWindowDataset`'s readers are not limited to two sources. Its per-example reader (`_PytreeSource`) and its block reader (`training_iterator`) take a dict of any number of sources; only the constructor and the collate step fix the keys to `input` and `target` (§5, M3).
- geocatalog already builds a `DataTree` in one place: `load_states(group_by="producer")` gives one leaf per producer, each on its own grid, and refuses rows on different grids when `group_by` is not given.
- geocatalog already combines catalogs: `GeoCatalog.union` concatenates two catalogs' rows, and `GeoCatalog.intersect` keeps the rows whose footprints and times overlap the other catalog's.
- geopatcher already maps a window on one grid onto another: `MatchedField` turns a primary chip into its footprint and reads each secondary over that footprint on its own grid.

What is missing is the thread between them: a catalog that knows each file's grid, a loader that groups files by grid into a tree, a dataset that reads windows from every node of the tree, and a way to say whether a sample needs every node or only some.

## 2. User stories

- **The multi-resolution emulator builder.** Someone trains a model on Sentinel-2 bands at their native 10 m and 20 m with ERA5 fields at 0.25° as targets. They want each node read at its own resolution, the samples restricted to the days that all three cover, and the block reader for a store of several terabytes.
- **The catalog-first user.** Someone has a geocatalog over a folder of GeoTIFFs in two UTM zones and one geographic grid. They query an area and a time range and want a tree with one node per CRS and resolution, ready to train on, without writing a loader.
- **The sensor combiner.** Someone has a tree for one geostationary satellite and a tree for another, which overlap in time but not every day. For one experiment they want only the times both observed (an intersection); for another, every time either observed, with a mask that says which node is missing (a union).
- **The forecast user.** Someone loads forecast states from three producers with `load_states(group_by="producer")` and wants to train on all three as inputs, each on its own grid.

## 3. Background maths

**Nodes and samples.** A tree has K leaf nodes. Node k has a coordinate along the sample dimension (time, by default) and a stencil, the offsets of a window relative to its origin. An origin o is valid for node k when every point of the window starting at o falls on the node's coordinate; call that set of valid origins $\mathcal{O}_ k$. Today's dataset takes the intersection over its two sources. The tree dataset offers both joins:

```math
\mathcal{O}^{\mathrm{inner}} = \bigcap_ {k=1}^{K} \mathcal{O}_ k
```

```math
\mathcal{O}^{\mathrm{outer}} = \bigcup_ {k=1}^{K} \mathcal{O}_ k
```

```math
m_ k(o) = \mathbf{1}[o \in \mathcal{O}_ k]
```

Here $m_ k(o)$ says whether node k has a window at origin o. Under the outer join a sample at origin o carries, for each node, the window when $m_ k(o) = 1$ and a filled window with an all-false presence mask when $m_ k(o) = 0$, so every sample has the same structure and the same shapes.

**Windows that keep their shape.** A batch stacks samples, so each node's window must have the same shape at every origin. Along time this holds as long as each node's coordinate is regular, which `valid_origin_points` already checks. In space it holds only for some pairs of grids. Take a reference node with pixel size Δ and a chip of h × w pixels whose corner sits at pixel (i, j). On a node with the same CRS, pixel size Δ′ and the same origin, the chip covers

```math
h' = \frac{h \Delta}{\Delta'}
```

```math
i' = \frac{i \Delta}{\Delta'}
```

pixels starting at row i′, with the same for the columns. The window has a fixed shape at every anchor when h′ and i′ are whole numbers for every anchor the sampler can choose, which is the case when Δ′ is a whole multiple of Δ, the anchor stride divides by Δ′/Δ, and the origins are aligned. Call such grids nested. A footprint read on a grid that is not nested is rounded outward, and its shape changes from anchor to anchor (§5, M2). Across CRSs the footprint is a reprojected polygon, and no fixed window exists without resampling.

## 4. Background numerics: what reads what

The two read paths of `XarrayWindowDataset` stay as they are, generalised from two keys to the node paths of a tree.

| Path | Today | With a tree |
|---|---|---|
| Per-example | `_PytreeSource` of `_XarraySliceSource`s, one per key | one per node path |
| Block reader | `training_iterator(source, stencils, origins, …)` | the same call, with a dict over node paths |
| Origins | `_intersect_valid_origins` over two keys | inner or outer join over K nodes |
| Collate | `_collate_pair`: input and target | one array per node, grouped by role |

A node's whole spatial extent is read with each window, as today; spatial chips are a later step (§9).

## 5. What was measured and what was read

One script, run against `main` at geotoolz-catalog 0.9.0 and geotoolz-patcher 0.16.1 with xarray 2026.4.0, on toy rasters and Datasets of at most 1,024 × 1,024 pixels.

| Check | Result |
|---|---|
| M1. A raster catalog of three 64 × 64 GeoTIFFs: two in EPSG:32630 at 10 m and 20 m, one in EPSG:4326 at 0.005°, built with and without `crs=` | with `crs="EPSG:4326"`, every row's `crs` column reads `EPSG:4326`; without it, `EPSG:32630`, `EPSG:32630` and `EPSG:4326`; no row records a transform or a pixel size |
| M2. `MatchedField`'s footprint mapping of a 64 × 64 chip on a 10 m grid, at 40 anchors on a 16-pixel stride | 20 m grid: always 32 × 32; 60 m grid: 11 × 11 or 12 × 12; EPSG:4326 at 0.005°: 2 × 2 to 3 × 3 |
| M3. A three-node tree (`/era5`, `/s2/r10m`, `/s2/r20m`, at 4, 16 and 8 pixels square) given to `XarrayWindowDataset`, and to its readers directly | the constructor raises `ValueError` (keys must be `input` and `target`); `_PytreeSource` and `training_iterator` read all three, keyed by node path, each at its own size |
| M4. The same nodes on daily axes: `/s2/r10m` 100 days from day 0, `/s2/r20m` 110 days from day 10 and `/era5` 70 days from day 20, with a 3-day stencil | valid origins days 0–97, 10–117 and 20–87 (98, 108 and 68 per node); inner join 68 (days 20–87); outer join 118 (days 0–117) |
| M5. Combining two `DataTree`s | `DataTree.from_dict({"/s2": a, "/met": b})` mounts both under new names; `a.__or__(b)` raises `TreeIsomorphismError`, because a `DataTree`'s union and intersection operators are element-wise over trees of the same shape |

M1 means the catalog cannot group files by grid today: the 10 m and 20 m Sentinel-2 files have identical rows, and with `crs=` even the native CRS is lost. M2 is why spatial chips need nested grids (§3). M3 is why the tree dataset is mostly a change to the constructor and the collate step. M5 is why the union and intersection of trees are a named function and a join, not a `DataTree`'s own operators.

The script is `datatree_spike.py`. It is not in the repo; the tests of §9 assert the same facts.

Five findings come from reading the code on `main`:

- **F1. The catalog does not know a file's grid.** The raster builder records the footprint, the time interval and one `crs` string per row (M1). `load_states` checks grids only after it has read the files.
- **F2. The two-source limit is only at the edges.** `_LEAVES = {"input", "target"}` is checked in `XarrayWindowDataset.__init__`, and `_collate_pair` reads those two keys. Everything between them is keyed by an arbitrary dict (M3).
- **F3. `load_states` is the pattern to generalise.** It sorts the rows, groups them by a column, stacks each group and returns `DataTree.from_dict({f"/{name}": …})`; a group name may not contain `/`.
- **F4. Catalog `intersect` is one-sided.** It returns rows of `self`, clipped to where `other` overlaps; the rows of `other` are not in the result. An intersection of two sources therefore needs both `a.intersect(b)` and `b.intersect(a)`.
- **F5. The block reader takes its shard from JAX.** `build_batch_iter` shards by `jax.process_index()` even without a `ShardingSpec`, and batches B windows per host ([geotoolz#848](https://github.com/jejjohnson/geotoolz/issues/848)). The tree dataset takes its shard as an argument instead.

## 6. What it builds on

| Need | Upstream name | State on `main` |
|---|---|---|
| Training data the loop accepts | a `TrainingDataset`, or any iterable of batches (pipekit-train) | released in pipekit-train 0.4.0 (pipekit#404) |
| Windows along time | `TimeStencil`, `valid_origin_points`, `build_sampling_slices` (`geopatcher.temporal.stencils`) | today |
| Readers over a dict of sources | `_PytreeSource`, `training_iterator` (`geopatcher._src.xreader`) | today, private |
| A training dataset over two sources | `XarrayWindowDataset` (`geopatcher.integrations.train`) | today |
| Rows of a catalog, unions and intersections | `GeoCatalog.iter_rows`, `geocatalog.union`, `geocatalog.intersect` | today |
| A tree built by grouping rows | `load_states(group_by=…)` (`geocatalog.states`) | today, state catalogs only |
| Loading rows onto a grid | `load_raster_timeseries(catalog, slice_)` (`geocatalog.load`), `GeoSlice.to_crs`, `GeoSlice.align` | today |
| GeoArrays to and from a tree | `geoarray.to_datatree`, `geoarray.from_datatree` | today |
| A window on one grid read on another | `MatchedField` and its footprint mapping (`geopatcher.matched`) | today |
| The grid of each file in the catalog | | not built (F1) |

The gaps, each with its owner:

- **Grid columns in the catalog.** Owner: geocatalog (step 1).
- **`load_tree`.** Owner: geocatalog (step 2).
- **`XarrayWindowDataTree`, with both joins.** Owner: geopatcher (steps 3 and 4), on pipekit-train 0.4.0 or later.
- **Spatial chips over nested grids.** Owner: geopatcher (step 5).

## 7. Decisions

- **D1: the dataset takes a `DataTree`, one leaf per grid, and a new class reads it.** `XarrayWindowDataTree` lives next to `XarrayWindowDataset` in `geopatcher.integrations.train`. The alternative, widening `XarrayWindowDataset` to accept a tree, changes the meaning of its `source` argument and its hash for every existing user. `XarrayWindowDataset` stays as it is; once the tree class exists it is reimplemented on it with its hash unchanged, and a test pins that.
- **D2: roles name node paths.** `input=` and `target=` each take node paths or subtree paths, and a sample is `({path: window}, {path: window})`, which pipekit-train batches leaf by leaf. The alternative, returning the whole tree as one dict, does not fit the `(input, target)` sample of the contracts.
- **D3: the join is a constructor argument.** `join="inner"` (the default, today's behaviour) keeps the origins every node covers; `join="outer"` keeps those any node covers and adds a presence mask per node (§3). The names follow xarray's `join`.
- **D4: a combined tree is a union of node sets, and the join decides the samples.** A new `combine_trees(**trees)` in `geocatalog.load` mounts each tree under its name (M5). A union of two sources is the combined tree with `join="outer"`, and an intersection is the same tree with `join="inner"`. Before a tree is built, `geocatalog.union` and `geocatalog.intersect` do the same on rows, with the one-sidedness of F4.
- **D5: the catalog records each file's native grid.** The raster and xarray builders add `native_crs` and `native_transform` (six floats) to every row, whatever `crs=` the catalog is built in. They become reserved columns in schema v2, with a migration that fills them by opening each file, as v1 did for the state columns. `load_tree(group_by="grid")` groups by them, so files of one grid become one node, named `/<CRS>/<pixel size>` (for example `/EPSG:32630/10m`).
- **D6: spatial chips only over nested grids.** A chip is defined on a reference node and mapped to each other node by footprint, with `MatchedField`'s mapping. The dataset refuses a tree whose grids are not nested with the reference (§3), and the error names the way out: put the node on a nested grid first with a coregistration operator. The alternative, resampling inside the dataset, hides a modelling choice in the loader and gives windows whose shape changes from anchor to anchor (M2).

## 8. API proposal

### 8.1 Grid columns and `load_tree` (geocatalog, D4 and D5)

```python
# Shapes: K = nodes; T_k = time steps of node k; C_k = bands; H_k × W_k = pixels

# today (geocatalog), with native_crs / native_transform added per row: proposed (D5)
catalog = build_raster_catalog(paths, filename_regex=..., crs="EPSG:4326")

# proposed (D5)
# one node per (native_crs, native_transform pixel size), each loaded on its own grid:
#   slice_k = slice_.to_crs(native_crs_k) at the node's pixel size, aligned to its origin
#   node_k  = load_raster_timeseries(rows_k, slice_k)        (T_k, C_k, H_k, W_k)
tree = load_tree(catalog, slice_, group_by="grid")
# → DataTree: /EPSG:32630/10m, /EPSG:32630/20m, /EPSG:4326/0.25deg

# proposed (D4)
# mounts each tree under its name; a path that occurs in both trees is an error
both = combine_trees(goes=goes_tree, himawari=himawari_tree)
```

`group_by` also takes any row column, or a tuple of them (`("sensor", "grid")`), which nest in that order. `load_tree` sits in `geocatalog.load` behind the `[xarray-raster]` extra and reuses `load_raster_timeseries` and `geoarray.to_datatree`, so it adds no reader of its own.

### 8.2 `XarrayWindowDataTree` (geopatcher, D1 to D3)

```python
class XarrayWindowDataTree(TrainingDataset):          # proposed (D1)
    def __init__(
        self,
        tree: xarray.DataTree,
        stencils: Mapping[str, Stencil],               # node or subtree path → stencil
        *,
        input: Sequence[str],                          # node or subtree paths (D2)
        target: Sequence[str],
        join: Literal["inner", "outer"] = "inner",     # D3
        sample_dim: str = "time",
        store_version: str,
        block_reader: bool = False,
        split_guard: int | None = None,
        seed: int = 0,
        split: Split = "train",
    ) -> None: ...

    def __len__(self) -> int: ...
    # ({path: (T_w, C_k, H_k, W_k)}, {path: …}); under join="outer" each path also has
    # a presence flag m_k(o) in the sample's "mask" entry
    def __getitem__(self, index: int) -> Sample: ...
    # global batch; batch_size // count windows per host, as geotoolz#848 proposes
    def block_batches(self, batch_size: int, seed: int, shard: tuple[int, int] = (0, 1)) -> Iterator[Sample]: ...
    def with_split(self, split: Split) -> XarrayWindowDataTree: ...
    def content_hash(self) -> str: ...
```

A stencil given for a subtree path applies to every node under it, and a node with no stencil is an error. `block_batches` returns the block reader's batches, with the shard given explicitly (F5). Without it, the dataset is indexable and pipekit-train's own batcher reads it. The block reader is built on Grain, so geopatcher's `[train]` extra lists Grain itself. The hash covers the store version, each node's view and stencil, the roles, the join and the origins.

## 9. Plan

Each step is one PR. Steps 1 and 2 are in geocatalog and can start now. Steps 3 to 5 build on pipekit-train 0.4.0, which takes any iterable of batches, and start after [geotoolz#848](https://github.com/jejjohnson/geotoolz/issues/848) fixes the block reader's shard.

1. **feat(catalog): record each file's native grid.** `native_crs` and `native_transform` on every row of the raster and xarray builders, schema v2 and its migration. Test: the three files of M1 get three distinct grids whatever `crs=` is, and a v1 catalog migrates.
2. **feat(catalog): `load_tree` and `combine_trees`.** Grouping by grid and by any row columns, one node per group on its own grid. Test: the files of M1 give three nodes named by CRS and pixel size, each with the shape of a direct `load_raster_timeseries` call, and `combine_trees` refuses a repeated path.
3. **feat(patcher): `XarrayWindowDataTree` with the inner join.** Roles, stencils by path, both read paths and `block_batches`. Test: the tree of M3 gives 68 samples (M4) on both read paths, with every node at its own size, and a tree of two nodes named `input` and `target` gives the same windows and origins as `XarrayWindowDataset`.
4. **feat(patcher): the outer join.** Presence masks and filled windows. Test: the tree of M4 gives 118 samples, and the masks match the per-node origin sets.
5. **feat(patcher): spatial chips over nested grids.** A reference node, a chip size and a stride; the mapping of `MatchedField`; the nesting check. Test: a chip on the 10 m node of M2 reads 32 × 32 on the 20 m node at every anchor, and the 60 m node is refused with an error that names coregistration.

Later, once the five land: `XarrayWindowDataset` reimplemented on the tree class with its hash unchanged (D1), and a how-to page that goes from a catalog query to a training run.

## 10. Open questions

1. **Reserved columns or plain extras for the grid (D5).** Reserved columns need schema v2 and a migration that opens every file, but `group_by="grid"` can then rely on them. Plain extras need no migration, but an older catalog has no grid and `load_tree` would have to open files to group them. Recommendation: reserved columns.
2. **Node names.** `/<CRS>/<pixel size>` is readable but long, and two grids with the same CRS and pixel size but different origins would share a name. Recommendation: add the origin to the name only when two such grids occur.
3. **Where `combine_trees` lives.** It needs only xarray, so it could sit in geopatcher next to the dataset instead of in geocatalog. Recommendation: geocatalog, next to `load_tree`, since both make the trees the dataset reads.

## 11. References

- xarray `DataTree`, including `from_dict` and the `join` argument of `xarray.align`: <https://docs.xarray.dev/en/stable/user-guide/hierarchical-data.html>
- [Query → matchup → patch](query-matchup.md): `MatchedField`, its footprint mapping, and the catalog's union and intersection.
- [Exact grid alignment](exact-grid-alignment.md): `GeoSlice.align` and `is_grid_aligned`, which the nesting check of D6 reuses.
- [patcher decisions](../../patcher/decisions.md), ADR-003 (`MatchedField` is a composite `Field`) and ADR-013 (a batch of patches is one `GeoArray`).
- pipekit-train's design for what the loop reads: [pipekit#364](https://github.com/jejjohnson/pipekit/pull/364).
