# Design: Icechunk 3 collections — the repository indexes itself

**Status:** Accepted, 14 Dec 2026, with the owner's decisions in §7.1
**Author:** jejjohnson, with Claude
**Affects:** `geocatalog` (workstreams A, B and E, re-scoped), `geocloud.icechunk`, `geoops.WriteIcechunk`; geopatcher's training datasets
**Builds on:** [Collections that live with their data](icechunk-collections.md) (5 Dec 2026, decisions D1 to D14), and Earthmover's preview post [Icechunk data collections](https://earthmover.io/blog/icechunk-data-collections-preview/)
**Pins:** icechunk branch `ic3` at [`8bae02b`](https://github.com/earth-mover/icechunk/tree/8bae02b55e2a4dbf3f1349f592bbcf62cd3975b2) (10 Dec 2026), geotoolz `main` at `7203b07`
**Re-scopes:** [geotoolz#664](https://github.com/jejjohnson/geotoolz/issues/664) (the read half) and [geotoolz#665](https://github.com/jejjohnson/geotoolz/issues/665) (the write half), neither of which has code yet

## 0. Summary

Icechunk 3, now in preview, adds what the 5 Dec design had to build around Icechunk 2: indexes over node attributes, kept in the same commit as the data, and queried by the repository itself.
The 5 Dec design kept each row on its group as the record of truth (D2), and that choice carries over unchanged.
What it built on top of that record — a `meta/` index of column arrays, a second commit to append to it, `reindex()` to repair a crash between the two, and a DuckDB scan of the whole index on every query (D2, D3) — is what Icechunk 3 replaces.

This page proposes:

- **One commit per transaction.** The group, its row and the index entries land together, so `meta/`, the second commit and `reindex()` are dropped (D15).
- **A query that the repository answers.** A selective prefilter on a spatial cell key and on start time runs as one `session.query`, and geocatalog refines the few records it returns exactly (D16, D18, D19).
- **A small, fixed set of indexes, declared by geocatalog**, created once on `main` (D17).
- **Parallel campaign writes** through detached sessions and one batch merge, instead of N commits racing for a branch (D21).
- **A version-neutral backend now, the native index later.** geocatalog builds the read and write halves against the row attribute today, with an Icechunk 2 strategy that walks the groups. The Icechunk 3 strategy switches on when Icechunk 3 is released and passes the gates of §9 (D22, D23).

What does not change: one repository per collection (D1), products before sources (D4, re-measured), the transactional protocol living only on Icechunk (D5), `load_tree` (D6), the CF convention (D7), virtual ingest (D8), the `icechunk://` row URI (D9), the product record and the PostgreSQL catalog (D10, D11), the registry and the recipe stamp (D12, D13), and the snapshot in a dataset's hash (D14, extended by D24).

The preview is not a release.
Earthmover say the on-disk format may change every few days and that repositories written with it may not open in later builds, and they recommend Icechunk 2 for anything that must persist.
Nothing in this page writes an Icechunk 3 repository anywhere persistent until that changes (D23).

![Before and after: the 5 Dec design on Icechunk 2 writes groups, then appends their rows to meta/ in a second commit, and answers a query by scanning meta/ with DuckDB; on Icechunk 3 the groups, rows and index deltas are one commit, and a query is one session.query followed by an exact refine.](../../assets/diagrams/icechunk3-collection.png)

## 1. Motivation

### 1.1 What Icechunk 3 adds

From the preview post, and from the `ic3` branch at the pin:

- **Indexes over attributes and array metadata.** `Session.create_index(name, value_type, selector, *, where, transforms, strict, index_missing)` declares a B-tree index over a JSON Pointer into each node's attributes (`"/geocatalog:row/start_time"`), or over an array's dtype, shape or dimension names. The next commit builds it, and every later commit updates it with a delta.
- **Queries.** `Session.query(q, output, limit)` takes `Eq`, `Range`, `Missing`, `And` and `Or` over index names, and returns node paths, a count, or `(path, zarr.json)` records. It runs against the session's snapshot, so a query at a past snapshot gives the answer that snapshot gave.
- **Merges.** `Repository.merge(source, into, solver=…)` merges a branch, tag or snapshot into a branch, and a commit whose branch moved is rebased with the same machinery. Indexes stay current across a merge.
- **Detached writes.** `Repository.detached_session(base)` gives each worker a session on one base snapshot. `Session.write_detached` writes its changes as a snapshot no branch follows. `Repository.merge_batch(into, base, sources, policy=…)` folds them all into the branch as one commit.
- **Scale and storage.** The post shows collections of hundreds of millions of nodes: Sentinel-2 L2A as about 26 million scenes and 500 million arrays, with the bands referenced from the public COGs. On a GOES-16 benchmark it reports about 5 times less storage than Icechunk 2, and queries 1.2 to 50 times faster. These are Earthmover's numbers, not ours (§5).

### 1.2 What it would let geotoolz drop

These are the parts of the 5 Dec design that exist only because Icechunk 2 has no index:

- **The `meta/` group and its two commits (D2).** Rows were written twice: once on their groups, once as appends to shared 1-D arrays. Appends to a shared array never rebase (M2 of the 5 Dec page), so every transaction had to commit its groups, then retry its index rows on a fresh session.
- **`reindex()`.** It repaired a crash between those two commits.
- **A full scan per query (D3).** Every query read the whole `meta/` index into Arrow. That is fine at thousands of rows and becomes tens of megabytes per query at a few hundred thousand (open question 2 of the 5 Dec page).
- **The node-count ceiling behind D1's split-by-period and D4's products-first.** Icechunk 2's commit memory grows with the total node count ([icechunk#2449](https://github.com/earth-mover/icechunk/issues/2449)). Whether Icechunk 3 lifts that ceiling is a claim of the post that this page turns into a gate (M12), not an assumption.

### 1.3 What it does not give us yet

- **No spatial index.** The only index kind is the B-tree, for exact matches and ranges. Spatial search is "in development" upstream. A place-and-time query is the one query every geocatalog backend must answer, so this page has to supply the spatial key itself (D18).
- **A basic query planner.** It optimises only simple `And`s, and range searches on the largest collections are slower than Earthmover want. A query built from unselective ranges will be slow however good the index is (§4).
- **Indexes describe nodes, not values.** A filter on pixel values stays an operator over the data.
- **Batch commits.** The post puts the commit rate at about one a minute, not many per second.
- **A moving format.** Spec version 3 repositories are not readable by Icechunk 2, and preview builds may not read each other.

## 2. User stories

The six stories of the 5 Dec page still hold.
These four are what Icechunk 3 changes, told on the page's running example: Sentinel-2 scenes and matched-filter methane products over the Permian Basin, with the query box B = 104.5° W to 101° W, 30.5° N to 33.5° N, and the interval T = June 2026.

- **The analyst's query.** "Every Sentinel-2 scene over the Permian in June 2026 with cloud cover under 20 %", answered by the repository at one snapshot, without reading an index file into memory first. The answer should not get slower as the collection gains years outside June 2026.
- **The reprocessing campaign.** 200 workers each run the matched filter over a slice of a year of scenes. Each writes its products without contending for the branch, and the campaign lands as one commit that either contains every worker's products or reports exactly which ones were skipped and why.
- **The reproducible fit.** The persistency modeller's emission-rate fit names the snapshot it read and the query it ran. A year later the same pair returns the same detections, whatever has been added since.
- **The training set as a query.** The emulator trainer defines the training set as "all products with `algo = mf` and cloud cover under 10 %, at tag `train-2026-06`". The dataset's hash changes when the snapshot or the query changes, and only then.

## 3. Background maths

**An index maps values to sets of nodes.** Let a snapshot σ hold nodes n, each with attributes $a_ n$.
An index k is defined by a predicate $w_ k$ (its `where`), a JSON Pointer $p_ k$ (its selector) and a chain of transforms $f_ k$.
The set of values node n contributes is

```math
V_ k(n) = f_ k(a_ n[p_ k]) \text{ if } w_ k(n), \text{ else } \emptyset
```

A list attribute contributes each of its elements, so $V_ k(n)$ is a set, not a single value.
The index at σ is the inverse map, from a value v to the nodes that hold it:

```math
I_ {k,\sigma}(v) = \{ n \in \sigma : v \in V_ k(n) \}
```

**A query is set algebra on those maps.** With half-open ranges, as Icechunk defines them,

```math
\mathrm{Eq}(k, v) = I_ {k,\sigma}(v)
```

```math
\mathrm{Range}(k, l, h) = \bigcup_ {l \le v < h} I_ {k,\sigma}(v)
```

and `And` and `Or` are intersection and union.
A query Q evaluated at σ is written $Q_ \sigma$.
Since σ never changes, $Q_ \sigma$ is the same set whenever it is computed: a pair (σ, Q) names a fixed set of nodes.

**The catalog predicate.** As on the 5 Dec page, a row r with footprint $g_ r$ and closed interval $[t_ {0,r}, t_ {1,r}]$ is kept by a slice with box B and interval $T = [T_ 0, T_ 1]$ when

```math
\mathrm{keep}(r) \iff g_ r \cap B \neq \emptyset \wedge t_ {0,r} \le T_ 1 \wedge t_ {1,r} \ge T_ 0
```

Icechunk 3 cannot evaluate $g_ r \cap B \neq \emptyset$, and the time conditions are each unselective on their own (§4).
So the query runs in two stages.
A prefilter $Q$ that the repository can answer returns a candidate set $C_ \sigma$ that contains every kept row, and geocatalog evaluates keep exactly on the candidates:

```math
K_ \sigma = \{ r \in C_ \sigma : \mathrm{keep}(r) \}
```

```math
K_ \sigma \subseteq C_ \sigma = Q_ \sigma
```

The prefilter is correct when it never drops a kept row, and fast when $|C_ \sigma|$ stays close to $|K_ \sigma|$.

**The spatial key.** Cut the sphere into lon/lat cells of side ρ degrees.
Let $\mathrm{cells}_ \rho(g)$ be the cells a geometry g touches.
Each row stores $\mathrm{cells}_ \rho(g_ r)$ as a list, indexed as one multi-valued string index.
If the footprint and the box share a point, that point lies in some cell, and that cell is in both covers:

```math
g_ r \cap B \neq \emptyset \implies \mathrm{cells}_ \rho(g_ r) \cap \mathrm{cells}_ \rho(B) \neq \emptyset
```

So the union of `Eq(cell, c)` over the box's cells never drops a kept row.
The converse fails only for rows that touch a box cell without touching the box, which the exact refine removes.

**The time key.** Let Δ be the longest interval any row of the collection may have, $t_ {1,r} - t_ {0,r} \le \Delta$, declared when the collection is created.
If r overlaps T, then $t_ {0,r} \le T_ 1$, and

```math
t_ {0,r} \ge t_ {1,r} - \Delta \ge T_ 0 - \Delta
```

So one range on start time alone, $t_ {0,r} \in [T_ 0 - \Delta, T_ 1]$, keeps every overlapping row, and is as narrow as T plus Δ.
The remaining condition $t_ {1,r} \ge T_ 0$ is checked in the refine.
For Sentinel-2 scenes Δ is seconds, and for monthly composites it is a month.

**The prefilter.** Putting the two keys together, with $\varepsilon$ the timestamp resolution (1 ms) that turns the closed bound into Icechunk's half-open one:

```math
Q = \Big( \bigcup_ {c \in \mathrm{cells}_ \rho(B)} \mathrm{Eq}(\mathrm{cell}, c) \Big) \cap \mathrm{Range}(\mathrm{start}, T_ 0 - \Delta, T_ 1 + \varepsilon) \cap F
```

Here F is the conjunction of any exact filters on declared fields, such as $\mathrm{Range}(\mathrm{cloud}, -\infty, 20)$.

**A commit is a merge when the branch moved.** A transaction starts at the branch head B, writes its changes, and builds a snapshot S on B.
If the branch is still at B, the commit moves it to S.
If another writer moved it to T, Icechunk 3 merges S into T with base B:

```math
\mathrm{commit}(b, S) = \mathrm{merge}(\mathrm{base} = B, \mathrm{target} = T, \mathrm{source} = S)
```

Changes made on one side only are taken, and only a change made differently on both sides is a conflict.
Two writers that each add their own groups, with their rows as those groups' attributes, change disjoint nodes and never conflict.
The index deltas follow the nodes.

**A batch is many sources on one base.** N workers open detached sessions on one base B and write snapshots $S_ 1, \ldots, S_ N$.
`merge_batch` gives the branch the result of merging them in order, in one commit, and merges sources that touch disjoint parts of the hierarchy in one pass:

```math
\mathrm{tip} = \mathrm{merge}(\ldots \mathrm{merge}(\mathrm{merge}(B, S_ 1), S_ 2) \ldots, S_ N)
```

**A training set is a query at a snapshot.** The 5 Dec page made a dataset's hash cover the snapshot (D14).
When the dataset is the result of a query, the selection is part of its identity too.
The selection S is what the caller asked for: the slice's bounds, their CRS, the interval, and the field filters.
It is not the prefilter Q derived from it, because two boxes that touch the same cells give the same Q but different refined sets $K_ \sigma$.
With J(S) the selection's canonical JSON:

```math
h_ D = \mathrm{SHA256}(\mathrm{config} \Vert \sigma \Vert J(S))
```

## 4. Background numerics

**What a query costs.** With a planner that evaluates each conjunct of an `And` from its own index and then intersects, a query costs roughly

```math
\mathrm{cost}(Q) \approx \sum_ j |S_ j| + |C_ \sigma|
```

where $S_ j$ is the node set of conjunct j.
The output size does not bound the cost: an `And` of two huge sets with a tiny intersection is slow.
That is why every conjunct of Q in §3 is chosen to be selective on its own.

- **A one-sided time range is unselective.** Over the post's 26 million Sentinel-2 scenes, $t_ {0,r} \le T_ 1$ for June 2026 matches most of the archive, and $t_ {1,r} \ge T_ 0$ matches whatever came after. The Δ-widened range of §3 matches only scenes that start within T plus Δ.
- **Four bounding-box ranges are unselective too.** $x_ {\min,r} \le X_ 1$ alone matches every scene west of the box's eastern edge, about half the globe. Four such indexes would also cost four index updates per commit, for a filter one multi-valued cell index gives better.
- **The cell key is selective.** For Sentinel-2 at ρ = 1°, a 110 km tile at 32° N spans about 1.2° of longitude and 1° of latitude, so it touches at most 6 cells and usually 4. The Permian box touches 4 × 4 = 16 cells. A rough estimate of scenes per 1° cell, at a 5-day revisit with about 4 overlapping tiles per cell, is 300 a year. Ten years and 16 cells give about 48 000 candidates by cell, and the time range cuts that to about 400 before the refine. These are estimates for sizing ρ; M10 measures the real ratio.

**Choosing ρ.** A smaller ρ makes $C_ \sigma$ tighter but makes the lists longer: a footprint of side L touches about $(L/\rho + 1)^2$ cells, and a box of side W about $(W/\rho + 1)^2$ query terms.
At ρ = 1° a Sentinel-2 row stores 4 to 6 cells and a regional query has tens of terms.
At ρ = 0.25° a row stores about 30 and the Permian query has about 200 terms.
There is no default: ρ is required (D18), chosen by whoever creates the collection, with the guidance of §8.3.
ρ is fixed per collection and written into every cell string, so cells of two resolutions can never be confused.
Cells shrink toward the poles, which only makes the prefilter tighter there, and the polar cap cells are handled by the existing antimeridian and pole splitting in `geocatalog/_src/_antimeridian.py`.

**What a commit costs.** Each index adds work to every commit that changes an indexed node, and each commit adds an index delta that later queries read until `compact_indexes` folds the deltas into the index trees.
Few indexes keep commits cheap.
Steady writes need compaction on a schedule, and `Session.index_stats()` reports each index's deltas, so geocatalog can tell when.

**What a query returns.** `output="records"` returns each candidate's `zarr.json`, which holds the row.
At about 1 to 2 KB per record (a simplified footprint as GeoJSON, a few cells, the times, a few extras), 10 000 candidates are 10 to 20 MB.
`output="count"` and `output="paths"` cost much less, but they count and list the candidates $C_ \sigma$, not the kept rows $K_ \sigma$.
A footprint elsewhere in one of the query's cells, or an interval that ends before $T_ 0$ but starts within Δ of it, passes the prefilter and fails the refine.
So geocatalog uses them only for queries whose filters the indexes answer exactly: equality and ranges on declared fields and `kind`, with no slice.
Any query with a box or an interval fetches records and refines them, for `len()` and for loaders' paths alike (D16).

**Commit cadence.** About one commit a minute fits batch ETL and nightly assimilation windows.
It does not fit a writer that commits every scene as it arrives, such as near-real-time alerting.
Such a writer buffers and commits batches, or writes detached snapshots that a coordinator merges (D21).

**Conflicts that remain.** Two writers that `put` the same key do conflict, and should: the same product was computed twice.
Two transactions that both change a root attribute conflict as well.
This is why Δ and ρ are fixed at creation and not updated by writers (D19).

**Garbage and detached snapshots.** Garbage collection deletes detached snapshots that no branch reaches.
A campaign merges before any collection runs, and a crashed campaign's unmerged snapshots are simply collected.

## 5. What was read, and what still has to be measured

No measurements are on this page.
Building the `ic3` branch from source was not possible in the session that wrote it, so every Icechunk 3 claim below is read from the source at the pin or taken from the post, and §9 turns each one this design depends on into a gate (M8 to M15).

What reading the `ic3` source found:

- **R1.** `Session.query` runs against the session's base snapshot: "uncommitted changes are not reflected". A transaction cannot query its own writes, so `put` checks for an existing key by node existence in the session, not by query.
- **R2.** An index definition is `(name, kind, value_type, selector, where, transforms, strict, index_missing)`. `value_type` is one of `int64`, `float64`, `timestamp`, `bool` and `string`. The only `kind` is `btree`. The `where` predicate supports `and`, `or`, `not`, `path_glob`, `node_type`, `dtype`, `ndim`, and `attr` tests with `pointer`, `exists`, `eq`, `lo` and `hi`.
- **R3.** Transforms are `assume_tz`, `parse_timestamp` and `round`. A list attribute is multi-valued: each element converts on its own, and elements that do not convert are skipped, unless the index is `strict`, in which case the commit fails.
- **R4.** `Range(index, lo, hi)` is half-open, `lo ≤ v < hi`, and a `None` bound is open. `Missing` finds nodes the `where` accepts that have no value, and needs `index_missing=True`.
- **R5.** `output="records"` returns `(path, zarr.json)` pairs, in node-key order: a group's children, by name, before the nodes deeper below it.
- **R6.** An index is stored as a base tree plus deltas, one per commit. `Repository.compact_indexes(branch, scope=…, indexes=…)` folds them into a maintenance snapshot.
- **R7.** A merge keeps the target's indexes current. An index created on the source branch is rebuilt in the merge by scanning every node, and two different definitions under one name fail the merge (design doc 021). So indexes are created on `main`, before any branch is made.
- **R8.** In spec version 3 a rebase is a merge, configured with a `MergeConflictResolver` (`BasicMergeConflictResolver(merge_attributes=…, on_chunk_conflict=…)`). The Icechunk 2 solvers `ConflictDetector` and `BasicConflictSolver` are refused, and `Session.rebase` raises.
- **R9.** `Repository.transaction(branch, *, message, rebase_with, rebase_tries=1000)` commits on exit, as in Icechunk 2. `merge_batch(into, base, sources, *, policy, solver, tries)` returns a `MergeBatchResult(tip, merged, skipped)`. `BatchConflictPolicy.Skip` leaves out the sources that still conflict and reports them; `Abort` fails the batch and leaves the branch unchanged.
- **R10.** An index that the running client does not understand comes back as `UnsupportedIndex`. It cannot be queried, and no commit can be made on that branch. A newer client that creates a newer kind of index locks older clients out of writing, so all writers of a collection are pinned to one Icechunk version.
- **R11.** `Repository.fetch_spec_version(storage)` reads a repository's spec version without opening it, and `Repository.spec_version` reports it after opening. A backend can choose its strategy from that.

What reading geotoolz at `7203b07` found:

- **R12.** Steps 1 and 2 of the 5 Dec plan have landed: `WriteZarr` writes the CF convention (#667, closed), and `geocloud.icechunk` exists with `open_repo`, `parse_uri`, `resolve` and `open_dataset`, behind `geotoolz-cloud[icechunk]`, pinned to `icechunk>=2.4,<3`.
- **R13.** `geoops.WriteIcechunk` commits with `rebase_with=icechunk.ConflictDetector(), rebase_tries=1` (`geoops/io/_src/operators.py`). By R8 that call raises on a spec version 3 repository.
- **R14.** The read and write halves (#664, #665) are open with no code, and `geocatalog` has no Icechunk backend. Nothing is built on `meta/` yet, so changing the design now costs no rework.
- **R15.** `geocatalog/_src/_antimeridian.py` already splits lon/lat boxes and footprints at ±180° and at the poles (`lonlat_box`, `lonlat_polygon`), which the cell cover reuses.

Claims taken from the post, and not checked:

- The format target of billions of arrays, and the largest collection so far of hundreds of millions.
- About 5 times less storage than Icechunk 2, and queries 1.2 to 50 times faster, on GOES-16.
- About one commit a minute.
- The roadmap: spatial search, a change feed, a STAC interface and a training data loader in development; a SQL interface and more index kinds planned; a migration path from Icechunk 2 in preview.

## 6. What it builds on

| Need | Upstream name | State at the pins |
|---|---|---|
| Declaring an index | `Session.create_index`, `drop_index`, `list_indexes`, `index_stats` | `ic3` preview |
| Querying | `Session.query`, `icechunk.query.Eq`, `Range`, `Missing`, `And`, `Or` | `ic3` preview |
| Compacting index deltas | `Repository.compact_indexes` | `ic3` preview |
| A transaction that rebases by merge | `Repository.transaction(rebase_with=BasicMergeConflictResolver())` | `ic3` preview |
| Parallel writers | `Repository.detached_session`, `Session.write_detached`, `Repository.merge_batch`, `BatchConflictPolicy` | `ic3` preview |
| The spec version of a repository | `Repository.fetch_spec_version`, `Repository.spec_version` | `ic3` preview |
| Opening a repository by URI, a row URI, resolving a ref | `geocloud.icechunk.open_repo`, `parse_uri`, `resolve`, `open_dataset` | today |
| Writing a carrier as a CF group into a session's store | `geoops.WriteZarr(store=session.store, group=…)` | today |
| Lon/lat boxes and footprints split at ±180° | `geocatalog/_src/_antimeridian.py` | today, private |
| The catalog protocol, rows and slices | `GeoCatalog`, `CatalogRow`, `GeoSlice` | today |
| The read and write halves | `IcechunkGeoCatalog`, `CatalogTransaction` | proposed, #664 and #665 |

The gaps, each with its owner:

- **The collection schema, the cell cover and the index definitions.** geocatalog, in `_src/backends/icechunk/`, version-neutral.
- **Choosing a rebase resolver by spec version.** geocloud, beside `open_repo`, so that `WriteIcechunk` and geocatalog share it.
- **The batch writer.** geocatalog, on the Icechunk 3 strategy only.
- **A pinned query as a dataset's version.** geocatalog builds it; geopatcher consumes it through `store_version`.

## 7. Decisions

The 5 Dec page's decisions keep their numbers.
This page adds D15 to D24, and changes D2, D3 and D4 as each says.

| 5 Dec decision | After this page |
|---|---|
| D1, one repository per collection | kept; the split-by-period threshold is re-measured on Icechunk 3 (M12) |
| D2, row on its group, `meta/` derived from it | the row half is kept; `meta/`, the second commit and `reindex()` are dropped (D15) |
| D3, DuckDB over `meta/` | replaced by the two-stage query (D16) on Icechunk 3, and by a group walk (D22) on Icechunk 2 |
| D4, products first, sources later | kept until M12 passes; then source collections are reconsidered |
| D5 to D14 | kept; D14 extended by D24 |

**D15: one commit, and no `meta/`.** The row stays on its group as the attribute `geocatalog:row`, written in the same commit as the group's data, as D2 decided.
geocatalog keeps no index of its own.
On Icechunk 3, the repository's indexes over that attribute are the index, and they are updated in the same commit.
A transaction is therefore one commit, and a crash before it leaves nothing, so `reindex()` has nothing to repair and is not built.
Keeping a `meta/` index beside the native one was rejected: it would bring back the two commits and the append conflicts for no query the native index cannot answer.

**D16: a query is a native prefilter and an exact refine.** `IcechunkGeoCatalog.query` builds the prefilter Q of §3 and runs it once with `session.query(q, output="records")`.
It decodes the row from each record, evaluates the exact predicate keep(r) with shapely and the closed interval, and keeps the survivors as the catalog's rows at that snapshot.
The refine is cheap, because only the candidates reach it (§4).
Every result geocatalog returns from a query with a box or an interval is refined, including counts and path lists, which may use the native `count` and `paths` outputs only when the indexes answer the whole predicate (§4).
This replaces D3's DuckDB scan on Icechunk 3.
DuckDB stays geocatalog's engine for GeoParquet, and `to_geoparquet` still exports a collection's rows for tools outside the stack.

**D17: geocatalog declares a small, fixed set of indexes, and creates them on `main` when the collection is created.** The indexes are:

| Index | `value_type` | Selector | Used for |
|---|---|---|---|
| `geocatalog:cell` | `string` | `/geocatalog:row/cells` | the spatial prefilter (D18) |
| `geocatalog:start_time` | `timestamp` | `/geocatalog:row/start_time`, with `assume_tz: UTC` | the time prefilter (D19) |
| `geocatalog:kind` | `string` | `/geocatalog:row/kind` | `scene`, `product` or `cube` |
| `geocatalog:extras:<name>` | declared per field | `/geocatalog:row/extras/<name>` | fields a collection declares, such as `eo:cloud_cover` (`float64`), `platform` or `algo` (`string`) |

Every index has `where = node_type group ∧ attr /geocatalog:row exists`, so arrays and foreign groups are never indexed, and `strict = True`, so a row with a malformed time or a cloud cover that is not a number fails its commit, not a later query.
`create_collection` writes the schema as the root attribute `geocatalog:schema` and creates the indexes in the commit that creates the repository.
Opening a collection compares `list_indexes()` with the schema, and refuses to write if an index is missing, different or an `UnsupportedIndex` (R10), naming the difference.
Adding a field index later is a migration: one `create_index` on `main`, never on a working branch (R7).
Letting each caller create indexes on demand was rejected, because indexes cost every commit (§4) and a definition created on a branch is rebuilt by scanning every node when it merges (R7).
Indexing the bounding box as four float ranges was rejected as unselective and four times as costly to maintain (§4).

**D18: the spatial key is a lon/lat cell list, stored on the row.** Each row stores `cells`, the cells of side ρ that its footprint touches, as strings of the form `"<ρ>/<west>/<south>"`, for example `"1/-104/31"`.
ρ is part of the collection schema, required, with no default (§7.1), and is part of every cell string.
It depends on the dataset (its footprint size), not on the app that queries it: the cells are stored on each row, so a query must use the collection's ρ, and an app with a smaller or larger box than ρ suits still gets the right rows, with more or fewer candidates for the refine.
The cover reuses `geocatalog/_src/_antimeridian.py`, so footprints that cross ±180° or a pole are covered correctly.
The alternatives:
- **H3 or S2 cells:** better shaped near the poles, but a new dependency for a gain only polar collections need. The schema's `cell_scheme` field leaves room for one later.
- **A Hilbert key with a range:** one query box maps to many disjoint key ranges, which the planner handles worse than an `Or` of `Eq`s.
- **Waiting for the upstream spatial index:** this would leave the backend unable to answer its one mandatory query until then.

When a spatial index ships, `geocatalog:cell` is replaced by it, the refine stays, and the stored cells become an unused attribute.

**D19: Δ and ρ are fixed when the collection is created.** The time prefilter of §3 needs Δ, the longest interval a row may have.
It is declared in the schema (`max_duration`), and `put` refuses a row whose interval is longer, naming the schema field.
Letting writers raise Δ as they go was rejected: two transactions that both raise it change the same root attribute, which is a merge conflict between writers that are otherwise disjoint (§4).
A collection that needs a longer Δ gets a schema migration on `main`.

**D20: a transaction is one commit that rebases by merge.** `CatalogTransaction` runs on `Repository.transaction(branch, message=…, rebase_with=resolver)`.
On Icechunk 3 the resolver is `BasicMergeConflictResolver()`, which takes every change made on one side only and fails on any real conflict.
Disjoint groups therefore always land, and two `put`s of the same key fail with `CatalogConflictError` naming the key.
On Icechunk 2 the resolver stays `ConflictDetector`, as `WriteIcechunk` uses today.
`geocloud.icechunk.merge_resolver(repo)` picks between them by spec version (R8, R11), and `WriteIcechunk` uses it too (R13).

**D21: a campaign writes detached snapshots and merges them once.** `IcechunkGeoCatalog.batch(branch)` resolves the branch head as the base and returns a `CatalogBatch`.
Each worker calls `batch.worker()` and gets a transaction on a detached session.
On exit, the transaction calls `write_detached` and returns its snapshot id instead of committing.
The coordinator calls `batch.merge(snapshot_ids, policy=…)`, which runs `merge_batch` and returns the tip, the merged sources and the skipped ones with their conflicts.
`Skip` is the default: a worker that recomputed a product another worker also wrote is reported, not fatal.
This fits pipekit's `ProcessMap`, because a worker carries only the base id and the repository URI, never a session (a writable session cannot be pickled).
It is the Icechunk 3 strategy only.
On Icechunk 2 the same campaign runs as N transactions that rebase.

**D22: the backend is version-neutral, with an index strategy per spec version, and the Icechunk 2 strategy walks the groups.** `IcechunkGeoCatalog` holds one `_RowIndex` strategy, chosen from the repository's spec version when it is opened:
- **Icechunk 3:** the native indexes and the two-stage query (D16).
- **Icechunk 2:** at each snapshot, the strategy walks the groups under `scenes/`, `products/` and `cubes/`, reads their `geocatalog:row` attributes into an Arrow table once, caches it per snapshot (a snapshot never changes), and evaluates keep(r) on it, in DuckDB when the extra is installed.

Rows, keys, URIs, the CF groups and the transaction protocol are the same under both.
A collection written under Icechunk 2 therefore gains the native indexes on upgrade, by one `create_index` per index over rows that already exist (M13), and no row is rewritten.
The cost is that Icechunk 2 queries read every group's attributes once per snapshot: about 60 times slower than a `meta/` read at 2 000 rows (M3 of the 5 Dec page).
That is affordable at the scale D4 starts with, products per site or campaign.

Plan B, if a collection needs fast queries at scale before Icechunk 3 is released: build D2's `meta/` index as a third strategy behind the same seam, for that collection only.
Building `meta/` now for every collection was rejected, because it is the part Icechunk 3 retires and nothing yet needs it.
Waiting for Icechunk 3 before building any backend was rejected too, because it would leave products without a transactional catalog for an unknown time.

**D23: the preview stays off `main`'s dependencies and off persistent storage.** `geotoolz-cloud[icechunk]` stays `icechunk>=2.4,<3` until Icechunk 3 is released.
Icechunk 3 cannot be installed beside Icechunk 2, so it gets no extra.
Instead, a scheduled, non-blocking CI workflow builds the `ic3` branch at a pinned commit and runs the tests marked `ic3`, against in-memory and local repositories only.
The pinned commit is bumped deliberately, with the M-series re-run, because the format moves.
When Icechunk 3 is released, the extra moves to `>=3`, the `ic3` marker becomes the default suite, and existing Icechunk 2 collections are upgraded through Icechunk's own migration, followed by `create_collection`'s index step (M13).

**D24: a dataset defined by a query carries its selection in its version.** `PinnedQuery(uri, snapshot, selection)` names a fixed set of nodes (§3), where the selection is the slice (bounds, CRS, interval) and the field filters as the caller gave them.
Its `fingerprint()` is the SHA-256 of the snapshot id and the selection's canonical JSON, and it is what a dataset passes as `store_version`, extending D14.
Hashing the derived prefilter Q instead was rejected: two boxes that touch the same cells give the same Q, and so the same fingerprint, for different training sets.
`PinnedQuery.paths()` gives the node paths of the kept rows $K_ \sigma$, after the same refine as `query` (D16), which geopatcher's datasets open as they open any group today.
Earthmover's training data loader is in development, so geotoolz builds nothing beyond this until it is out and can be compared with geopatcher's windowed datasets.

### 7.1 Owner decisions, 14 Dec 2026

| # | Question | Decision | Where it lands |
|---|---|---|---|
| 1 | Build the catalog on Icechunk 2 now, or wait for Icechunk 3 | Build now with the group walk (D22). The `meta/` index stays plan B, for a collection over about 10 000 rows that needs fast queries before Icechunk 3 is released | #664, #665 |
| 2 | Mirror rows into `stac:` attributes | No: `geocatalog:row` only, with STAC property names inside `extras` (open question 3). Revisit when Earthmover publish what their STAC interface reads | #901 |
| 3 | The cell size ρ | Required, no default, set per collection by the dataset's owner, with guidance and a diagram in the docs (§8.3). M10 fills the guidance with measured numbers | #901, #902 |
| 4 | The product catalog (D10, D11) | Build the record and `publish` with the GeoParquet adapter now (#670, #671). Defer PostGIS, pgstac and the STAC API adapter (#672 to #674) until a reader outside Python needs them, or Earthmover's STAC interface lands and can be compared | #662 |

Open questions 5 to 7 of §10 wait for the M-series (#902).

## 8. API proposal

The sketches follow the code-sketch standard.
`today` marks names checked at the pins: geotoolz at `7203b07` for the stack, and the `ic3` branch at `8bae02b` for every `icechunk` call.
`proposed` marks names this page adds, with their decision.
The blocks were not run.

### 8.1 The row and the repository (D15, D17, D18)

```text
permian-products.icechunk/              # spec version 3
├── zarr.json                           # root attrs: geocatalog:schema
├── scenes/<id>/                        # (band, y, x) + spatial_ref; real or virtual chunks
├── products/<algo>/<id>/               # a product, same CF convention
└── cubes/<name>/                       # aligned L3 and L4 datasets
                                        # no meta/: the indexes live in the snapshot
```

Each group under `scenes/`, `products/` and `cubes/` carries its row:

```json
{
  "geocatalog:row": {
    "kind": "product",
    "start_time": "2026-06-03T17:45:21.000",
    "end_time": "2026-06-03T17:45:21.000",
    "crs": "EPSG:32613",
    "bbox": [-103.62, 31.52, -102.45, 32.51],
    "footprint": {"type": "Polygon", "coordinates": [[[-103.62, 31.52], [-102.45, 31.52], [-102.45, 32.51], [-103.62, 32.51], [-103.62, 31.52]]]},
    "cells": ["1/-104/31", "1/-103/31", "1/-104/32", "1/-103/32"],
    "parent": "icechunk://s3://bkt/permian-scenes@3J8K…Q1/scenes/S2A_20260603_T13S",
    "extras": {"platform": "sentinel-2a", "eo:cloud_cover": 4.2, "algo": "mf"}
  }
}
```

`footprint` and `bbox` are in EPSG:4326, `crs` is the group's native CRS, times are naive UTC with millisecond resolution, and `parent` is D9's snapshot-pinned URI.
The schema, on the root group:

```json
{
  "geocatalog:schema": {
    "version": 1,
    "cell_scheme": "lonlat",
    "cell_degrees": 1.0,
    "max_duration": "PT1H",
    "fields": {"platform": "string", "eo:cloud_cover": "float64", "algo": "string"}
  }
}
```

### 8.2 The schema and its indexes (geocatalog, D17, D19)

<!-- docs-check: skip -->
```python
# geocatalog/_src/backends/icechunk/schema.py
"""The schema of an Icechunk collection: cell size, Δ, indexed fields."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any, Literal

import pandas as pd

ValueType = Literal["int64", "float64", "timestamp", "bool", "string"]

ROW_ATTR = "geocatalog:row"
SCHEMA_ATTR = "geocatalog:schema"


@dataclasses.dataclass(frozen=True)
class CollectionSchema:
    """What every row of a collection holds, and which fields are indexed.

    The prefilter of a query is

        Q = (⋃_{c ∈ cells_ρ(B)} Eq(cell, c)) ∩ Range(start, T₀ − Δ, T₁ + ε) ∩ F

    so ρ and Δ are fixed here, once, for the life of the collection.

    Args:
        cell_degrees: ρ, the side of a spatial cell in degrees. Required: it
            depends on the dataset's footprints (§8.3 has the guidance).
        max_duration: Δ, the longest interval a row may have.
        fields: Extra row fields to index, by name, with their value type.
        cell_scheme: How cells are cut; only "lonlat" for now.

    Raises:
        CollectionSchemaError: If ρ does not divide 180, Δ is negative, or a
            field name contains "/", which a JSON Pointer would need escaped.
    """

    cell_degrees: float
    max_duration: pd.Timedelta = pd.Timedelta(hours=1)
    fields: Mapping[str, ValueType] = dataclasses.field(default_factory=dict)
    cell_scheme: Literal["lonlat"] = "lonlat"

    def index_definitions(self) -> list[dict[str, Any]]:
        """The create_index arguments of every index the schema declares.

        Algorithm:
            1. The three core indexes: cell, start_time, kind.
            2. One index per declared field, at /geocatalog:row/extras/<name>.
            3. Every index: where = group ∧ /geocatalog:row exists, strict.

        Returns:
            One mapping per index, each the keyword arguments of
            Session.create_index.
        """
```

<!-- docs-check: skip -->
```python
import pandas as pd

from geocatalog import build

# Shapes: none; the schema is metadata

# proposed (D17)
schema = build.CollectionSchema(
    cell_degrees=1.0,
    max_duration=pd.Timedelta(minutes=1),
    fields={"platform": "string", "eo:cloud_cover": "float64", "algo": "string"},
)
# proposed (D17)
# one commit on main: the root group, geocatalog:schema, 6 index definitions
catalog = build.create_collection(
    "s3://bkt/permian-products",
    schema,
)
```

`create_collection` opens the repository with `geocloud.icechunk.open_repo`, and on a spec version 3 repository runs one `session.create_index(**definition)` per definition before its commit.

### 8.3 The cell cover (geocatalog, D18)

**Choosing ρ.** ρ is set by whoever creates the collection, for that dataset; an app cannot change it at query time.

```text
dataset owner, at create_collection
  └─ chooses ρ for that collection           yes
       e.g. ρ = 0.1° for EMIT (75 km scenes)
            ρ = 0.5° for Sentinel-2 (110 km tiles)
            ρ = 5°   for global L3 grids

app, at query time
  └─ chooses ρ                               no
       the cells are stored on each row, at the
       collection's ρ; a query must use the same
       cells to look them up
```

A rule of thumb: ρ about half the footprint's side, smaller when the collection is mostly queried with boxes much smaller than a footprint (a facility).
For Sentinel-2 tiles (about 1° at 32° N), the geometric estimates are below; "overshoot" is candidates per kept row, and M10 (#902) replaces these with measurements.

| ρ | cells per row | Permian box query terms | overshoot, Permian box | overshoot, one facility |
|---|---|---|---|---|
| 1° | about 4 | 16 | about 1.6 | about 4 |
| 0.5° | about 9 | about 49 | about 1.3 | about 2.3 |
| 0.25° | about 25 | about 200 | about 1.1 | about 1.6 |

A wrong ρ never gives wrong rows, only more candidates or longer lists, and changing it later rewrites one attribute per group and rebuilds one index, metadata only.

For a geometry g in EPSG:4326 and a cell side ρ, the cover is every cell $[i\rho, (i+1)\rho) \times [j\rho, (j+1)\rho)$ that g touches, after g is split at ±180° and at the poles.

<!-- docs-check: skip -->
```python
# geocatalog/_src/backends/icechunk/cells.py
"""Lon/lat cells of side ρ, the spatial key of an Icechunk collection."""

from __future__ import annotations

import shapely


def cover_cells(footprint: shapely.Geometry, cell_degrees: float) -> tuple[str, ...]:
    """The cells of side ρ that a lon/lat geometry touches.

        cells_ρ(g) = {(i, j) : g ∩ [iρ, (i+1)ρ) × [jρ, (j+1)ρ) ≠ ∅}

    Algorithm:
        1. Split g at ±180° and the poles (geocatalog/_src/_antimeridian.py).
        2. For each part, take the index range of its bounds:
           i ∈ ⌊west/ρ⌋ … ⌊east/ρ⌋, j ∈ ⌊south/ρ⌋ … ⌊north/ρ⌋.
        3. Keep the candidate cells whose box intersects the part.
        4. Format each as "<ρ>/<iρ>/<jρ>", sorted and distinct.

    Args:
        footprint: g, a Polygon or MultiPolygon in EPSG:4326.
        cell_degrees: ρ, the side of a cell in degrees.

    Returns:
        The cell strings, sorted; empty for an empty geometry.
    """
```

<!-- docs-check: skip -->
```python
# inside geocatalog/_src/backends/icechunk/
from ..._antimeridian import lonlat_box

# Shapes: N_cell cells touched

# today (geocatalog)
# B = [−104.5, −101.0] × [30.5, 33.5] in EPSG:4326
permian_box = lonlat_box(-104.5, 30.5, -101.0, 33.5)

# proposed (D18)
# cells_ρ(B), ρ = 1°
# → (N_cell,) = (16,)
query_cells = cover_cells(permian_box, cell_degrees=1.0)
```

### 8.4 The read half (geocatalog, #664 re-scoped, D16, D22)

T is the slice's closed interval $[T_ 0, T_ 1]$, Δ the schema's `max_duration`, ε one millisecond, $C_ \sigma$ the candidates the repository returns and $K_ \sigma$ the rows kept after the refine, as in §3.

<!-- docs-check: skip -->
```python
import pandas as pd

import geocatalog
from geocatalog import GeoSlice

# Shapes: N_C candidates; N_K ≤ N_C rows kept

# today (geocatalog)
# B in EPSG:4326, T = [2026-06-01, 2026-06-30 23:59:59.999]
permian_june = GeoSlice(
    bounds=(-104.5, 30.5, -101.0, 33.5),
    interval=pd.Interval(
        pd.Timestamp("2026-06-01"),
        pd.Timestamp("2026-06-30 23:59:59.999"),
        closed="both",
    ),
    resolution=(0.0001, 0.0001),
    crs="EPSG:4326",
)
# proposed (D9, D22)
# the strategy is chosen from the repository's spec version
catalog = geocatalog.open_catalog("icechunk://s3://bkt/permian-products@main")
# proposed (D16)
# C_σ = Q_σ, then K_σ = {r ∈ C_σ : keep(r)}
# → N_K rows at the snapshot
detections = catalog.query(
    permian_june,
    where={"algo": "mf", "eo:cloud_cover": (None, 20.0)},
)
```

The Icechunk 3 strategy behind `query`:

<!-- docs-check: skip -->
```python
# geocatalog/_src/backends/icechunk/native.py
"""The Icechunk 3 row index: native indexes, then an exact refine."""

from __future__ import annotations

import dataclasses
import functools
import operator

import icechunk
import pandas as pd
from icechunk.query import Eq, Range

from geocatalog import GeoSlice

from ..._antimeridian import lonlat_box
from .cells import cover_cells
from .schema import ROW_ATTR, CollectionSchema

EPSILON = pd.Timedelta(milliseconds=1)


@dataclasses.dataclass(frozen=True)
class NativeRowIndex:
    """Rows of a spec version 3 repository, found by its own indexes.

    Args:
        session: A read-only session at the snapshot σ every query reads.
        schema: The collection's schema, for ρ, Δ and the field indexes.
    """

    session: icechunk.Session
    schema: CollectionSchema

    def candidates(self, slice_: GeoSlice, where: dict) -> list[tuple[str, dict]]:
        """The candidate rows C_σ = Q_σ of a slice.

            Q = (⋃_{c ∈ cells_ρ(B)} Eq(cell, c)) ∩ Range(start, T₀ − Δ, T₁ + ε) ∩ F

        Algorithm:
            1. Reproject B to EPSG:4326 and cover it with cells of side ρ.
            2. Build the Or of Eq over those cells.
            3. Build the start-time Range widened by Δ below and ε above.
            4. Add one Eq or Range per declared field in where.
            5. Run the And once, output="records".

        Args:
            slice_: The slice, with box B and closed interval T = [T₀, T₁].
            where: Exact filters on declared fields, a value or a (lo, hi) pair.

        Returns:
            (path, row) pairs, the row decoded from the node's zarr.json.
        """
        # today (geocatalog)
        # B → B in EPSG:4326
        lonlat_slice = slice_.to_crs("EPSG:4326")
        # today (geocatalog), private
        # B as a lon/lat polygon
        box = lonlat_box(*lonlat_slice.bounds)
        # proposed (D18)
        # cells_ρ(B)
        query_cells = cover_cells(box, self.schema.cell_degrees)
        # today (icechunk)
        # ⋃_c Eq(cell, c)
        in_cells = functools.reduce(
            operator.or_,
            (Eq("geocatalog:cell", cell) for cell in query_cells),
        )
        # today (icechunk)
        # t₀ ∈ [T₀ − Δ, T₁ + ε)
        in_time = Range(
            "geocatalog:start_time",
            lo=slice_.interval.left - self.schema.max_duration,
            hi=slice_.interval.right + EPSILON,
        )
        # proposed (D17)
        # F = ⋂ over declared fields
        field_filter = self.field_query(where)
        # today (icechunk)
        # C_σ = Q_σ
        records = self.session.query(
            in_cells & in_time & field_filter,
            output="records",
        )
        return [(path, doc["attributes"][ROW_ATTR]) for path, doc in records]
```

The refine evaluates keep(r) on each candidate: the footprint against B with shapely, and $t_ {1,r} \ge T_ 0$ on the times.
The Icechunk 2 strategy, `WalkRowIndex`, has the same `candidates` signature and returns every row at the snapshot, read once and cached, so the refine is the same code for both.

### 8.5 The write half (geocatalog, #665 re-scoped, D15, D20)

<!-- docs-check: skip -->
```python
# geocatalog/_src/backends/icechunk/transaction.py
from collections.abc import Mapping
from typing import Any

from geoarray import GeoArray


class CatalogTransaction:
    """Carriers and their rows, visible together after one commit.

    Each put writes, in the session:

        group key ← CF Dataset of the carrier (geoops.WriteZarr)
        attrs(key)[geocatalog:row] ← row ∪ {cells_ρ(g), stamp}

    and the commit makes them, and the index deltas over them, one snapshot.

    Raises:
        CatalogConflictError: If the merge onto a moved branch finds a real
            conflict, such as the same key written by two transactions.
        CollectionSchemaError: If a row's interval is longer than Δ, or a
            declared field does not convert to its type.
    """

    def put(
        self,
        key: str,
        carrier: GeoArray["band y x"],
        row: Mapping[str, Any],
        *,
        stamp: Mapping[str, str] | None = None,
    ) -> str:
        """Write one carrier and its row; return the row's icechunk:// URI.

        Algorithm:
            1. Refuse a key that already exists in the session (R1: a query
               cannot see uncommitted writes).
            2. Refuse an interval longer than Δ (D19).
            3. Write the carrier with WriteZarr(store=session.store, group=key).
            4. Compute g = footprint in EPSG:4326 and cells_ρ(g).
            5. Set the group's geocatalog:row attribute.

        Args:
            key: The group path, e.g. "products/mf/S2A_20260603_T13S".
            carrier: The (C, H, W) array on its native grid.
            row: The row's fields; start_time, end_time and kind required.
            stamp: The recipe stamp's attributes (D13), merged into extras.

        Returns:
            The row's URI, pinned to the snapshot after commit (D9).
        """
```

<!-- docs-check: skip -->
```python
# Shapes: N_K detections; per product 1 band on its own H_k × W_k grid

# proposed (D20)
# one commit; a moved branch is merged into, disjoint groups never conflict
with catalog.transaction(branch="mf-v0.3", message="MF v0.3, Permian, June 2026") as txn:
    for scene_key, enhancement in enhancements.items():
        # proposed (D15)
        # group ← CF Dataset; attrs ← row ∪ cells_ρ(g) ∪ stamp
        # (1, H_k, W_k) → 1 group, 1 row
        txn.put(
            f"products/mf/{scene_key}",
            enhancement,
            row={"kind": "product", "algo": "mf", "parent": parents[scene_key]},
            stamp=recipe.to_attrs(),
        )
# proposed (D15)
# → str, the snapshot holding all N_K products and their index entries
products_snapshot = txn.snapshot
```

### 8.6 A campaign of workers (geocatalog, D21)

<!-- docs-check: skip -->
```python
import pipekit_ops
from icechunk import BatchConflictPolicy

# Shapes: N_w = 200 workers; N_s scenes per worker

# proposed (D21)
# B = head(mf-reprocess), every worker's base
batch = catalog.batch(branch="mf-reprocess")


def run_worker(scene_keys: list[str]) -> str:
    # proposed (D21)
    # a detached session on B; exit writes S_i, commits nothing
    with batch.worker(message=f"{len(scene_keys)} scenes") as txn:
        for scene_key in scene_keys:
            # user
            enhancement = run_matched_filter(scene_key)
            # proposed (D15)
            txn.put(f"products/mf/{scene_key}", enhancement, row=row_for(scene_key))
    return txn.snapshot


# today* (pipekit-ops): ProcessMap takes an Operator; run_worker is wrapped as one
# → (N_w,) detached snapshot ids S_1 … S_N
mapped = pipekit_ops.ProcessMap(run_worker)
worker_snapshots = mapped(scene_shards)
# proposed (D21), on merge_batch: today (icechunk)
# tip = merge(… merge(merge(B, S_1), S_2) …, S_N), one commit
merged = batch.merge(worker_snapshots, policy=BatchConflictPolicy.Skip)
```

`merged.skipped` lists each skipped worker snapshot with its unresolved conflicts, so a rerun can target exactly those scenes.

### 8.7 Choosing the resolver by spec version (geocloud, D20, D23)

<!-- docs-check: skip -->
```python
# geocloud/_src/icechunk.py
def merge_resolver(repo: icechunk.Repository) -> Any:
    """The rebase_with argument that lets disjoint writers both land.

    Spec version 2: ConflictDetector (disjoint groups rebase).
    Spec version 3: BasicMergeConflictResolver() (one-sided changes merge;
    a change made on both sides fails).

    Args:
        repo: An open repository.

    Returns:
        A ConflictSolver on spec version 2, a MergeConflictResolver on 3.
    """
```

<!-- docs-check: skip -->
```python
# Today:
# today (geoops), in WriteIcechunk
text, rebase_with=icechunk.ConflictDetector(), rebase_tries=1
# After:
# proposed (D20)
text, rebase_with=geocloud.icechunk.merge_resolver(repo), rebase_tries=1
```

### 8.8 A training set as a pinned query (geocatalog, geopatcher, D24)

<!-- docs-check: skip -->
```python
import geopatcher.integrations.train as gpt

# Shapes: N_K products; T time steps; C bands; H × W pixels

# proposed (D24)
# (σ, S): σ = resolve(tag), S = (B, T, kind = product, algo = mf, cloud < 10)
training_query = catalog.at("train-2026-06").pin(
    permian_june,
    where={"kind": "product", "algo": "mf", "eo:cloud_cover": (None, 10.0)},
)
# proposed (D24)
# K_σ = refine(Q_σ) → (N_K,) node paths, the same at any later time
training_paths = training_query.paths()
# today (geopatcher)
# h_D = SHA256(config ‖ σ ‖ J(S)), S the slice and filters as given
dataset = gpt.XarrayWindowDataset(
    open_training_inputs(training_paths),
    stencils,
    store_version=training_query.fingerprint(),
)
```

### 8.9 End to end: a month of Permian detections, at a glance

| Concern | 5 Dec design on Icechunk 2 | This page, on Icechunk 3 |
|---|---|---|
| Where the index lives | `meta/` arrays, beside the groups | the snapshot's own index trees |
| Commits per transaction | two, with an index retry | one, merged onto a moved branch |
| A crash between commits | repaired by `reindex()` | no between |
| A query over 10 years, June only | reads every row of `meta/` | reads about 16 cells × 1 month of candidates |
| 200 parallel workers | 200 commits racing for one branch | 200 detached snapshots, one batch merge |
| Upgrading from Icechunk 2 | rewrite `meta/` | `create_index` over rows already there |
| A training set | snapshot as `store_version` | snapshot and query as `store_version` |

## 9. Plan

Each step is one PR, with its gate as the test that must pass.
Steps 1 to 4 need no Icechunk 3 release, and step 3 needs no Icechunk 3 at all.

1. **fix(cloud): `merge_resolver`, and `WriteIcechunk` uses it** (D20). Gate: `WriteIcechunk`'s two-writer test passes unchanged on Icechunk 2. No blockers.
2. **ci: a nightly `ic3` workflow** (D23). It builds the `ic3` branch at a pinned commit and runs `-m ic3` against in-memory and local repositories, and its failures never block a PR. Gate: the workflow runs on a schedule and reports. No blockers.
3. **feat(catalog): `CollectionSchema`, `cover_cells`, the row attribute and `create_collection`** (D17, D18, D19), version-neutral. Gates: S1, `cover_cells` keeps every cell a footprint touches, including across ±180° and at the poles (property test against shapely); S2, `create_collection` on Icechunk 2 writes the schema, and on `ic3` also creates exactly the declared indexes. No blockers.
4. **feat(catalog): `IcechunkGeoCatalog` with the walk strategy** (#664 re-scoped, D22), then **the one-commit write half** (#665 re-scoped, D15, D20). Gates: A1 of the 5 Dec page (same keys as the DuckDB backend over 100 random slices); B1 and B2 of the 5 Dec page; and B3', two writers on one branch both land in one commit each, with no second commit. Blocked by steps 1 and 3.
5. **measure: the M-series on `ic3`**, results written into §5 of this page. This is the go/no-go for D16, D21 and the switch:
   - **M8.** Query time for the prefilter of §3 against the walk strategy, at R = 2 000, 20 000 and 200 000 rows. Pass: the native query grows with $|C_ \sigma|$, not with R.
   - **M9.** Two transactions adding disjoint groups commit in one commit each, and `query` at the tip returns both. Two transactions writing one key raise `CatalogConflictError`.
   - **M10.** $|C_ \sigma| / |K_ \sigma|$ and query time for a facility box (a few km) and the Permian box, on a synthetic Sentinel-2 footprint set, at ρ = 1°, 0.5° and 0.25°. Pass: the results fill the guidance table of §8.3, and the facility overshoot is under 3 at the ρ the table recommends for Sentinel-2.
   - **M11.** `merge_batch` of 64 detached snapshots of disjoint products lands as one commit. One planted duplicate key is skipped and reported, not fatal.
   - **M12.** Peak commit memory against total node count up to 10⁶ nodes, beside Icechunk 2's. This decides whether D1's split-by-period and D4's products-first still apply.
   - **M13.** An Icechunk 2 collection with rows on its groups, migrated to spec version 3, then given the declared indexes by `create_collection`'s index step, answers A1 with no row rewritten.
   - **M14.** A virtual Sentinel-2 scene group (D8) reads bit-identical to its COG on spec version 3, as M4 of the 5 Dec page did on spec version 2.
   - **M15.** Index deltas after 500 single-product commits, query time before and after `compact_indexes`.

   Blocked by steps 2 and 4.
6. **feat(catalog): the native strategy** (D16) behind the `ic3` marker. Gate: A1 passes on both strategies over the same rows, with the same keys. Blocked by step 5.
7. **feat(catalog): `batch`, `worker` and `merge`** (D21). Gate: M11 as a test. Blocked by step 6.
8. **feat(catalog): `PinnedQuery`** (D24). Gate: J1 of the 5 Dec page, plus: the fingerprint changes when the selection changes and the snapshot does not, including two boxes that touch the same cells. Blocked by step 4; `paths()` on the native strategy by step 6.
9. **chore(deps): switch to Icechunk 3** when it is released. The `[icechunk]` extra moves to `>=3`, the `ic3` marker becomes the default suite, and existing collections migrate as M13 did. Gate: the full suite on Icechunk 3. Blocked by the release and by M8 to M15 passing on it.

Changes to the existing issues, made when this page is accepted:

- [geotoolz#664](https://github.com/jejjohnson/geotoolz/issues/664): re-scope to step 4's read half, with the walk strategy and the `_RowIndex` seam, and drop `meta/` (D15, D22).
- [geotoolz#665](https://github.com/jejjohnson/geotoolz/issues/665): re-scope to one commit per transaction, drop `reindex()` and the second commit (D15, D20).
- [geotoolz#661](https://github.com/jejjohnson/geotoolz/issues/661): link this page beside the 5 Dec page.
- New: steps 1, 2, 3, 5, 6, 7 and 8.

## 10. Open questions

1. **When Icechunk 3 is released, and whether the format settles first.** Nothing here depends on a date, but D23 keeps every Icechunk 3 repository disposable until it does. Recommendation: re-run the M-series at each pin bump, and review this page when the post's "keep using Icechunk 2 for production" advice is withdrawn.
2. **Whether to drop the cell key when an upstream spatial index lands.** Recommendation: yes, once a spatial index answers $g_ r \cap B \neq \emptyset$ at least as tightly at the same cost; keep the refine either way, and keep writing `cells` for one minor release, so that older readers still work.
3. **Whether to mirror rows into `stac:` attributes.** The post's examples index STAC-style attributes (`stac:datetime`, `stac:prop:eo:cloud_cover`), and a STAC interface is in development. Recommendation: keep `geocatalog:row` as the record of truth and use STAC property names for its extras (as `eo:cloud_cover` above). Decide on a `stac:` mirror when the interface's expected attributes are published. **Decided 14 Dec (§7.1, 2): no mirror for now.**
4. **Whether the product catalog (D10, D11) is still needed.** D1 makes each collection its own repository, and a query cannot span repositories. Recommendation: keep the PostgreSQL product catalog for search across collections and for readers outside Python. Revisit if one repository per mission becomes safe (M12). **Decided 14 Dec (§7.1, 4): the record and GeoParquet `publish` now, PostGIS and pgstac deferred.**
5. **Whether D1's one repository per collection should grow to one per mission.** The post's Sentinel-2 collection is one repository of 26 million scenes. Recommendation: decide after M12, and never before Icechunk 3 is released.
6. **How many field indexes a collection may declare.** Every index costs every commit. Recommendation: allow any number in the schema, document the cost, and measure it in M15 with 3, 6 and 12 indexes.
7. **Earthmover's training data loader.** Recommendation: when it ships, compare it with geopatcher's `XarrayWindowDataset` on the same pinned query (D24) before building anything more in geopatcher.

## 11. References

- Earthmover, "Icechunk data collections" (preview post), [earthmover.io/blog/icechunk-data-collections-preview](https://earthmover.io/blog/icechunk-data-collections-preview/).
- Icechunk, branch [`ic3`](https://github.com/earth-mover/icechunk/tree/ic3) at `8bae02b`: `icechunk-python/python/icechunk/query.py`, `session.py` (`create_index`, `query`, `index_stats`, `write_detached`), `repository.py` (`transaction`, `merge`, `merge_batch`, `detached_session`, `compact_indexes`, `fetch_spec_version`), `merge.py`, `icechunk/src/ic3/index/` (`predicate.rs`, `pipeline.rs`), and design doc `design-docs/021-merge.md`.
- [icechunk#2449](https://github.com/earth-mover/icechunk/issues/2449): commit peak memory is O(total nodes in store).
- [Collections that live with their data](icechunk-collections.md), this repository, 5 Dec 2026: decisions D1 to D14, measurements M1 to M7.
- Code read at geotoolz `7203b07`: `geocloud/_src/icechunk.py`, `geoops/io/_src/operators.py` (`WriteZarr`, `WriteIcechunk`), `geocatalog/_src/_antimeridian.py`, `geocatalog/_src/geoslice.py`, `geocatalog/_src/base.py`.
