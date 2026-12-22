# Create an Icechunk collection

Create a versioned store for scenes and products that can index them by
place and time. An [Icechunk](https://icechunk.io) repository is a Zarr
store in which every commit is a snapshot you can go back to. A geocatalog
collection is one such repository whose groups each carry their own catalog
row. You need the `[icechunk]` extra.

## Create the collection

Describe the dataset with a `CollectionSchema`, then create the repository:

```python
import pandas as pd
import zarr

from geocatalog.build import CollectionSchema, create_collection

schema: CollectionSchema = CollectionSchema(
    cell_degrees=0.5,                                    # Sentinel-2 tiles, 110 km wide
    max_duration=pd.Timedelta(minutes=1),                # no row lasts longer
    fields={"platform": "string", "eo:cloud_cover": "float64", "algo": "string"},
)
repo = create_collection("memory://permian-products", schema)   # or s3://, gs://, az://, a local path

root: zarr.Group = zarr.open_group(repo.readonly_session("main").store, mode="r")
stored: CollectionSchema = CollectionSchema.from_attrs(root.attrs["geocatalog:schema"])
assert stored == schema                                  # the schema travels with the data
```

The three settings are fixed for the life of the collection, because the
rows are stored to match them:

| Setting | What it is | How to set it |
| --- | --- | --- |
| `cell_degrees` | side ρ of the lon/lat cells rows are looked up by | [below](#choosing-the-cell-size); there is no default |
| `max_duration` | longest interval Δ a row may have (1 hour) | seconds for scenes, 31 days for monthly composites |
| `fields` | extra row fields to index, with their type | the ones you filter on; [STAC](https://github.com/radiantearth/stac-spec) names where they exist |

A row that breaks the schema is refused with a `CollectionSchemaError` that
names the field.

## How a row is found

Icechunk 3 can index exact values and ranges, but not shapes. So each row
stores the cells its footprint touches, as text: `"0.5/-104/31.5"` is the
0.5° cell whose south-west corner is 104° W, 31.5° N. A query box is turned
into its own cells, and the rows that share one are the **candidates**.

If a footprint and a box share a point, they share the cell around that
point. So the lookup never misses a row. It can return a few rows that only
come close, and an exact test removes them.

Time works the same way. A row that overlaps $[T_0, T_1]$ and lasts at most
Δ must start in $[T_0 - \Delta, T_1]$, so one range on the start time finds
it.

On Icechunk 2, which has no indexes, `create_collection` writes the schema
alone. The rows are the same under both versions.

(choosing-the-cell-size)=
## Choosing the cell size

Set ρ to about half the side of a footprint. Go smaller when most queries
are much smaller than a footprint, such as one facility.

The dataset's owner chooses ρ once. An app cannot change it, because the
cells are already stored on the rows:

```text
dataset owner, at create_collection
  └─ chooses ρ for that collection           yes
       e.g. ρ = 0.5° for Sentinel-2 (110 km tiles)
            ρ = 0.25° for EMIT (75 km scenes) queried by facility
            ρ = 5°   for global L3 grids

app, at query time
  └─ chooses ρ                               no
       a query must use the cells stored on
       the rows, at the collection's ρ
```

A poor ρ never returns wrong rows. It costs time: large cells give more
candidates to test, and small cells give longer lists to store and look up.
For Sentinel-2 tiles near 32° N:

| ρ | Cells per row | Cells in the Permian box | Candidates per kept row, Permian box | Candidates per kept row, one facility |
| --- | --- | --- | --- | --- |
| 1° | 4.3 | 20 | 1.6 | 3.3 |
| 0.5° | 9.9 | 56 | 1.2 | 2.0 |
| 0.25° | 28 | 195 | 1.1 | 1.5 |

These are geometric estimates, from 12 000 tiles placed at random. The
Permian box is 104.5° W to 101° W, 30.5° N to 33.5° N, and a facility is a
box 0.05° wide.

## Write products into it

A transaction writes arrays and their rows, and makes them visible together
in one commit. If anything raises inside the `with` block, nothing is
written, so there is never a product without a row or a row without a
product:

```python
import numpy as np
import pandas as pd
from geoarray import GeoArray

from geocatalog import open_catalog
from geocatalog.backends import IcechunkGeoCatalog
from geocatalog.build import CollectionSchema, create_collection

create_collection(
    "memory://permian-write",
    CollectionSchema(cell_degrees=0.5, fields={"algo": "string"}),
)
catalog: IcechunkGeoCatalog = open_catalog("icechunk://memory://permian-write@main")

enhancement: GeoArray = GeoArray(                        # (1, 64, 64) float32, 20 m, UTM 13N
    np.zeros((1, 64, 64), "float32"),
    (20.0, 0.0, 600_000.0, 0.0, -20.0, 3_550_000.0),
    32613,
    dims="band y x",
)
overpass: pd.Timestamp = pd.Timestamp("2026-06-03T17:45:21")

with catalog.transaction(message="Matched filter, June 2026") as txn:
    key: str = txn.put(
        "products/mf/S2A_20260603",
        enhancement,
        row={"kind": "product", "algo": "mf", "start_time": overpass, "end_time": overpass},
        stamp={"pipekit:pipeline_hash": "ab12"},         # what made it
    )
catalog.tag("mf-2026-06", txn.snapshot)                  # a name that never moves
latest: IcechunkGeoCatalog = catalog.at("main")          # `catalog` itself stays where it was
```

You give the `kind`, the times and any extras. The footprint, the native CRS
and the lookup cells come from the array's own grid. `txn.uri(key)` is the
row's `filepath`; store it as `parent` on whatever you compute from it.

Pass `branch="mf-trial"` to write a run you may want to throw away. A name
that does not exist yet becomes a branch at the catalog's snapshot.

**Several writers.** Two transactions that write different keys both land,
one commit each. Two that write the same key do not: the second raises
`CatalogConflictError`, naming the key. On Icechunk 2 the same error comes
when both are the first to use a new parent, such as `products/ace/`. Run the
second one again; the parent exists by then.

Files that already exist, such as a bucket of COGs, can join the collection
[without copying their pixels](reference-files.md).

## Search the collection

Open a collection with an `icechunk://<repository>@<ref>` URI, where the ref
is a branch, a tag or a snapshot id. The ref is resolved to a snapshot once,
so every query of that catalog, and every row it returns, names one state of
the data:

```python
import pandas as pd

from geocatalog import open_catalog
from geocatalog.backends import IcechunkGeoCatalog
from geocatalog.build import CollectionSchema, create_collection

create_collection(
    "memory://permian-search",
    CollectionSchema(cell_degrees=0.5, fields={"algo": "string", "eo:cloud_cover": "float64"}),
)

catalog: IcechunkGeoCatalog = open_catalog("icechunk://memory://permian-search@main")
june: IcechunkGeoCatalog = catalog.query(
    bounds=(-104.5, 30.5, -101.0, 33.5),                 # degrees; pass crs= for another CRS
    time=(pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-30")),
    where={"algo": "mf", "eo:cloud_cover": (None, 20.0)},   # under 20 %
)
snapshot: str = june.snapshot                            # record this to read the same rows later
paths: list[str] = [row.filepath for row in june.iter_rows()]   # icechunk://<repository>@<snapshot>/<group>
earlier: IcechunkGeoCatalog = june.at(snapshot)          # the same query at another ref
```

`where` takes `kind` (`scene`, `product` or `cube`) and the fields the schema
declares. A pair is a range that includes its low end and not its high end.
A row that lacks the field does not match.

To use a query as a training set, [pin it](pin-training-set.md).

`june.to_geoparquet(path)` exports the rows for tools that do not read
Icechunk. `union` and `intersect` give an in-memory catalog.

## Load the scenes

`load_tree` reads the rows of a query, one tree node per scene. Each scene
keeps its own UTM grid and is cropped to the box, so a per-scene algorithm
such as a matched filter sees the pixels that were measured, not a mosaic:

```text
two overpasses, two UTM zones          load_tree(catalog, box)

 32613, 20 m   ┌──────┐                /                    DataTree
               │  ┌───┼──┐             ├── S2A_13SER        (band, y, x), 32613
               └──┼───┘  │  32614      └── S2B_14SKA        (band, y, x), 32614
                  └──────┘
```

```python
import geoarray
import numpy as np
import pandas as pd
import xarray as xr
from geoarray import GeoArray

from geocatalog import GeoSlice, open_catalog
from geocatalog.backends import IcechunkGeoCatalog
from geocatalog.build import CollectionSchema, create_collection
from geocatalog.load import load_tree

create_collection("memory://permian-load", CollectionSchema(cell_degrees=0.5))
catalog: IcechunkGeoCatalog = open_catalog("icechunk://memory://permian-load@main")
overpass: pd.Timestamp = pd.Timestamp("2026-06-03T17:45:21")
row: dict = {"kind": "scene", "start_time": overpass, "end_time": overpass}
with catalog.transaction(message="Two overpasses") as txn:
    for name, epsg, east in (("S2A_13SER", 32613, 768_000.0), ("S2B_14SKA", 32614, 202_000.0)):
        grid: tuple = (20.0, 0.0, east, 0.0, -20.0, 3_550_000.0)       # near 102.1° W, 32.0° N
        txn.put(f"scenes/{name}", GeoArray(np.zeros((1, 600, 600), "uint16"), grid, epsg, dims="band y x"), row)

box: GeoSlice = GeoSlice(
    bounds=(-102.12, 31.97, -102.08, 32.0),
    interval=pd.Interval(pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-30"), closed="both"),
    resolution=(0.001, 0.001),                                         # not used by load_tree
    crs="EPSG:4326",
)
tree: xr.DataTree = load_tree(catalog.at("main"), box)
scenes: dict[str, dict[str, GeoArray]] = geoarray.from_datatree(tree)  # node path → variable → carrier
assert sorted(scenes) == ["/S2A_13SER", "/S2B_14SKA"]
assert scenes["/S2B_14SKA"]["values"].crs.to_epsg() == 32614
```

A row reads the snapshot in its `filepath`, so this works on a union of two
snapshots too. A catalog of GeoTIFFs gives the same kind of tree, with each
node named after its file.

## Pitfalls

- **The first query reads every row.** On Icechunk 2 that takes about 1.5 s
  per 1 000 groups of three arrays; later queries of the same catalog reuse
  the rows. Collections of a site or a campaign fit; for much larger ones,
  export to GeoParquet and query with DuckDB.

- **ρ must divide 180.** 0.1, 0.25, 0.5, 1 and 5 do; 0.7 does not.
- **Fine cells on global footprints.** A global grid touches 259 200 cells
  at 0.5°. Use 5° or more.
- **An existing repository is refused.** `create_collection` raises
  `FileExistsError` rather than write over data. An empty repository is
  completed.

The full signatures are on the
[Build API](https://jejjohnson.github.io/geotoolz/reference/catalog/api/build/)
page, and the reasons behind them in the
[design record](../design/icechunk3-collections.md).
