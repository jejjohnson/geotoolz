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

## Pitfalls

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
