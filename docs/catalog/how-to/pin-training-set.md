# Pin a training set to a snapshot

Define a training set as a query of an Icechunk collection at one snapshot,
so that it holds the same samples next month and gets a new version when
its definition changes. You need the `[icechunk]` extra, and a collection
with a few products in it
([Create an Icechunk collection](create-icechunk-collection.md)).

## Why pin

A collection grows. "All matched-filter products with under 10 % cloud, over
the Permian, June 2026" keeps 40 scenes today and 43 after a late
reprocessing. A model card that records only the query cannot say which. A
snapshot never changes, so the query and the snapshot together name one set:

```text
 snapshot σ ──┐
              ├── paths()        which groups, the same at any later time
 query    S ──┘
              └── fingerprint()  SHA256(σ ∥ S), the version of the set
```

## Pin the query

```python
import numpy as np
import pandas as pd
from geoarray import GeoArray

from geocatalog import open_catalog
from geocatalog.backends import IcechunkGeoCatalog, PinnedQuery
from geocatalog.build import CollectionSchema, create_collection

create_collection(
    "memory://permian-train",
    CollectionSchema(cell_degrees=0.5, fields={"algo": "string", "eo:cloud_cover": "float64"}),
)
catalog: IcechunkGeoCatalog = open_catalog("icechunk://memory://permian-train@main")
with catalog.transaction(message="Matched filter, June 2026") as txn:
    for day, cloud in ((3, 2.0), (8, 45.0), (13, 6.0)):
        overpass: pd.Timestamp = pd.Timestamp(f"2026-06-{day:02d}T17:45:21")
        txn.put(
            f"products/mf_{day:02d}",
            GeoArray(np.zeros((1, 64, 64), "float32"),   # 20 m, UTM 13N
                     (20.0, 0.0, 600_000.0, 0.0, -20.0, 3_550_000.0), 32613, dims="band y x"),
            row={"kind": "product", "algo": "mf", "eo:cloud_cover": cloud,
                 "start_time": overpass, "end_time": overpass},
        )
catalog.tag("train-2026-06", txn.snapshot)               # a name for the model card

training: PinnedQuery = (
    catalog.at("train-2026-06")
    .query(bounds=(-104.5, 30.5, -101.0, 33.5), time=("2026-06-01", "2026-06-30"))
    .pin(where={"kind": "product", "algo": "mf", "eo:cloud_cover": (None, 10.0)})
)
paths: list[str] = training.paths()                      # group paths inside the repository
assert paths == ["products/mf_03", "products/mf_13"]
version: str = training.fingerprint()                    # 64 hex digits
```

`pin` takes a `GeoSlice` and `where`, and keeps the queries already applied.

## Train on it

Open the groups in `paths` at the same snapshot, and pass the fingerprint as
the dataset's `store_version`. geopatcher folds it into `content_hash()`,
which names the exact training set:

<!-- docs-check: skip -->
```python
from geopatcher.integrations.train import XarrayWindowDataset

dataset = XarrayWindowDataset(
    open_training_inputs(paths),        # yours: {"input": Dataset, "target": Dataset}
    stencils,
    store_version=version,
)
dataset.content_hash()                  # record this with the model
```

## What changes the version

| Change | `paths()` | `fingerprint()` |
| --- | --- | --- |
| A product is added on `main` | same | same |
| Pin at a later tag | may change | changes |
| Another box, interval or filter | may change | changes, even if the same rows are kept |
| The same queries chained in another order | same | same |
| The repository is copied to another bucket | same | same |

The version covers what you asked for, not only what it kept. Two boxes that
happen to keep the same scenes are two definitions, and would differ on a
later snapshot.
