# Integrations API

Thin bridges from the patcher core into operator-graph frameworks, each
gated behind the matching extra. (JAX batching and the Dask bridge are
runners: see [Running at scale](run.md).)

## pipekit operator bridge (`geopatcher.integrations.pipekit`, `[pipekit]` extra)

Operator wrappers that plug a `SpatialPatcher` into a `pipekit`
`Sequential` / `Graph` pipeline:

```python
from geopatcher.integrations.pipekit import GridSampler, ApplyToChips, MergePatches
```

::: geopatcher.integrations.pipekit.GridSampler
::: geopatcher.integrations.pipekit.ApplyToChips
::: geopatcher.integrations.pipekit.MergePatches
::: geopatcher.integrations.pipekit.PatchReachWarning

## pipekit-train dataset (`geopatcher.integrations.train`, `[train]` extra)

`XarrayWindowDataset`: a pipekit-train `TrainingDataset` that samples
`(input, target)` windows along a dimension from lazy xarray / Zarr stores,
using the temporal stencils in `geopatcher.temporal.stencils`. pipekit-train
shuffles, batches and resumes it like any indexable dataset. Its
`block_batches(batch_size, seed, shard)` reads coalesced blocks with a window
shuffle and an explicit host shard, and returns an iterable of batches that
`TrainingLoop` takes as its dataset (pipekit-train 0.4.0 or later); `batch_size`
is the global batch, so each of P hosts reads `batch_size // P` windows. It moved here from `pipekit_train.xarray_window`, so
pipekit does not depend on geopatcher.

```python
from geopatcher.integrations.train import XarrayWindowDataset
```

::: geopatcher.integrations.train.XarrayWindowDataset

### Pin a training set to a snapshot

`store_version` is the token the dataset folds into its `content_hash`, so two datasets over different data never share a hash. When the data lives in an [Icechunk](https://icechunk.io/) repository, use the snapshot id: `geocloud.icechunk.open_dataset` resolves a branch or tag to the snapshot it names, reads at that snapshot, and returns the id with the Dataset (the `[icechunk]` extra of geotoolz-cloud). A later commit to the branch then leaves the dataset's bytes and its hash unchanged, and retraining on the tag reproduces the same windows.

```python
import numpy as np
import xarray as xr

from geocloud.icechunk import open_dataset, open_repo
from geopatcher.integrations.train import XarrayWindowDataset
from geopatcher.temporal.stencils import TimeStencil

# A toy hourly store, committed and tagged: (T, X) = (48, 2) float64
repo = open_repo("memory://era5-train", create=True)
session = repo.writable_session("main")
time = np.arange("2026-06-01", "2026-06-03", dtype="datetime64[h]").astype("datetime64[ns]")
store = xr.Dataset({"t2m": (("time", "x"), np.zeros((48, 2)))}, coords={"time": time, "x": [0, 1]})
store.to_zarr(session.store, group="cubes/era5", consolidated=False)
repo.create_tag("train-2026-06", session.commit("June"))

inputs: xr.Dataset
snapshot_id: str
inputs, snapshot_id = open_dataset("memory://era5-train", ref="train-2026-06", group="cubes/era5")
dataset = XarrayWindowDataset(
    {"input": inputs, "target": inputs},
    {
        "input": TimeStencil("-3h", "0h", "1h", closed="both"),   # 4 hourly steps
        "target": TimeStencil("1h", "1h", "0h", closed="both"),   # the next hour
    },
    store_version=snapshot_id,                                    # the hash names the snapshot
)
```

### Read a patch catalogue

A catalogue of pre-cut patches has one example per index along a `patch` dimension, and its input variables can differ in shape, such as a radiance cube `(C, P, P)` and a 2-D enhancement map `(P, P)`. Give every leaf a point stencil, then set `collate="dict"` so each leaf comes back as `{name: array}` with each variable's own shape, and `squeeze_point=True` so the length-one window axis of the point stencil is dropped. The splits stay contiguous by index, so a store sorted by region gives train, validation and test different regions. Both options enter the `content_hash`, and leaving them at their defaults (`collate="stack"`, `squeeze_point=False`) keeps today's outputs and hashes. `squeeze_point=True` raises `ValueError` for a stencil that spans more than one point. With `collate="stack"`, a leaf of one variable reads as `(C, P, P)` once `squeeze_point=True`.

```python
import numpy as np
import xarray as xr

from geopatcher.integrations.train import XarrayWindowDataset
from geopatcher.temporal.stencils import Stencil

N, C, P = 50, 3, 16                                  # patches, bands, pixels per side
rng = np.random.default_rng(0)
coords = {"patch": np.arange(N)}
inputs = xr.Dataset(
    {
        "radiance": (("patch", "band", "row", "col"), rng.normal(size=(N, C, P, P))),
        "delta_x": (("patch", "row", "col"), rng.normal(size=(N, P, P))),
    },
    coords=coords,
)
target = xr.Dataset({"mask": (("patch", "row", "col"), rng.random((N, P, P)) > 0.9)}, coords=coords)

point = Stencil(start=0, stop=0, step=0, closed="both")  # one patch per example
dataset = XarrayWindowDataset(
    {"input": inputs, "target": target},
    {"input": point, "target": point},
    sample_dim="patch",
    store_version="snap-abc",                         # the Icechunk snapshot id in practice
    collate="dict",
    squeeze_point=True,
)
x, y = dataset[0]
# x["radiance"]: (3, 16, 16), x["delta_x"]: (16, 16), y["mask"]: (16, 16)
```

`TrainingLoop` batches such a dataset into a dict of `(B, ...)` arrays, so a model that takes `x["radiance"]` and `x["delta_x"]` needs no knowledge of the storage layout.
