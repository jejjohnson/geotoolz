# IO

Reader and writer source/sink operators. For HDF / HDF-EOS / NetCDF-CF
reads and their extras, see [Read HDF and NetCDF files](../io.md).

- **Window / bounds readers:** `ReadWindow`, `ReadBounds`, `ReadCenterCoords`, `ReadPolygon`,
  `ReadTile`, `ReadToCRS`, `ReadReprojectLike`
- **Multi-format:** `ReadHDF` (HDF5/HDF4 dispatch), `ReadNetCDF` (CF mask/scale + group nav)
- **Cloud / catalog source:** `LoadFromEE`, `LoadFromSTAC`
- **Writers:** `WriteGeoTIFF`, `WriteCOG`, `WriteZarr`, `WriteIcechunk` (returns an `IcechunkWrite`)
- **Base classes:** `SourceOperator`, `SinkOperator`, `GeoToolzIOError`

`ReadHDF`, `ReadNetCDF` and `WriteCOG` are operators over geotoolz-cloud's
readers and writer ([`geocloud.hdf`](../../cloud/how-to/hdf.md),
[`geocloud.cog.write_cog`](../../cloud/how-to/write-cogs.md)), so they read
and write local paths and bucket URIs alike.

## The Zarr layout

`WriteZarr` writes the Dataset that `GeoArray.to_xarray` builds, so a store it wrote opens with `xr.open_zarr` and reads back with `GeoArray.from_xarray` on the same grid. A group holds:

```text
products/mf/S2A_20260601/
├── values        # (band, y, x) data; attrs: grid_mapping = "spatial_ref", fill_value
├── band, y, x    # 1-D coordinates (band when the carrier has band names)
└── spatial_ref   # 0-d; attrs: crs_wkt, GeoTransform ("c a b f d e", GDAL order)
```

`store` is a URI, opened as plain Zarr, or any Zarr store object, such as an Icechunk session's store:

```python
import icechunk
import numpy as np
import xarray as xr
from geoarray import GeoArray

from geoops import io

enhancement = GeoArray(
    np.zeros((1, 4, 5), np.float32), (10.0, 0.0, 500000.0, 0.0, -10.0, 4000000.0),
    "EPSG:32631", fill_value=np.nan, dims="band y x",
)                                                                     # (1, H, W) float32
io.WriteZarr(store="out.zarr", group="products/mf/S2A_20260601")(enhancement)  # a URI

repo = icechunk.Repository.create(icechunk.in_memory_storage())
session = repo.writable_session("main")
io.WriteZarr(store=session.store, group="products/mf/S2A_20260601")(enhancement)  # a store object
back: GeoArray = GeoArray.from_xarray(
    xr.open_zarr(session.store, group="products/mf/S2A_20260601", consolidated=False)["values"]
)
```

A store object is runtime-only: the operator's config records `store` as `None`, and `Operator.from_state` refuses to rebuild it.

## Write to an Icechunk repository

`WriteIcechunk` writes one `GeoArray`, or a dict of them on one grid, as a group of an [Icechunk](https://icechunk.io/) repository in the same layout, commits, and returns an `IcechunkWrite` with the snapshot id. A pipeline records that id beside its database rows, and the group at that snapshot holds the same bytes whatever is committed later. The repository is opened through `geocloud.icechunk` with the registered credentials (the `icechunk` extra).

```python
import numpy as np
from geoarray import GeoArray

from geoops import io

grid = {"transform": (60.0, 0.0, 500000.0, 0.0, -60.0, 4000000.0), "crs": "EPSG:32612", "dims": "y x"}
delta_x = GeoArray(np.zeros((4, 5), np.float32), fill_value=np.nan, **grid)   # (H, W) float32
quality = GeoArray(np.ones((4, 5), bool), fill_value=False, **grid)          # (H, W) bool

written: io.IcechunkWrite = io.WriteIcechunk(
    repo="memory://emit-products", group="S1/mf", message="scene S1"
)({"delta_x": delta_x, "quality": quality})
written.snapshot_id                                                          # str
```

`commit="none"` writes into one pending session and returns `snapshot_id=None`; `commit_pending()` then commits every write since as one snapshot.

::: geoops.io
