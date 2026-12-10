# IO

Reader and writer source/sink operators. For HDF / HDF-EOS / NetCDF-CF
reads and their extras, see [Read HDF and NetCDF files](../io.md).

- **Window / bounds readers:** `ReadWindow`, `ReadBounds`, `ReadCenterCoords`, `ReadPolygon`,
  `ReadTile`, `ReadToCRS`, `ReadReprojectLike`
- **Multi-format:** `ReadHDF` (HDF5/HDF4 dispatch), `ReadNetCDF` (CF mask/scale + group nav)
- **Cloud / catalog source:** `LoadFromEE`, `LoadFromSTAC`
- **Writers:** `WriteGeoTIFF`, `WriteCOG`, `WriteZarr`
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

::: geoops.io
