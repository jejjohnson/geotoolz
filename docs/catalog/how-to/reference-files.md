# Reference files without copying them

Add COGs and NetCDF-4 files to an Icechunk collection by reference: the
collection stores where each tile is, and the pixels stay in the files. A
year of Sentinel-2 over a site becomes searchable and readable as one store,
at the cost of a few kilobytes per scene. You need the `[virtual]` extra, and
a collection
([Create an Icechunk collection](create-icechunk-collection.md)).

## What is stored

```text
 s3://cogs/T13SER_20260603.tif           collection
┌───────────────────────────────┐        scenes/T13SER_20260603/
│ header │ tile 0 │ tile 1 │ …  │          values   (band, y, x)
└────────┴────────┴────────┴────┘            chunk 0 → (url, offset, length)
             ▲        ▲                      chunk 1 → (url, offset, length)
             └────────┴───────────────       x, y, spatial_ref   (written)
                                             row                 (written)
```

A read of a small box fetches the tiles that touch it, straight from the
file, as a COG reader would.

## Ingest

```python
import tempfile
from pathlib import Path

import geoarray
import numpy as np
import pandas as pd
import rasterio
from geoarray import GeoArray
from rasterio.transform import from_origin

from geocatalog import GeoSlice, open_catalog
from geocatalog.backends import IcechunkGeoCatalog
from geocatalog.build import CollectionSchema, create_collection, ingest_virtual
from geocatalog.load import load_tree

# Two small tiled GeoTIFFs stand in for the bucket.
folder: Path = Path(tempfile.mkdtemp())
pixels: np.ndarray = np.arange(2 * 512 * 512, dtype="uint16").reshape(2, 512, 512)
for day in ("20260603", "20260608"):
    with rasterio.open(
        folder / f"T13SER_{day}.tif", "w", driver="GTiff", count=2, height=512, width=512,
        dtype="uint16", crs="EPSG:32613", transform=from_origin(600_000, 3_550_000, 20, 20),
        tiled=True, blockxsize=256, blockysize=256, compress="deflate",
    ) as dst:
        dst.write(pixels)


def key(url: str) -> str:
    return f"scenes/{Path(url).stem}"


def row(url: str) -> dict:
    day: pd.Timestamp = pd.Timestamp(Path(url).stem.partition("_")[2])
    return {"kind": "scene", "start_time": day, "end_time": day}


create_collection("memory://site-cogs", CollectionSchema(cell_degrees=0.5))
catalog: IcechunkGeoCatalog = open_catalog("icechunk://memory://site-cogs@main")
snapshot: str = ingest_virtual(
    catalog,
    sorted(str(path) for path in folder.glob("*.tif")),    # or s3://, gs://, https:// URLs
    key=key,
    row=row,
    message="Sentinel-2, site, June 2026",
)
```

All the files and their rows land in one commit. If one of them cannot be
referenced, none is added.

## Read

Icechunk reads nothing outside the repository until you say where it may.
Name the bucket (`"s3://cogs/"`) or, for local files, their directory:

```python
box: GeoSlice = GeoSlice(
    bounds=(-103.94, 32.05, -103.92, 32.07),
    interval=pd.Interval(pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-30"), closed="both"),
    resolution=(0.001, 0.001),                             # not used by load_tree
    crs="EPSG:4326",
)
tree = load_tree(
    catalog.at(snapshot), box, virtual_prefixes=(f"{folder.as_uri()}/",)
)
scene: GeoArray = geoarray.from_datatree(tree)["/T13SER_20260603"]["values"]
assert scene.crs.to_epsg() == 32613                        # each scene on its own grid
```

Credentials come from `geocloud.credentials`, for you and for every other
reader. The collection stores how to reach a bucket (region, endpoint,
anonymous access) and never a secret. Without `virtual_prefixes` the read
fails with Icechunk's own error.

To read with xarray instead, open the repository with
`geocloud.icechunk.open_repo(uri, virtual_prefixes=…)`. Readers of virtual
COGs need the `[virtual]` extra too, for the TIFF codecs.

## Swaths: EMIT radiance

An EMIT L1B granule holds 285 bands in sensor geometry, about 1.8 GB. It has
no regular grid, so tell the ingest where its LOC file is. You need the
`[swath]` extra:

```text
 EMIT_L1B_RAD_….nc  ── radiance (row, col, band) ──► referenced
 EMIT_L1B_LOC_….nc  ── lat, lon (row, col) ────────► written, about 25 MB
                       glt_x, glt_y (ortho_y, ortho_x)
```

```python
import pandas as pd
import xarray as xr
from geoarray import GeoSwath
from geocloud.icechunk import open_repo

from geocatalog.backends import IcechunkGeoCatalog
from geocatalog.build import SwathGeoreference, ingest_virtual


def ingest_emit(catalog: IcechunkGeoCatalog, folder: str, day: pd.Timestamp) -> GeoSwath:
    """Reference one granule of a bucket, and open it again."""
    snapshot: str = ingest_virtual(
        catalog,
        [f"{folder}/EMIT_L1B_RAD_001_20261014T171512_2428711_004.nc"],
        key=lambda url: "scenes/2428711_004",
        row=lambda url: {"kind": "scene", "start_time": day, "end_time": day},
        georeference=SwathGeoreference(loc=lambda url: url.replace("_RAD_", "_LOC_")),
        message="EMIT L1B, 14 Oct 2026",
    )
    repo = open_repo(catalog.uri, virtual_prefixes=("s3://my-emit/",))
    store = repo.readonly_session(snapshot_id=snapshot).store
    scene: xr.Dataset = xr.open_zarr(store, group="scenes/2428711_004", consolidated=False)
    return GeoSwath.from_xarray(scene["radiance"].isel(band=slice(240, 285)))   # the CH₄ window
```

The group has the names `geoproducts.emit.open_l1b` gives, so code written
for one reads the other. `load_tree` crops grids and does not read swaths.

## Ingest again

Run the same ingest every day on whatever the bucket holds. A file that is
already there under its key is skipped, and if nothing is new there is no
commit. A file that was reprocessed under the same URL raises
`CatalogConflictError`; give the new version its own key.

## The files must not move or change

A reference is an address. If the file moves or is deleted, the scene can no
longer be read, in any snapshot. If it is replaced, the read fails rather
than return other bytes: each reference carries the time the file was last
modified. Reference archives that keep their files, and copy the pixels of
anything short-lived.

## Which files work

| File | |
| --- | --- |
| Tiled GeoTIFF or COG, with deflate, LZW, ZSTD or LERC | yes, as one `values` array |
| NetCDF-4 or HDF5, on a regular grid | yes, the variables of the root group under their own names |
| EMIT L1B radiance, with its LOC file | yes, with `SwathGeoreference` |
| Striped TIFF | no: a strip is not a tile |
| JPEG 2000 (`.jp2`, as Sentinel-2 SAFE) | no: its tiles are not separate byte ranges |
| TIFF with an internal mask, or missing tiles | no: the mask or the gaps would be lost |
| Float TIFF, bands interleaved by pixel, predictor 3 | no: the codec cannot read it |
| Azure (`az://`) | not yet |

A file that does not work raises `VirtualIngestError`, naming it. Read it and
write its pixels with
[`catalog.transaction`](create-icechunk-collection.md#write-products-into-it).

A NetCDF-4 file needs a CRS: a CF grid mapping, or latitude and longitude in
degrees, which are taken as WGS 84. Packed integers (`scale_factor`) stay
packed in the file, and `load_tree` unpacks them.

Ingest a site or a campaign, not a mission's archive: the memory of an
Icechunk commit grows with the size of the repository.
