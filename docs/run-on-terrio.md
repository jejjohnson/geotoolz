# Run on terrio instead of GDAL

Run the whole stack on [terrio](https://github.com/opengeos/terrio), a pure-Rust reader, writer and warper with a rasterio-compatible API. geotoolz, georeader (the engine behind a few operators and readers) and rioxarray all `import rasterio`; terrio's `terrio.compat.install()` makes that import, and every `rasterio.*` submodule, resolve to `terrio.rio` for the whole process, so GDAL is never loaded. rasterio stays installed, since georeader and rioxarray depend on it, but nothing imports it. Nothing in geotoolz changes: the same code runs on either backend.

```bash
pip install 'geotoolz[terrio]'
```

## Switch one script

Install the alias before anything imports rasterio, so put it first:

```python
import terrio.compat

terrio.compat.install(rioxarray=False, pyogrio=False)    # rasterio only; real rioxarray and pyogrio

import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from geoarray import GeoArray

import geoops as gz

assert sys.modules["rasterio"] is sys.modules["terrio.rio"]   # every rasterio import is terrio now

# A small lon/lat scene, written by terrio through the rasterio API.
path: Path = Path(tempfile.mkdtemp()) / "scene.tif"
pixels: np.ndarray = np.arange(3 * 64 * 64, dtype=np.uint16).reshape(3, 64, 64)   # (3, 64, 64) uint16
with rasterio.open(
    path, "w", driver="GTiff", width=64, height=64, count=3, dtype="uint16",
    crs="EPSG:4326", transform=Affine(0.001, 0.0, -3.70, 0.0, -0.001, 40.42), nodata=0,
) as dst:
    dst.write(pixels)

scene: GeoArray = gz.io.ReadWindow(src=path, window=(0, 0, 64, 64))()        # (3, 64, 64) uint16 · read by terrio
utm: GeoArray = gz.Reproject(dst_crs="EPSG:32630", resampling="bilinear")(scene)  # (3, 72, 56) uint16 · warped by terrio
```

`install()` with no arguments also stands in `terrio.xarray` for rioxarray (its accessor becomes `.rio`) and `terrio.pyogrio` for pyogrio (so `geopandas.read_file` reads through terrio). Keep the real ones with `rioxarray=False` and `pyogrio=False`, as above: `terrio.xarray` has no `rioxarray.merge` or `rioxarray.rioxarray` module, which `xrops.geom` imports, and `terrio.pyogrio` cannot write GeoPackage or Shapefile files.

If rasterio was imported first, `install()` raises `terrio.compat.AlreadyImportedError` rather than leave the real library and terrio both in use.

## Switch a whole environment

A `.pth` file runs the alias at every interpreter start, so it also reaches the worker processes a `ProcessPoolExecutor` or a `spawn` context starts (an `install()` call in the parent does not):

```bash
python -c "import pathlib, site, terrio.compat; pathlib.Path(site.getsitepackages()[0], 'terrio-compat.pth').write_text(terrio.compat.PTH_LINE)"
```

Delete `terrio-compat.pth` from `site-packages` to switch back.

## Match GDAL's warps exactly

terrio sizes each warp kernel per output pixel by default, where GDAL sizes it per chunk, so a warp differs from rasterio's by a fraction of a DN at most pixels (and nearest-neighbour picks a different pixel within about 0.01 px of a pixel edge). Set terrio's GDAL mode to get GDAL's output:

```bash
export TERRIO_WARP_GRID=GDAL
```

With it, `Reproject`, `ReprojectLike`, `Resample` and `Mosaic` give the same pixels on either backend for nearest, bilinear, cubic, cubic spline and Lanczos. `average` can differ by a few DN on a handful of pixels, and in an output pixel that only partly covers the source.

## What differs

- **CRS transformations PROJ looks up in its database.** terrio builds a transformation from the two CRS definitions, so a transformation EPSG registers directly between two projected CRSs, or a datum shift chosen by area of use, is not used (hundreds of metres in the cases found). A few ESRI `.prj` methods (Rectified Skew Orthomorphic) and Wagner III are read wrongly. These are open upstream.
- **Mode on continuous data.** terrio and GDAL break ties differently on float rasters; on class maps they agree.
- **Lanczos down-sampling at odd integer ratios.** GDAL is the odd one out here; terrio matches the kernel computed by hand.
- **GDAL options.** `rasterio.Env` accepts credentials and network settings under their GDAL names; options terrio has no use for (`GDAL_CACHEMAX`, `CPL_VSIL_CURL_NON_CACHED`) are accepted and do nothing.

## Pitfalls

- An open dataset from terrio is a `terrio.rio` dataset, not a `rasterio.io.DatasetReader`; geotoolz recognises either by its members (`geoops.io.RasterDataset`), so code that checks `isinstance(ds, rasterio.io.DatasetReader)` under the alias checks against terrio's class, as intended.
- A pipeline config saved on one backend names exception classes by their rasterio path (`rasterio.errors.RasterioIOError`) on both, so it loads on either; see [Handle read failures](patcher/recipes/on-error-policies.md).
