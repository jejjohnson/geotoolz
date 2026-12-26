# geotoolz-contracts

What data on an edge must be (import name `geocontracts`): the CF variable
registry, bounding boxes and time ranges, and contracts that say which level,
quantity and shape a piece of data has.

The archive readers and the xarray operators share this vocabulary, so it
sits at the bottom of the workspace. It imports neither xarray nor geoarray;
its functions take what either provides.

## Install

```bash
pip install geotoolz-contracts            # numpy and pandas
pip install 'geotoolz-contracts[xarray]'  # + the tested xarray version
```

## Quickstart

Check an EMIT-like radiance swath against the L1 radiance contract. The
report names the field that fails.

```python
import numpy as np
from geoarray import GeoSwath

from geocontracts import L1_RADIANCE_SCENE

# Shapes: C = 2 bands, (H, W) = (3, 4) swath pixels
lat, lon = np.meshgrid(np.linspace(40, 41, 3), np.linspace(-4, -3, 4), indexing="ij")
scene: GeoSwath = GeoSwath(
    np.ones((2, 3, 4), dtype=np.float32),  # (C, H, W) float32
    lat,  # (H, W)
    lon,  # (H, W)
    crs="EPSG:4326",
    dims=("band", "row", "col"),
    attrs={"units": "uW cm-2 sr-1 nm-1", "wavelengths": (2122.0, 2300.0)},
)
report = L1_RADIANCE_SCENE.check(scene)
[issue.code for issue in report.errors()]  # ['missing_fwhm']
```

State what a reader or an operator returns with a contract of your own:

```python
from geocontracts import Contract

# ERA5's 10 m eastward wind, on (time, lat, lon)
era5_u10 = Contract("L4", "u10", "field", stage="reanalysis")
```

Resolve a variable, and describe a request for it:

```python
from geocontracts import BBox, TimeRange, resolve

ssh = resolve("ssh")
ssh.units  # 'm'
ssh.for_source("cmems")  # 'zos'
gulf_stream = BBox(-80, -50, 30, 45)  # lon_min, lon_max, lat_min, lat_max
january = TimeRange.parse("2020-01-01", "2020-01-31")
```

## What's inside

| Name | Purpose |
|---|---|
| `Contract` | `Level` × `Variable` × `Shape`, the metadata it requires, and a `Stage` for L4 and L5; `check` returns a `ValidationReport` |
| `L1_RADIANCE_SCENE` | An optical radiance scene: µW cm⁻² sr⁻¹ nm⁻¹, with `wavelengths` and `fwhm` |
| `L2_CH4_ENHANCEMENT_SCENE`, `L4_REANALYSIS_WIND` | A methane enhancement scene in ppm m; the pair of contracts of ERA5's 10 m wind |
| `Variable`, `REGISTRY`, `resolve`, `register` | CF names, canonical units, per-source aliases and valid ranges; each entry is also importable by name (`SST`, `U10`) |
| `validate_variable`, `validate_dataset`, `apply_cf_attrs` | Compare an array with its `Variable`, or put its CF attributes on |
| `BBox`, `TimeRange`, `DepthRange`, `PressureLevels` | What a request asks for, with the serialisers of CMEMS and CDS |
| `subset_bbox`, `subset_time`, `subset_where` | Subset an xarray dataset |
| `geocontracts.cf` | Coordinate validators, time decoding, and renames to and from CF standard names |

The levels and stages are those of
[geostack #486](https://github.com/jejjohnson/geostack/issues/486), the shapes
those of [geostack #487](https://github.com/jejjohnson/geostack/issues/487).
