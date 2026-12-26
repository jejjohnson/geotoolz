# geotoolz-contracts

> **What data on an edge must be.** The variables, boxes and time ranges a
> request names, and contracts that say which level, quantity and shape a
> piece of data has — imported as `geocontracts`.

## Where it comes from

A reader returns EMIT radiance, a matched filter takes it. Between the two,
both have to agree on the units, on whether the band centres are there, and
on whether the array is one scene or a gridded field. `geocontracts` is where
that agreement is written down, so the reader's tests and the operator's
input check use the same object.

```
reader ──────────────► edge ──────────────► operator
open_l1b()       L1_RADIANCE_SCENE       matched filter
                 L1 · radiance · scene
                 µW cm⁻² sr⁻¹ nm⁻¹
                 wavelengths, fwhm
```

A contract is keyed by level, quantity and shape, never by reader: an EnMAP
scene and an EMIT scene meet the same one.

## Install

```bash
pip install geotoolz-contracts            # numpy and pandas
pip install 'geotoolz-contracts[xarray]'  # + the tested xarray version
```

It imports neither xarray nor geoarray. The functions read what they are
given by its dims, attrs, data and fill value.

## Check a scene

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

The same check passes or fails on `scene.to_xarray()`, and on a
`geoarray.Scene`, whose `data` is checked. A required name may be an attribute
or a coordinate; the centres and widths of a `SpectralAxis` count as
`wavelengths` and `fwhm`.

Three contracts are ready to import. Every product of
[geoproducts](../products/concepts.md#what-a-product-holds) declares its own.

| Contract | What it is |
|---|---|
| `L1_RADIANCE_SCENE` | an optical radiance scene, in µW cm⁻² sr⁻¹ nm⁻¹, with band centres and widths |
| `L2_CH4_ENHANCEMENT_SCENE` | a methane enhancement raster of one acquisition, in ppm m |
| `L4_REANALYSIS_WIND` | ERA5's 10 m wind field: a pair, for `u10` and `v10`, in m s⁻¹ |

| Code | The field that fails |
|---|---|
| `missing_units`, `wrong_units` | the units differ from the variable's canonical ones |
| `wrong_standard_name` | the CF standard name; a missing one is only a warning |
| `out_of_range` | a value outside the variable's valid range; nodata is left out |
| `wrong_shape` | the dims cannot be a scene, a field or a collection as declared |
| `missing_<name>` | a required attribute or coordinate |
| `missing_variable` | a `Dataset` does not hold the variable |

The level and the stage are what the producer states. No array can prove them,
so `check` does not look at them.

## Level, stage and shape

| Level | Holds | Example |
|---|---|---|
| L0 | raw instrument output | altimeter telemetry |
| L1 | calibrated, georeferenced measurements | EMIT radiance |
| L2 | a geophysical variable per measurement | along-track sea level anomaly |
| L3 | L2 on a common grid or as objects, gaps left | tracks binned to a daily grid |
| L4 | any value a model or a prior supplied | an optimal-interpolation map, ERA5 |
| L5 | custom products across scenes or time | heatwave return levels |

L4 and L5 may add a stage: `forecast`, `analysis` or `reanalysis`. The other
levels are observed at their valid time, so they refuse one.

| Shape | What it is | Dims it allows |
|---|---|---|
| `scene` | one acquisition on its own geometry | `row col`, `scanline ground_pixel`, or `y x` with at most one `time` |
| `field` | a shared grid, usually with time | `lat lon`, or `y x` |
| `collection` | discrete things | `obs`, `station` or `plume` |

The definitions are those of geostack's
[level](https://github.com/jejjohnson/geostack/issues/486) and
[shape](https://github.com/jejjohnson/geostack/issues/487) decisions.

## Variables

`REGISTRY` maps a short name to a `Variable`: its CF standard name, units,
valid range, and the name each archive uses.

```python
from geocontracts import SSH, resolve

resolve("ssh") is SSH  # True
SSH.units  # 'm'
SSH.for_source("cmems")  # 'zos'
```

`register` adds one of your own. `validate_variable` compares an array with a
`Variable`, and `apply_cf_attrs` puts its CF attributes on.
