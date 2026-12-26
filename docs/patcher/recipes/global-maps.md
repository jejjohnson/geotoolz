# Patch the globe in km

Compute a global map one region at a time, on a grid of longitude and latitude,
and join the regions without a seam. The regions have one size in km, so they are
as wide at 60° as at the equator, and one over the date line is a single patch.

Use it for a method that solves a region of about 1,000 km, such as an
interpolation of altimeter tracks. Skip it for a method that takes the whole globe
at once.

## Cut, map and join

```python
import numpy as np
import xarray as xr

import geopatcher as gp

lat, lon = np.arange(-59.5, 60.0), np.arange(-179.5, 180.0)
wave = np.cos(np.deg2rad(lat))[:, None] * np.sin(np.deg2rad(3 * lon))
grid = xr.DataArray(wave, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
sea = np.ones(grid.shape, dtype=bool)
sea[60:100, 200:300] = False                            # a made-up continent


def strip_km(lat: float, lon: float) -> float:
    """Wider towards the equator, where eddies are larger, with a cap."""
    return min(150.0 / max(abs(np.sin(np.deg2rad(lat))), 0.01), 500.0)


field: gp.fields.XarrayField = gp.fields.XarrayField(grid)
patcher: gp.SpatialPatcher = gp.SpatialPatcher(
    geometry=gp.spatial.geometry.GeodesicBox(size_km=1100.0),
    sampler=gp.spatial.sampler.GeodesicStride(overlap_km=strip_km, sea=sea),
    window=gp.spatial.window.LinearEdge(width_km=strip_km),
    aggregation=gp.spatial.aggregation.OverlapAdd(),
)


def solve(patch: gp.Patch) -> np.ndarray:
    """Stand-in for a mapping method on one region."""
    box = patch.indices
    west, south, east, north = box.bounds               # degrees, west < east always
    x, y = box.east_km, box.north_km                    # km from box.centre
    return np.asarray(patch.data) + 0.0 * (y[:, None] + x)


# one patch in memory at a time
joined = patcher.merge(
    (patch.with_data(solve(patch)) for patch in patcher.split(field)), field.domain
)
assert np.allclose(joined[sea], wave[sea])
```

A box without sea is left out. The strip can be one number instead of a function.
It must be less than the box everywhere, so cap one that grows towards the equator.

The box is flat: `box.length_error` is how far `east_km` is off at its northern
and southern edge, 5 % for 1,100 km at 30° and 15 % at 60°.

## Join results that were saved

Anchors are plain numbers, so a `PatchJournal` keeps them and a run goes on where
it stopped ([Journal and resume](journal-and-resume.md)). The anchor alone gives
the cells and the weights back, without the field:

```python
import geopatcher as gp


def saved(results: dict[tuple[float, float], np.ndarray]):
    for anchor, data in results.items():
        box = patcher.geometry.neighborhood(field.domain, anchor)
        weights = patcher.window.patch_weights(box)
        yield gp.Patch(data=data, anchor=anchor, indices=box, weights=weights)


results = {patch.anchor: solve(patch) for patch in patcher.split(field)}
again = patcher.aggregation.merge(saved(results), field.domain)
assert np.allclose(again[sea], wave[sea])
```

`box.get_config()` holds the centre, the bounds and the cells as plain numbers, for
a job of its own.

## Look for seams

The variance over patches, from the same results, says how much neighbours differ.
`xrops.metrics.seam_scores` turns it into one number, and compares the error in the
strips with the error inside against a satellite that was left out:

```python
import geopatcher as gp

spread = gp.spatial.aggregation.Variance().merge(saved(results), field.domain)
assert np.nanmax(spread) < 1e-20                        # the stand-in has no seam
```
