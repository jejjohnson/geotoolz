# Lagrangian (particles)

A map of currents can look right on its grid and still carry a drifter to the wrong coast, because small errors in the velocity add up along a path. `xrops.lagrangian` holds the pieces to check that: the form every trajectory takes, where particles start, how they move and what the flow did to them.

## The trajectory Dataset

A trajectory Dataset has the dims `particle` and `time`. Simulated tracks and observed drifters share it, so a diagnostic never asks which one it was given.

| Name | Dims | What it holds |
|---|---|---|
| `lon`, `lat` | `(particle, time)` | Positions in degrees, with CF `standard_name` and `units`; NaN where a particle has none |
| `time` | `(time,)` | `datetime64` coordinate |
| `particle_id` | `(particle,)` | Integer coordinate |
| anything else | any | A field sampled along the path, such as `sst(particle, time)` |

The Dataset carries `featureType="trajectory"`.

## Observed drifters

`from_gdp` reads the Global Drifter Program and `from_cmems_drifter` the files of the Copernicus Marine in-situ centre. Both return the Dataset above, on every time at which one of the drifters reports, so a real track can go wherever a simulated one does.

```python
from geocontracts import BBox, TimeRange
from xrops.lagrangian import from_gdp

drifters = from_gdp(
    "https://noaa-oar-hourly-gdp-pds.s3.amazonaws.com/latest/gdp-v2.01.1.zarr",
    time=TimeRange.parse("2019-06-01", "2019-06-30"),
    bbox=BBox(-70, -50, 30, 45),
)
with_drogue = drifters[["lon", "lat"]].where(drifters.drogue_status == 1)
```

- **The box picks drifters.** It does not cut their tracks: a track that ends at the edge of a box cannot be compared with one that crosses it.
- **The drogue matters.** A drifter that has lost its drogue slips with the wind. GDP says so in `drogue_status` (1 with, 0 without), Copernicus in `DROGUE_TEST` (1 with, 3 without, 0 unknown).
- **What is known of each drifter** stays with it on `particle`, such as `WMO` and `deploy_date` for GDP and `platform_code` for Copernicus.

Reading a Zarr store needs `zarr`, and one behind a URL `fsspec` and `aiohttp` as well.

## From a velocity to transport

```text
velocity (time, lat, lon) ──┬── seed_particles ── advect_particles ──┬── pair_dispersion
                            │                                        ├── residence_time
                            │                                        └── connectivity_matrix
                            └── seed_particles ── ftle
```

A surface current from a model or from altimetry, and drifters released in the Alboran Sea:

```python
from xrops.lagrangian import (
    advect_particles, connectivity_matrix, ftle, residence_time, seed_particles
)

seeds = seed_particles(ds, strategy="region", region=alboran, spacing=0.05)
tracks = advect_particles(ds, seeds, u_var="uo", v_var="vo", dt="1h")
origin = advect_particles(ds, tracks, u_var="uo", v_var="vo", dt="-1h")  # and back

days = residence_time(tracks, regions=basins) / 86400
where = connectivity_matrix(tracks, regions=basins)
barriers = ftle(ds, seeds, integration_time="10D", u_var="uo", v_var="vo")
```

Advection, residence, connectivity and FTLE are computed by [tracerax](https://github.com/jejjohnson/tracerax) on JAX: install the `lagrangian` extra. The schema, the readers, the seeding and the pair dispersion (diagnostix) need no extra.

To score a current against drifters, release particles on them again and again, because a long track mostly says that the ocean is chaotic. `advect_releases` starts at every time of the Dataset it is given, in one compiled run, and returns one trajectory Dataset per release:

```python
import pandas as pd
from xrops.lagrangian import advect_releases

every_five_days = pd.date_range("2019-06-02", periods=5, freq="5D")
starts = with_drogue.sel(time=every_five_days)
releases = advect_releases(ds, starts, dt="1h", steps=5 * 24)  # five Datasets
```

- **On the sphere.** Positions move as unit vectors, so a pole or the date line is no special place.
- **At the coast.** A missing velocity is left out of the bilinear mean, so a particle still moves in the last half cell of water. Where all four neighbours are missing, it stops: NaN from then on.
- **At the edge.** A particle that leaves the grid is NaN from then on, and `lifetime_steps` says when. A run may not leave the times of the data.

::: xrops.lagrangian
    options:
      members:
        - validate_trajectory
        - make_trajectory
        - from_gdp
        - from_cmems_drifter
        - seed_particles
        - SeedParticles
        - advect_particles
        - AdvectParticles
        - advect_releases
        - pair_dispersion
        - PairDispersion
        - residence_time
        - ResidenceTime
        - connectivity_matrix
        - ConnectivityMatrix
        - ftle
        - FTLE
