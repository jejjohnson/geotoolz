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

Advection, residence, connectivity and FTLE are computed by [tracerax](https://github.com/jejjohnson/tracerax) on JAX: install the `lagrangian` extra. The schema, the seeding and the pair dispersion (diagnostix) need no extra.

- **On the sphere.** Positions move as unit vectors, so a pole or the date line is no special place.
- **At the coast.** A missing velocity is left out of the bilinear mean, so a particle still moves in the last half cell of water. Where all four neighbours are missing, it stops: NaN from then on.
- **At the edge.** A particle that leaves the grid is NaN from then on, and `lifetime_steps` says when. A run may not leave the times of the data.

::: xrops.lagrangian
    options:
      members:
        - validate_trajectory
        - make_trajectory
        - seed_particles
        - SeedParticles
        - advect_particles
        - AdvectParticles
        - pair_dispersion
        - PairDispersion
        - residence_time
        - ResidenceTime
        - connectivity_matrix
        - ConnectivityMatrix
        - ftle
        - FTLE
