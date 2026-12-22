# Lagrangian (particles)

A map of currents can look right on its grid and still carry a drifter to the wrong coast, because small errors in the velocity add up along a path. `xrops.lagrangian` holds the pieces to check that: where particles start, and the form every trajectory takes.

## The trajectory Dataset

A trajectory Dataset has the dims `particle` and `time`. Simulated tracks and observed drifters share it, so a diagnostic never asks which one it was given.

| Name | Dims | What it holds |
|---|---|---|
| `lon`, `lat` | `(particle, time)` | Positions in degrees, with CF `standard_name` and `units`; NaN where a particle has none |
| `time` | `(time,)` | `datetime64` coordinate |
| `particle_id` | `(particle,)` | Integer coordinate |
| anything else | any | A field sampled along the path, such as `sst(particle, time)` |

The Dataset carries `featureType="trajectory"`.

::: xrops.lagrangian
    options:
      members:
        - validate_trajectory
        - make_trajectory
        - seed_particles
        - SeedParticles
