"""Particles and trajectories on labelled velocity fields.

Every function here takes or returns a **trajectory Dataset**, and an observed
drifter track in the same form can take the place of a simulated one:

- dims ``particle`` and ``time``;
- data variables ``lon(particle, time)`` and ``lat(particle, time)`` in degrees,
  with the CF ``standard_name`` (``longitude``, ``latitude``) and ``units``
  (``degrees_east``, ``degrees_north``), NaN where a particle has no position;
- coordinates ``time`` (``datetime64``, on ``time``) and ``particle_id``
  (integer, on ``particle``);
- the attribute ``featureType="trajectory"``;
- any other variable, such as a sampled ``sst(particle, time)``, is allowed.

``validate_trajectory`` checks it, and ``seed_particles`` (``SeedParticles``)
makes the first one: particles on a grid, in a region or at given points.
"""

from xrops.lagrangian._src.schema import make_trajectory, validate_trajectory
from xrops.lagrangian._src.seed import seed_particles
from xrops.lagrangian.operators import SeedParticles


__all__ = [
    "SeedParticles",
    "make_trajectory",
    "seed_particles",
    "validate_trajectory",
]
