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

``validate_trajectory`` checks it. ``from_gdp`` and ``from_cmems_drifter`` read
observed drifters into it, and ``seed_particles`` (``SeedParticles``)
makes the first one: particles on a grid, in a region or at given points.
``advect_particles`` carries them along a velocity field (``advect_releases`` from
several release times), and ``pair_dispersion``, ``residence_time``,
``connectivity_matrix`` and ``ftle`` say what the flow did to them.

The numbers come from tracerax, which runs on JAX: install the ``[lagrangian]``
extra. The schema, the readers, the seeding and ``pair_dispersion`` (diagnostix)
need no extra.
"""

from xrops.lagrangian._src.advect import advect_particles, advect_releases
from xrops.lagrangian._src.diagnostics import (
    connectivity_matrix,
    ftle,
    pair_dispersion,
    residence_time,
)
from xrops.lagrangian._src.drifters import from_cmems_drifter, from_gdp
from xrops.lagrangian._src.schema import make_trajectory, validate_trajectory
from xrops.lagrangian._src.seed import seed_particles
from xrops.lagrangian.operators import (
    FTLE,
    AdvectParticles,
    ConnectivityMatrix,
    PairDispersion,
    ResidenceTime,
    SeedParticles,
)


__all__ = [
    "FTLE",
    "AdvectParticles",
    "ConnectivityMatrix",
    "PairDispersion",
    "ResidenceTime",
    "SeedParticles",
    "advect_particles",
    "advect_releases",
    "connectivity_matrix",
    "from_cmems_drifter",
    "from_gdp",
    "ftle",
    "make_trajectory",
    "pair_dispersion",
    "residence_time",
    "seed_particles",
    "validate_trajectory",
]
