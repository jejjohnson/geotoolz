"""Oceanography physics operators.

Layer-0 primitives are implemented in :mod:`xrops.ocn._src` and
re-exported here.

Content:

- Kinematic and geostrophic quantities: Coriolis parameter, stream
  function, geostrophic / ageostrophic velocities, (eddy) kinetic
  energy, velocity magnitudes, relative / absolute / shear /
  curvature vorticity, divergence, enstrophy, strain components,
  Okubo–Weiss parameter, tracer advection, frontogenesis,
  barotropic potential vorticity, Brunt–Väisälä frequency, mixed
  layer depth.
- SSH composition from altimetry products (``calculate_ssh_alongtrack``).
- The net heat flux at the surface (``net_heat_flux``).
- Variable attribute harmonization (``ValidateSSH``, ``ValidateVelocity``).
- Layer-1 ``Operator`` wrappers (:mod:`xrops.ocn.operators`), all
  re-exported here.

All finite-differencing of lon/lat fields goes through
:mod:`xrops.grad`, which converts lon/lat (degrees) to metric
``∂/∂x`` and ``∂/∂y`` and applies the spherical curvature corrections.
"""

from xrops.ocn._src.fluxes import net_heat_flux
from xrops.ocn._src.kinematics import (
    absolute_vorticity,
    advection,
    ageostrophic_velocities,
    brunt_vaisala_frequency,
    coriolis_normalized,
    coriolis_parameter,
    curvature_vorticity,
    density_from_ts,
    divergence,
    eddy_kinetic_energy,
    enstrophy,
    f_beta_plane,
    frontogenesis,
    geostrophic_velocities,
    horizontal_velocity_magnitude,
    kinetic_energy,
    lapse_rate,
    mixed_layer_depth,
    okubo_weiss,
    potential_vorticity_barotropic,
    relative_vorticity,
    shear_strain,
    shear_vorticity,
    strain_magnitude,
    streamfunction,
    tensor_strain,
    velocity_magnitude,
)
from xrops.ocn._src.ssh import (
    calculate_ssh_alongtrack,
    calculate_ssh_unfiltered,
)
from xrops.ocn.operators import (
    AbsoluteVorticity,
    Advection,
    AgeostrophicVelocities,
    BruntVaisalaFrequency,
    CalculateSSHAlongtrack,
    CoriolisNormalized,
    CurvatureVorticity,
    Divergence,
    EddyKineticEnergy,
    Enstrophy,
    Frontogenesis,
    GeostrophicVelocities,
    HorizontalVelocityMagnitude,
    KineticEnergy,
    LapseRate,
    MixedLayerDepth,
    NetHeatFlux,
    OkuboWeiss,
    PotentialVorticityBarotropic,
    RelativeVorticity,
    ShearStrain,
    ShearVorticity,
    StrainMagnitude,
    Streamfunction,
    TensorStrain,
    ValidateSSH,
    ValidateVelocity,
    VelocityMagnitude,
)


__all__ = [
    "AbsoluteVorticity",
    "Advection",
    "AgeostrophicVelocities",
    "BruntVaisalaFrequency",
    "CalculateSSHAlongtrack",
    "CoriolisNormalized",
    "CurvatureVorticity",
    "Divergence",
    "EddyKineticEnergy",
    "Enstrophy",
    "Frontogenesis",
    "GeostrophicVelocities",
    "HorizontalVelocityMagnitude",
    "KineticEnergy",
    "LapseRate",
    "MixedLayerDepth",
    "NetHeatFlux",
    "OkuboWeiss",
    "PotentialVorticityBarotropic",
    "RelativeVorticity",
    "ShearStrain",
    "ShearVorticity",
    "StrainMagnitude",
    "Streamfunction",
    "TensorStrain",
    "ValidateSSH",
    "ValidateVelocity",
    "VelocityMagnitude",
    "absolute_vorticity",
    "advection",
    "ageostrophic_velocities",
    "brunt_vaisala_frequency",
    "calculate_ssh_alongtrack",
    "calculate_ssh_unfiltered",
    "coriolis_normalized",
    "coriolis_parameter",
    "curvature_vorticity",
    "density_from_ts",
    "divergence",
    "eddy_kinetic_energy",
    "enstrophy",
    "f_beta_plane",
    "frontogenesis",
    "geostrophic_velocities",
    "horizontal_velocity_magnitude",
    "kinetic_energy",
    "lapse_rate",
    "mixed_layer_depth",
    "net_heat_flux",
    "okubo_weiss",
    "potential_vorticity_barotropic",
    "relative_vorticity",
    "shear_strain",
    "shear_vorticity",
    "strain_magnitude",
    "streamfunction",
    "tensor_strain",
    "velocity_magnitude",
]
