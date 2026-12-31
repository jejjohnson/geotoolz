"""Oceanography physics operators.

Layer-0 primitives are implemented in :mod:`xrops.ocn._src` and
re-exported here.

Content:

- Kinematic and geostrophic quantities: Coriolis parameter, stream
  function, geostrophic / cyclogeostrophic / ageostrophic velocities, (eddy) kinetic
  energy, velocity magnitudes, relative / absolute / shear /
  curvature vorticity, divergence, enstrophy, strain components,
  Okubo–Weiss parameter, tracer advection, frontogenesis,
  barotropic potential vorticity, Brunt–Väisälä frequency, mixed
  layer depth.
- SSH composition from altimetry products (``calculate_ssh_alongtrack``).
- The net heat flux at the surface (``net_heat_flux``).
- The basin bundle: the sea floor, coast and forcing of a regional ocean
  model on its grid (``build_basin_bundle``, ``open_basin_bundle``,
  ``validate_basin_bundle``).
- Weights from 0 to 1 for nudging and sponges, from the distance to the coast,
  the open sides or the density of observations (``compute_weight_map``).
- Variable attribute harmonization (``ValidateSSH``, ``ValidateVelocity``).
- Layer-1 ``Operator`` wrappers (:mod:`xrops.ocn.operators`), all
  re-exported here.

All finite-differencing of lon/lat fields goes through
:mod:`xrops.grad` or gridax's collocated operators, which have the same
forms on a sphere.
"""

from xrops.ocn._src.basin import (
    BASIN_BUNDLE_VERSION,
    build_basin_bundle,
    open_basin_bundle,
    validate_basin_bundle,
)
from xrops.ocn._src.fluxes import net_heat_flux
from xrops.ocn._src.kinematics import (
    absolute_vorticity,
    advection,
    ageostrophic_velocities,
    brunt_vaisala_frequency,
    coriolis_normalized,
    coriolis_parameter,
    curvature_vorticity,
    cyclogeostrophic_velocities,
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
from xrops.ocn._src.weights import compute_weight_map
from xrops.ocn.operators import (
    AbsoluteVorticity,
    Advection,
    AgeostrophicVelocities,
    BruntVaisalaFrequency,
    BuildBasinBundle,
    CalculateSSHAlongtrack,
    ComputeWeightMap,
    CoriolisNormalized,
    CurvatureVorticity,
    CyclogeostrophicVelocities,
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
    "BASIN_BUNDLE_VERSION",
    "AbsoluteVorticity",
    "Advection",
    "AgeostrophicVelocities",
    "BruntVaisalaFrequency",
    "BuildBasinBundle",
    "CalculateSSHAlongtrack",
    "ComputeWeightMap",
    "CoriolisNormalized",
    "CurvatureVorticity",
    "CyclogeostrophicVelocities",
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
    "build_basin_bundle",
    "calculate_ssh_alongtrack",
    "calculate_ssh_unfiltered",
    "compute_weight_map",
    "coriolis_normalized",
    "coriolis_parameter",
    "curvature_vorticity",
    "cyclogeostrophic_velocities",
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
    "open_basin_bundle",
    "potential_vorticity_barotropic",
    "relative_vorticity",
    "shear_strain",
    "shear_vorticity",
    "strain_magnitude",
    "streamfunction",
    "tensor_strain",
    "validate_basin_bundle",
    "velocity_magnitude",
]
