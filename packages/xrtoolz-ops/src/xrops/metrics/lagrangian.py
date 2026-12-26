"""Scores of trajectories — re-exports from ``_src.trajectories``.

Each takes two trajectory Datasets (see :mod:`xrops.lagrangian`), the one to score
and its reference, which can be the drifters that ``xrops.lagrangian.from_gdp``
reads. :func:`drifter_separation` makes its trajectories from the currents of a map,
and :func:`drifter_current_scores` scores those currents where the drifters are.
"""

from xrops.metrics._src.lagrangian import (
    drifter_current_scores,
    drifter_separation,
)
from xrops.metrics._src.trajectories import (
    ConnectivityError,
    CumulativeSeparation,
    DispersionError,
    EndpointError,
    EndpointErrorMap,
    ResidenceTimeError,
    SeparationDistance,
    TrajectoryRMSE,
    TrajectorySkill,
    connectivity_error,
    cumulative_separation,
    dispersion_error,
    endpoint_error,
    endpoint_error_map,
    residence_time_error,
    separation_distance,
    trajectory_rmse,
    trajectory_skill,
)


__all__ = [
    "ConnectivityError",
    "CumulativeSeparation",
    "DispersionError",
    "EndpointError",
    "EndpointErrorMap",
    "ResidenceTimeError",
    "SeparationDistance",
    "TrajectoryRMSE",
    "TrajectorySkill",
    "connectivity_error",
    "cumulative_separation",
    "dispersion_error",
    "drifter_current_scores",
    "drifter_separation",
    "endpoint_error",
    "endpoint_error_map",
    "residence_time_error",
    "separation_distance",
    "trajectory_rmse",
    "trajectory_skill",
]
