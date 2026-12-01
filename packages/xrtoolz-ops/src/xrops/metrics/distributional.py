"""Distributional evaluation metrics — public re-export.

Layer-0 functions: :func:`crps_ensemble`, :func:`threshold_weighted_crps_ensemble`,
:func:`energy_distance`, :func:`wasserstein_1`.

Layer-1 operators: :class:`CRPS`, :class:`ThresholdWeightedCRPS`,
:class:`EnergyDistance`, :class:`Wasserstein1`.

Implementation lives in :mod:`xrops.metrics._src.distributional`.
"""

from xrops.metrics._src.distributional import (
    CRPS,
    EnergyDistance,
    ThresholdWeightedCRPS,
    Wasserstein1,
    crps_ensemble,
    energy_distance,
    threshold_weighted_crps_ensemble,
    wasserstein_1,
)


__all__ = [
    "CRPS",
    "EnergyDistance",
    "ThresholdWeightedCRPS",
    "Wasserstein1",
    "crps_ensemble",
    "energy_distance",
    "threshold_weighted_crps_ensemble",
    "wasserstein_1",
]
