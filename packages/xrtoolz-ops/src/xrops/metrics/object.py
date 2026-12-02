"""Object-verification metrics — public re-export.

``ProbabilityOfDetection``, ``FalseAlarmRatio``, ``CriticalSuccessIndex`` and
``IntersectionOverUnion`` score events through diagnostix's contingency table.
``DurationError``, ``IntensityBias`` and ``CentroidDistance`` are name
reservations (D14) that raise ``NotImplementedError`` until V5.
"""

from xrops.metrics._src.object import (
    CentroidDistance,
    CriticalSuccessIndex,
    DurationError,
    FalseAlarmRatio,
    IntensityBias,
    IntersectionOverUnion,
    ProbabilityOfDetection,
)


__all__ = [
    "CentroidDistance",
    "CriticalSuccessIndex",
    "DurationError",
    "FalseAlarmRatio",
    "IntensityBias",
    "IntersectionOverUnion",
    "ProbabilityOfDetection",
]
