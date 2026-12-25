"""Object-verification metrics — public re-export.

``ProbabilityOfDetection``, ``FalseAlarmRatio``, ``CriticalSuccessIndex`` and
``IntersectionOverUnion`` score events through diagnostix's contingency table.
``DurationError``, ``IntensityBias`` and ``CentroidDistance`` compare the two
events of each pair that `xrops.phenomena.match_objects` found.
"""

from xrops.metrics._src.object import (
    CentroidDistance,
    CriticalSuccessIndex,
    DurationError,
    FalseAlarmRatio,
    IntensityBias,
    IntersectionOverUnion,
    ProbabilityOfDetection,
    centroid_distance,
    critical_success_index,
    duration_error,
    false_alarm_ratio,
    intensity_bias,
    intersection_over_union,
    probability_of_detection,
)


__all__ = [
    "CentroidDistance",
    "CriticalSuccessIndex",
    "DurationError",
    "FalseAlarmRatio",
    "IntensityBias",
    "IntersectionOverUnion",
    "ProbabilityOfDetection",
    "centroid_distance",
    "critical_success_index",
    "duration_error",
    "false_alarm_ratio",
    "intensity_bias",
    "intersection_over_union",
    "probability_of_detection",
]
