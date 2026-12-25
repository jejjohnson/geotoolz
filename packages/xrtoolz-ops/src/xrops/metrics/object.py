"""Object-verification metrics — public re-export.

``ProbabilityOfDetection``, ``FalseAlarmRatio``, ``CriticalSuccessIndex`` and
``IntersectionOverUnion`` score events through diagnostix's contingency table.
``StartError``, ``DurationError``, ``IntensityBias`` and ``CentroidDistance``
compare the two events of each pair that `xrops.phenomena.match_objects` found.
``ScoreEvents`` detects, matches and scores the events of two fields in one call.
"""

from xrops.metrics._src.object import (
    CentroidDistance,
    CriticalSuccessIndex,
    DurationError,
    FalseAlarmRatio,
    IntensityBias,
    IntersectionOverUnion,
    ProbabilityOfDetection,
    ScoreEvents,
    StartError,
    centroid_distance,
    critical_success_index,
    duration_error,
    false_alarm_ratio,
    intensity_bias,
    intersection_over_union,
    probability_of_detection,
    score_events,
    start_error,
)


__all__ = [
    "CentroidDistance",
    "CriticalSuccessIndex",
    "DurationError",
    "FalseAlarmRatio",
    "IntensityBias",
    "IntersectionOverUnion",
    "ProbabilityOfDetection",
    "ScoreEvents",
    "StartError",
    "centroid_distance",
    "critical_success_index",
    "duration_error",
    "false_alarm_ratio",
    "intensity_bias",
    "intersection_over_union",
    "probability_of_detection",
    "score_events",
    "start_error",
]
