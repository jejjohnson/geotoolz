"""Object-verification metrics.

The detection scores build the events and hand the counting to diagnostix:
xrops turns two fields into a forecast event f and an observed event o (a
threshold, or boolean masks as they are), or reads the matched objects of
`xrops.phenomena.match_objects` or of :class:`~xrops.metrics.InstanceMatcher`,
and counts the hits a, false alarms b and misses c. Each score is diagnostix's:

- :class:`ProbabilityOfDetection`: POD = a / (a + c).
- :class:`FalseAlarmRatio`: FAR = b / (a + b).
- :class:`CriticalSuccessIndex`: CSI = a / (a + b + c).
- :class:`IntersectionOverUnion`: IoU = |F ∩ O| / |F ∪ O| of two masks, which
  is a / (a + b + c) of their pixels, or of the areas of two sets of events.

:class:`DurationError`, :class:`IntensityBias` and :class:`CentroidDistance` say
how the events of each matched pair differ. They read the matches Dataset, whose
schema is in `xrops.phenomena`, and return one value per ``pair``; ``.mean()``
is that of the matched events.

The class names follow D14 (no short-form ``POD`` / ``FAR`` / ``CSI`` /
``IoU`` aliases).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Literal

import numpy as np
import xarray as xr
from diagnostix import skill

from xrops._src.operator import Operator
from xrops.phenomena import contingency_table
from xrops.phenomena._src.match import overlap_of_all
from xrops.phenomena._src.properties import check_matches, is_matches, paired


Dim = str | Sequence[str]


def _events(field: xr.DataArray, threshold: float | None) -> xr.DataArray:
    """The event of a field, 1.0 or 0.0, NaN where the field is missing.

    With a threshold the event is ``field ≥ threshold``; without one the field
    must already be an event (boolean, or 0 and 1).
    """
    missing = field.isnull()
    if threshold is None:
        if field.dtype != bool:
            values = np.unique(np.asarray(field.where(~missing, 0)))
            if not np.isin(values, (0, 1)).all():
                raise ValueError(
                    "without a threshold the fields must be events (boolean, or 0 "
                    f"and 1), got values {values[:5].tolist()}"
                )
        event = field.astype(np.float64)
    else:
        event = (field >= threshold).astype(np.float64)
    return event.where(~missing)


def _matched_events(match: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """One (forecast, observed) event per object from a matcher's result.

    A matched pair is a hit (1, 1), an unmatched prediction a false alarm
    (1, 0) and an unmatched reference a miss (0, 1); there are no correct
    negatives.
    """
    tp, fp, fn = (int(match[key]) for key in ("tp", "fp", "fn"))
    forecast = np.concatenate([np.ones(tp + fp), np.zeros(fn)])
    observed = np.concatenate([np.ones(tp), np.zeros(fp), np.ones(fn)])
    return forecast, observed


def _table_score(
    score: Callable[[skill.ContingencyTable], Any],
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    threshold: float | None,
    dim: Dim | None,
) -> xr.DataArray:
    """``score`` of the contingency table of two fields' events over ``dim``."""
    forecast = _events(pred, threshold)
    observed = _events(ref, threshold)
    forecast, observed = xr.broadcast(forecast, observed)
    if dim is None:
        core = list(forecast.dims)
    else:
        core = [dim] if isinstance(dim, str) else list(dim)

    def kernel(f: np.ndarray, o: np.ndarray) -> np.ndarray:
        valid = ~(np.isnan(f) | np.isnan(o))
        axis = tuple(range(-len(core), 0))
        table = skill.contingency_table(
            np.where(valid, f, 0.0), np.where(valid, o, 0.0), valid=valid, axis=axis
        )
        return np.asarray(score(table), dtype=np.float64)

    return xr.apply_ufunc(
        kernel,
        forecast,
        observed,
        input_core_dims=[core, core],
        dask="parallelized",
        output_dtypes=[np.float64],
        dask_gufunc_kwargs={"allow_rechunk": True},
    )


def _matches_score(
    score: Callable[[skill.ContingencyTable], Any], matches: xr.Dataset, name: str
) -> xr.DataArray:
    """``score`` of the hits, misses and false alarms of a matches Dataset."""
    table = contingency_table(matches)
    counts = (
        np.asarray(table[f"{field}_total"], dtype=np.float64)
        for field in ("hits", "misses", "false_alarms", "correct_negatives")
    )
    return xr.DataArray(float(score(skill.ContingencyTable(*counts))), name=name)


def probability_of_detection(matches: xr.Dataset) -> xr.DataArray:
    """The share of the reference's events that were predicted, a / (a + c).

    Args:
        matches: The matches Dataset of `xrops.phenomena.match_objects`.

    Returns:
        The score of the whole record, NaN where the reference has no event.
    """
    name = "probability_of_detection"
    return _matches_score(skill.probability_of_detection, matches, name)


def false_alarm_ratio(matches: xr.Dataset) -> xr.DataArray:
    """The share of the predicted events that the reference lacks, b / (a + b).

    Args:
        matches: The matches Dataset of `xrops.phenomena.match_objects`.

    Returns:
        The score of the whole record, NaN where the prediction has no event.
    """
    return _matches_score(skill.false_alarm_ratio, matches, "false_alarm_ratio")


def critical_success_index(matches: xr.Dataset) -> xr.DataArray:
    """The share of all events that both sides have, a / (a + b + c).

    Args:
        matches: The matches Dataset of `xrops.phenomena.match_objects`.

    Returns:
        The score of the whole record, NaN where neither side has an event.
    """
    name = "critical_success_index"
    return _matches_score(skill.critical_success_index, matches, name)


def intersection_over_union(
    objects_pred: xr.Dataset, objects_ref: xr.Dataset
) -> xr.DataArray:
    """The overlap of all the events of a prediction and a reference.

    |P ∩ R| / |P ∪ R|, with P and R the cells and times in any event, by area. It
    needs no matching; the overlap of each pair is ``iou`` of the matches.

    Args:
        objects_pred: The events of the prediction, an objects Dataset of
            `xrops.phenomena`.
        objects_ref: The events of the reference, on the same grid and times.

    Returns:
        The overlap, 0 to 1, NaN where neither side has an event.

    Raises:
        ValueError: If an input holds no events, or the grids or times differ.
    """
    out = overlap_of_all(objects_pred, objects_ref)
    return xr.DataArray(out, name="intersection_over_union")


def duration_error(matches: xr.Dataset) -> xr.DataArray:
    """How much longer each predicted event lasts than the one it matches.

    Args:
        matches: The matches Dataset of `xrops.phenomena.match_objects`, of
            events in time.

    Returns:
        The predicted duration minus the reference's, on ``pair``: a time where
        the times are dates, negative where the predicted event is too short.

    Raises:
        ValueError: If the events have no duration.
    """
    ours, theirs = _of_pairs(matches, "duration")
    return _difference(matches, ours, theirs, "duration_error")


def intensity_bias(
    matches: xr.Dataset,
    *,
    variable: str = "intensity",
    statistic: Literal["max", "mean"] = "max",
) -> xr.DataArray:
    """How much stronger each predicted event is than the one it matches.

    Args:
        matches: The matches Dataset of `xrops.phenomena.match_objects`.
        variable: ``"intensity"`` or the variable that the events were detected in
            for the detector's intensity, or a variable that
            `xrops.phenomena.object_properties` added to both sides.
        statistic: ``"max"``, the peak of the event over its life (the lowest
            intensity of a low), or ``"mean"``, its mean over
            area and time.

    Returns:
        The predicted value minus the reference's, on ``pair``, in the unit of the
        variable.

    Raises:
        ValueError: If the events have no such property, or the statistic is
            unknown.
    """
    if statistic not in ("max", "mean"):
        raise ValueError(f"statistic must be 'max' or 'mean', got {statistic!r}")
    check_matches(matches)
    detected = variable in ("intensity", matches.attrs.get("variable"))
    name = f"{'intensity' if detected else variable}_{statistic}"
    values = list(_of_pairs(matches, name))
    if "time" in values[0].dims:
        areas = _of_pairs(matches, "area")
        polarity = _of_pairs(matches, "polarity") if detected else ()
        for k, (value, area) in enumerate(zip(values, areas, strict=True)):
            if statistic == "mean":
                # over area and time, so a day of a small footprint counts little
                values[k] = value.weighted(area.fillna(0.0)).mean("time")
            else:
                sign = polarity[k] if detected else 1
                values[k] = sign * (sign * value).max("time")
    return _difference(matches, values[0], values[1], "intensity_bias")


def centroid_distance(matches: xr.Dataset) -> xr.DataArray:
    """How far apart the two events of each pair are.

    The great-circle distance between the centroids, the mean over the times that
    both events have.

    Args:
        matches: The matches Dataset of `xrops.phenomena.match_objects`.

    Returns:
        The distance, m, on ``pair``.
    """
    check_matches(matches)
    return _named(matches, matches["centroid_distance"].copy(), "centroid_distance")


def _of_pairs(matches: xr.Dataset, name: str) -> tuple[xr.DataArray, xr.DataArray]:
    """One property of the two events of each pair."""
    check_matches(matches)
    for side in ("pred", "ref"):
        if f"{name}_{side}" not in matches:
            raise ValueError(
                f"the matched events have no {name!r}; "
                "xrops.phenomena.object_properties adds the statistics of a variable"
            )
    ours, theirs = (paired(matches, matches[f"{name}_{s}"], s) for s in ("pred", "ref"))
    return ours, theirs


def _difference(
    matches: xr.Dataset, ours: xr.DataArray, theirs: xr.DataArray, name: str
) -> xr.DataArray:
    out = ours - theirs
    if "units" in theirs.attrs:
        out.attrs["units"] = theirs.attrs["units"]
    return _named(matches, out, name)


def _named(matches: xr.Dataset, out: xr.DataArray, name: str) -> xr.DataArray:
    """The value of each pair, with the two events as coordinates."""
    return out.assign_coords(pred=matches["pred"], ref=matches["ref"]).rename(name)


class _ContingencyScore(Operator):
    """A score of the contingency table of a forecast and an observed event.

    Args:
        threshold: The event is a value at or above it; ``None`` when the
            inputs are events already (boolean masks, or 0 and 1).
        dim: The dim or dims to pool; every dim when ``None``.
        variable: The variable to read when the inputs are Datasets.

    Called with two DataArrays (or Datasets), it returns the score over
    ``dim``, NaN where it is undefined (no event in its denominator). Called
    with the matches Dataset of `xrops.phenomena.match_objects` or the dict of
    :class:`~xrops.metrics.InstanceMatcher`, it scores the objects: a matched
    pair is a hit, an unmatched prediction a false alarm and an unmatched
    reference a miss.
    """

    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "event"
    lens: ClassVar[str] = "detection"

    _score: ClassVar[Callable[[skill.ContingencyTable], Any]]
    _objects: ClassVar[bool] = True

    def __init__(
        self,
        *,
        threshold: float | None = None,
        dim: Dim | None = None,
        variable: str | None = None,
    ) -> None:
        self.threshold = None if threshold is None else float(threshold)
        self.dim = dim if dim is None or isinstance(dim, str) else list(dim)
        self.variable = variable

    def _apply(
        self,
        pred: xr.DataArray | xr.Dataset | dict[str, Any],
        ref: xr.DataArray | xr.Dataset | None = None,
    ) -> xr.DataArray | float:
        score = type(self)._score
        if isinstance(pred, dict):
            if not self._objects:
                raise TypeError(
                    f"{type(self).__name__} scores two masks, not a matcher's result"
                )
            forecast, observed = _matched_events(pred)
            return float(score(skill.contingency_table(forecast, observed)))
        if ref is None and is_matches(pred):
            return self._of_matches(pred)
        if ref is None:
            raise TypeError(
                f"{type(self).__name__} takes a prediction and a reference, or "
                "the matches of match_objects or InstanceMatcher"
            )
        if isinstance(pred, xr.Dataset) or isinstance(ref, xr.Dataset):
            if self.variable is None:
                raise ValueError("Dataset inputs need variable=")
            pred, ref = pred[self.variable], ref[self.variable]
        return _table_score(
            score, pred, ref, threshold=self.threshold, dim=self.dim
        ).rename(_NAMES[type(self).__name__])

    def _of_matches(self, matches: xr.Dataset) -> xr.DataArray:
        """The score of a matches Dataset."""
        return _matches_score(type(self)._score, matches, _NAMES[type(self).__name__])

    def get_config(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "dim": self.dim,
            "variable": self.variable,
        }


class ProbabilityOfDetection(_ContingencyScore):
    """The share of the observed events that were forecast: a / (a + c)."""

    _score = staticmethod(skill.probability_of_detection)


class FalseAlarmRatio(_ContingencyScore):
    """The share of the forecast events that did not happen: b / (a + b)."""

    _score = staticmethod(skill.false_alarm_ratio)


class CriticalSuccessIndex(_ContingencyScore):
    """The threat score: a / (a + b + c)."""

    _score = staticmethod(skill.critical_success_index)


class IntersectionOverUnion(_ContingencyScore):
    """The overlap of two masks, |F ∩ O| / |F ∪ O|.

    The pixels of the masks are the events, so the overlap is a / (a + b + c)
    of their contingency table. Called with two objects Datasets of
    `xrops.phenomena` it is the overlap of all their events, by area
    (`intersection_over_union`), and with a matches Dataset that of each pair.
    It does not take the dict of :class:`~xrops.metrics.InstanceMatcher`.
    """

    _score = staticmethod(skill.critical_success_index)
    _objects = False

    def _apply(self, pred: Any, ref: Any = None) -> xr.DataArray | float:
        both = (pred, ref)
        if self.variable is None and all(
            isinstance(x, xr.Dataset) and "label" in x for x in both
        ):
            return intersection_over_union(pred, ref)
        return super()._apply(pred, ref)

    def _of_matches(self, matches: xr.Dataset) -> xr.DataArray:
        return _named(matches, matches["iou"].copy(), "intersection_over_union")


_NAMES = {
    "ProbabilityOfDetection": "probability_of_detection",
    "FalseAlarmRatio": "false_alarm_ratio",
    "CriticalSuccessIndex": "critical_success_index",
    "IntersectionOverUnion": "intersection_over_union",
}


class _PairError(Operator):
    """An error of each matched pair of events."""

    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "event"
    lens: ClassVar[str] = "detection"


class DurationError(_PairError):
    """The predicted duration minus the reference's; see `duration_error`."""

    def _apply(self, matches: xr.Dataset) -> xr.DataArray:
        return duration_error(matches)

    def get_config(self) -> dict[str, Any]:
        return {}


class IntensityBias(_PairError):
    """The predicted intensity minus the reference's; see `intensity_bias`.

    Args:
        variable: ``"intensity"``, the variable the events were detected in, or
            one that `xrops.phenomena.object_properties` added.
        statistic: ``"max"`` or ``"mean"``.
    """

    def __init__(
        self,
        *,
        variable: str = "intensity",
        statistic: Literal["max", "mean"] = "max",
    ) -> None:
        self.variable = variable
        self.statistic: Literal["max", "mean"] = statistic

    def _apply(self, matches: xr.Dataset) -> xr.DataArray:
        return intensity_bias(matches, variable=self.variable, statistic=self.statistic)

    def get_config(self) -> dict[str, Any]:
        return {"variable": self.variable, "statistic": self.statistic}


class CentroidDistance(_PairError):
    """The distance between the centroids of a pair, m; see `centroid_distance`."""

    def _apply(self, matches: xr.Dataset) -> xr.DataArray:
        return centroid_distance(matches)

    def get_config(self) -> dict[str, Any]:
        return {}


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
