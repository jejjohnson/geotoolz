"""Object-verification metrics (V5 surface).

The detection scores build the events and hand the counting to diagnostix:
xrops turns two fields into a forecast event f and an observed event o (a
threshold, or boolean masks as they are), or turns the matches of
:class:`~xrops.metrics.InstanceMatcher` into one event per object, and
``diagnostix.skill.contingency_table`` counts the hits a, false alarms b and
misses c. Each score is diagnostix's:

- :class:`ProbabilityOfDetection`: POD = a / (a + c).
- :class:`FalseAlarmRatio`: FAR = b / (a + b).
- :class:`CriticalSuccessIndex`: CSI = a / (a + b + c).
- :class:`IntersectionOverUnion`: IoU = |F ∩ O| / |F ∪ O| of two masks, which
  is a / (a + b + c) of their pixels.

The class names follow D14 (no short-form ``POD`` / ``FAR`` / ``CSI`` /
``IoU`` aliases). ``DurationError``, ``IntensityBias`` and
``CentroidDistance`` remain name reservations: each ``__init__`` raises
``NotImplementedError`` pointing at V5.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import xarray as xr
from diagnostix import skill

from xrops._src.operator import Operator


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


class _ContingencyScore(Operator):
    """A score of the contingency table of a forecast and an observed event.

    Args:
        threshold: The event is a value at or above it; ``None`` when the
            inputs are events already (boolean masks, or 0 and 1).
        dim: The dim or dims to pool; every dim when ``None``.
        variable: The variable to read when the inputs are Datasets.

    Called with two DataArrays (or Datasets), it returns the score over
    ``dim``, NaN where it is undefined (no event in its denominator). Called
    with the dict of :class:`~xrops.metrics.InstanceMatcher`, it scores the
    objects: a matched pair is a hit, an unmatched prediction a false alarm
    and an unmatched reference a miss.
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
        pred: xr.DataArray | xr.Dataset | Mapping[str, Any],
        ref: xr.DataArray | xr.Dataset | None = None,
    ) -> xr.DataArray | float:
        score = type(self)._score
        if isinstance(pred, Mapping) and not isinstance(pred, xr.Dataset):
            if not self._objects:
                raise TypeError(
                    f"{type(self).__name__} scores two masks, not a matcher's result"
                )
            forecast, observed = _matched_events(pred)
            return float(score(skill.contingency_table(forecast, observed)))
        if ref is None:
            raise TypeError(
                f"{type(self).__name__} takes a prediction and a reference, or "
                "the dict of InstanceMatcher"
            )
        if isinstance(pred, xr.Dataset) or isinstance(ref, xr.Dataset):
            if self.variable is None:
                raise ValueError("Dataset inputs need variable=")
            pred, ref = pred[self.variable], ref[self.variable]
        return _table_score(
            score, pred, ref, threshold=self.threshold, dim=self.dim
        ).rename(_NAMES[type(self).__name__])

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
    of their contingency table. It scores masks only, not a matcher's result.
    """

    _score = staticmethod(skill.critical_success_index)
    _objects = False


_NAMES = {
    "ProbabilityOfDetection": "probability_of_detection",
    "FalseAlarmRatio": "false_alarm_ratio",
    "CriticalSuccessIndex": "critical_success_index",
    "IntersectionOverUnion": "intersection_over_union",
}


class _ObjectMetricStub(Operator):
    """Common ``NotImplementedError`` shell for V5 stubs."""

    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "event"
    lens: ClassVar[str] = "detection"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            f"{self.__class__.__name__} is a name reservation; "
            "implementation lands with V5 (Epic V5)."
        )


class DurationError(_ObjectMetricStub):
    """Bias in matched-event duration. Implementation pending V5."""


class IntensityBias(_ObjectMetricStub):
    """Bias in matched-event intensity. Implementation pending V5."""


class CentroidDistance(_ObjectMetricStub):
    """Centroid displacement between matched objects. Implementation pending V5."""


__all__ = [
    "CentroidDistance",
    "CriticalSuccessIndex",
    "DurationError",
    "FalseAlarmRatio",
    "IntensityBias",
    "IntersectionOverUnion",
    "ProbabilityOfDetection",
]
