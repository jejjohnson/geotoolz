"""Layer-1 operators of `xrops.phenomena`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import xarray as xr

from xrops._src.operator import Operator
from xrops.phenomena._src.definition import EventDefinition, detect_anomaly_objects
from xrops.phenomena._src.label import label_objects
from xrops.phenomena._src.match import MatchMethod, match_objects
from xrops.phenomena._src.properties import contingency_table, object_properties


class LabelObjects(Operator):
    """The connected objects of a boolean mask; see `label_objects`.

    Args:
        dims: The dims to connect over; with ``"time"``, objects last.
        connectivity: 4 or 8.
    """

    def __init__(
        self, *, dims: Sequence[str] = ("lat", "lon"), connectivity: int = 8
    ) -> None:
        self.dims = tuple(dims)
        self.connectivity = connectivity

    def _apply(self, mask: xr.DataArray) -> xr.Dataset:
        return label_objects(mask, dims=self.dims, connectivity=self.connectivity)

    def get_config(self) -> dict[str, Any]:
        return {"dims": list(self.dims), "connectivity": self.connectivity}


class DetectAnomalyObjects(Operator):
    """The events of an `EventDefinition`; see `detect_anomaly_objects`.

    Args:
        definition: What counts as an event. Use one for a prediction and its
            reference.
    """

    # the baseline is a Dataset
    forbid_in_yaml: ClassVar[bool] = True

    def __init__(self, definition: EventDefinition) -> None:
        self.definition = definition

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return detect_anomaly_objects(ds, self.definition)

    def get_config(self) -> dict[str, Any]:
        return {"definition": self.definition.to_dict()}


class MatchObjects(Operator):
    """The predicted events paired with the reference's; see `match_objects`.

    Args:
        method: ``"iou"`` or ``"centroid"``.
        threshold: The smallest overlap (0.1 if not given), or the longest
            distance, m.
    """

    def __init__(
        self, *, method: MatchMethod = "iou", threshold: float | None = None
    ) -> None:
        self.method: MatchMethod = method
        self.threshold = threshold

    def _apply(self, objects_pred: xr.Dataset, objects_ref: xr.Dataset) -> xr.Dataset:
        return match_objects(
            objects_pred, objects_ref, method=self.method, threshold=self.threshold
        )

    def get_config(self) -> dict[str, Any]:
        return {"method": self.method, "threshold": self.threshold}


class ObjectProperties(Operator):
    """The events with their shape and statistics of fields; see `object_properties`.

    Args:
        variables: The variables to read from the Dataset the operator is called
            with after the events; all of them if not given.
    """

    def __init__(self, *, variables: Sequence[str] | None = None) -> None:
        self.variables = None if variables is None else list(variables)

    def _apply(self, objects: xr.Dataset, ds: xr.Dataset | None = None) -> xr.Dataset:
        return object_properties(objects, ds, variables=self.variables)

    def get_config(self) -> dict[str, Any]:
        return {"variables": self.variables}


class ContingencyTable(Operator):
    """The hits, misses and false alarms of matches; see `contingency_table`."""

    def _apply(self, matches: xr.Dataset) -> xr.Dataset:
        return contingency_table(matches)

    def get_config(self) -> dict[str, Any]:
        return {}


__all__ = [
    "ContingencyTable",
    "DetectAnomalyObjects",
    "LabelObjects",
    "MatchObjects",
    "ObjectProperties",
]
