"""Layer-1 operators of `xrops.phenomena`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import xarray as xr

from xrops._src.operator import Operator
from xrops.phenomena._src.definition import EventDefinition, detect_anomaly_objects
from xrops.phenomena._src.eddies import EddyMethod, detect_eddies
from xrops.phenomena._src.fronts import detect_fronts
from xrops.phenomena._src.label import label_objects
from xrops.phenomena._src.match import MatchMethod, match_objects
from xrops.phenomena._src.mhw import detect_marine_heatwaves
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


class DetectEddies(Operator):
    """Eddies in sea-surface height, followed through time; see `detect_eddies`.

    Args:
        ssh_var: The variable, m.
        method: ``"closed_contour"``.
        min_radius: Leaves out eddies whose radius never reaches it, m.
        min_lifetime: Leaves out eddies that live shorter: a number of maps, or a
            time such as ``"28D"``.
        min_amplitude: The smallest height above the last contour, m.
        interval: The step between contours, m.
        max_radius: The largest radius of a contour, m.
    """

    def __init__(
        self,
        *,
        ssh_var: str = "ssh",
        method: EddyMethod = "closed_contour",
        min_radius: float | None = None,
        min_lifetime: int | str | None = None,
        min_amplitude: float = 0.01,
        interval: float = 0.01,
        max_radius: float | None = None,
    ) -> None:
        self.ssh_var = ssh_var
        self.method: EddyMethod = method
        self.min_radius = min_radius
        self.min_lifetime = min_lifetime
        self.min_amplitude = min_amplitude
        self.interval = interval
        self.max_radius = max_radius

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return detect_eddies(ds, **self.get_config())

    def get_config(self) -> dict[str, Any]:
        return {
            "ssh_var": self.ssh_var,
            "method": self.method,
            "min_radius": self.min_radius,
            "min_lifetime": self.min_lifetime,
            "min_amplitude": self.min_amplitude,
            "interval": self.interval,
            "max_radius": self.max_radius,
        }


class DetectFronts(Operator):
    """Bands of a large horizontal gradient; see `detect_fronts`.

    Args:
        variable: The variable.
        gradient_threshold: The smallest gradient, the unit of the variable per
            metre; the 90th percentile of the record if not given.
        min_length: Leaves out shorter fronts, m.
    """

    def __init__(
        self,
        *,
        variable: str,
        gradient_threshold: float | None = None,
        min_length: float | None = None,
    ) -> None:
        self.variable = variable
        self.gradient_threshold = gradient_threshold
        self.min_length = min_length

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return detect_fronts(ds, **self.get_config())

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "gradient_threshold": self.gradient_threshold,
            "min_length": self.min_length,
        }


class DetectMarineHeatwaves(Operator):
    """Marine heatwaves of daily temperature; see `detect_marine_heatwaves`.

    Args:
        sst_var: The variable.
        climatology: The Dataset of `heatwave_climatology`, the same for a model
            and its reference; that of the input if not given.
        percentile: The percentile of the threshold where no climatology is given.
        min_duration: The shortest heatwave of a cell, days.
        max_gap: The longest gap that is bridged, days.
        min_area: Leaves out events whose area never reaches it, m².
    """

    # the config names the climatology only
    forbid_in_yaml: ClassVar[bool] = True

    def __init__(
        self,
        *,
        sst_var: str = "sst",
        climatology: xr.Dataset | None = None,
        percentile: float = 90.0,
        min_duration: int = 5,
        max_gap: int = 2,
        min_area: float | None = None,
    ) -> None:
        self.sst_var = sst_var
        self.climatology = climatology
        self.percentile = percentile
        self.min_duration = min_duration
        self.max_gap = max_gap
        self.min_area = min_area

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return detect_marine_heatwaves(
            ds,
            sst_var=self.sst_var,
            climatology=self.climatology,
            percentile=self.percentile,
            min_duration=self.min_duration,
            max_gap=self.max_gap,
            min_area=self.min_area,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "sst_var": self.sst_var,
            "climatology": None if self.climatology is None else "<xr object>",
            "percentile": self.percentile,
            "min_duration": self.min_duration,
            "max_gap": self.max_gap,
            "min_area": self.min_area,
        }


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
    "DetectEddies",
    "DetectFronts",
    "DetectMarineHeatwaves",
    "LabelObjects",
    "MatchObjects",
    "ObjectProperties",
]
