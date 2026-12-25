"""What makes an event, as a reusable definition, and the generic detector."""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

import numpy as np
import xarray as xr

from xrops.anomaly import remove_climatology
from xrops.phenomena._src.label import label_cells
from xrops.phenomena._src.schema import LonLatGrid, build_objects, keep_events, planes


type Side = Literal["above", "below"]

_CYCLES = ("dayofyear", "month", "year")


@dataclasses.dataclass(frozen=True, eq=False)
class EventDefinition:
    """What counts as an event, to apply alike to a prediction and a reference.

    A cell is in an event where the variable is at or beyond the threshold. Cells
    that touch, in space or from one time step to the next, are one event.

    Attributes:
        variable: The variable to look at.
        threshold: A number in the unit of the variable, or a percentile such as
            ``"p90"``: that of each cell through time, or of the whole map where
            there is one time only. A percentile is taken from the data it is
            applied to, so a prediction and a reference have one each; pass
            numbers to hold both to the same threshold.
        baseline: What is normal, a Dataset with ``variable``: a climatology
            (``xrops.anomaly.calculate_climatology``), or a field that broadcasts.
            The intensity of an event is the departure from it, and the value
            itself without one.
        min_duration: The shortest event, a number of time steps.
        min_area: The smallest event, by its largest area, m².
        connectivity: 4 for cells that share an edge, 8 for a corner too.
        anomaly: Whether the threshold is for the departure from ``baseline``
            (True) or for the value itself (False).
        side: ``"above"`` for highs, ``"below"`` for lows such as cold spells and
            upwelling, whose intensities are negative.

    Example:
        >>> spell = EventDefinition("sst", threshold=1.5, min_duration=5)
        >>> EventDefinition.from_dict(spell.to_dict()) == spell
        True
    """

    variable: str
    threshold: float | str
    baseline: xr.Dataset | None = None
    min_duration: int | None = None
    min_area: float | None = None
    connectivity: int = 8
    anomaly: bool = True
    side: Side = "above"

    def __post_init__(self) -> None:
        if isinstance(self.threshold, str):
            self.quantile  # noqa: B018 - raises where it is no percentile
        if self.connectivity not in (4, 8):
            raise ValueError(f"connectivity must be 4 or 8, got {self.connectivity}")
        if self.side not in ("above", "below"):
            raise ValueError(f"side must be 'above' or 'below', got {self.side!r}")
        if self.baseline is not None and self.variable not in self.baseline:
            raise ValueError(f"the baseline has no variable {self.variable!r}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EventDefinition):
            return NotImplemented
        if self.baseline is None or other.baseline is None:
            same = self.baseline is other.baseline
        else:
            same = self.baseline.identical(other.baseline)
        return same and self.to_dict() == other.to_dict()

    @property
    def quantile(self) -> float | None:
        """The quantile of a percentile threshold, None for a number."""
        if not isinstance(self.threshold, str):
            return None
        text = self.threshold
        try:
            percentile = float(text.removeprefix("p"))
        except ValueError:
            percentile = np.nan
        if not text.startswith("p") or not 0.0 <= percentile <= 100.0:
            raise ValueError(
                f"threshold must be a number or a percentile like 'p90', got {text!r}"
            )
        return percentile / 100.0

    def to_dict(self) -> dict[str, Any]:
        """The definition as JSON values; a baseline is named, not written out."""
        out = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        if self.baseline is not None:
            out["baseline"] = "<xr object>"
        return out

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> EventDefinition:
        """The definition of `to_dict`.

        Raises:
            ValueError: If it had a baseline, which `to_dict` does not hold.
        """
        if isinstance(config.get("baseline"), str):
            raise ValueError(
                "the baseline is not in the config: build the EventDefinition with it"
            )
        return cls(**config)


def detect_anomaly_objects(ds: xr.Dataset, definition: EventDefinition) -> xr.Dataset:
    """The events of a definition, as an objects Dataset.

    Args:
        ds: The fields, with ``definition.variable`` on ``lat``, ``lon`` and
            optionally ``time``.
        definition: What counts as an event.

    Returns:
        The objects Dataset (see `xrops.phenomena`). NaN cells are in no event.

    Raises:
        ValueError: If the variable is not on such dims.
        KeyError: If there is no such variable.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> sst = np.zeros((3, 4, 5))
        >>> sst[1:, 1:3, 1:3] = 2.0
        >>> ds = xr.Dataset(
        ...     {"sst": (("time", "lat", "lon"), sst)},
        ...     coords={"time": np.arange(3), "lat": np.arange(4.0),
        ...             "lon": np.arange(5.0)},
        ... )
        >>> events = detect_anomaly_objects(ds, EventDefinition("sst", 1.0))
        >>> events.sizes["event"], int(events["duration"][0])
        (1, 2)
    """
    field = ds[definition.variable]
    timeless = "time" not in field.dims
    value = planes(field.compute())
    departure = value
    if definition.baseline is not None:
        departure = planes(_departure(value, definition.baseline[definition.variable]))
    tested = departure if definition.anomaly else value
    threshold: Any = definition.threshold
    if definition.quantile is not None:
        over = "time" if tested.sizes["time"] > 1 else ("time", "lat", "lon")
        threshold = tested.quantile(definition.quantile, over)
    above = definition.side == "above"
    mask = tested >= threshold if above else tested <= threshold
    labels = label_cells(
        mask.transpose(*value.dims).values,
        through_time=True,
        connectivity=definition.connectivity,
        periodic=LonLatGrid.of(value).periodic,
    )
    labels = keep_events(
        labels,
        value,
        min_duration=definition.min_duration,
        min_area=definition.min_area,
    )
    return build_objects(
        labels,
        value,
        intensity=departure.values,
        sign=1.0 if above else -1.0,
        units=field.attrs.get("units"),
        timeless=timeless,
        attrs={"variable": definition.variable},
    )


def _departure(value: xr.DataArray, baseline: xr.DataArray) -> xr.DataArray:
    """``value − baseline`` on the grid of the value."""
    # arithmetic would drop the cells and times that only one of them has
    xr.align(value, baseline, join="exact", exclude=set(_CYCLES))
    if any(dim in baseline.dims for dim in _CYCLES):
        pair = (value.to_dataset(name="x"), baseline.to_dataset(name="x"))
        out = remove_climatology(*pair)["x"]
        return out.drop_vars([*_CYCLES], errors="ignore")
    return value - baseline
