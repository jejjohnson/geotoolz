"""The objects Dataset: its grid, its events, and what each one was like."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from geophysix.earth import SPHERE, cell_area

from xrops._src.collocated import whole_circle


HORIZONTAL = ("lat", "lon")


@dataclasses.dataclass(frozen=True)
class LonLatGrid:
    """The horizontal grid of a field: 1-D latitudes and longitudes, degrees.

    Attributes:
        lat: The latitudes, (y,).
        lon: The longitudes, (x,).
        area: The area of each cell on the mean sphere, m², (y, x).
        periodic: Whether the longitudes go once around, so that the last
            column is next to the first.
    """

    lat: np.ndarray
    lon: np.ndarray
    area: np.ndarray
    periodic: bool

    @classmethod
    def of(cls, field: xr.DataArray | xr.Dataset) -> LonLatGrid:
        """The grid of a field with 1-D ``lat`` and ``lon`` coordinates.

        Raises:
            ValueError: If a coordinate is missing, not 1-D, not monotonic, or has
                fewer than two values.
        """
        axes = []
        for dim in HORIZONTAL:
            if dim not in field.dims or dim not in field.coords:
                raise ValueError(
                    f"events need 1-D {dim!r} coordinates in degrees; got dims "
                    f"{tuple(field.dims)}. xrops.cf renames coordinates to them."
                )
            values = np.asarray(field[dim], dtype=np.float64)
            steps = np.diff(values)
            if not steps.size or not (np.all(steps > 0) or np.all(steps < 0)):
                raise ValueError(
                    f"{dim!r} must be strictly monotonic, with two values or more"
                )
            axes.append(values)
        lat, lon = axes
        lat_edges = np.clip(_edges(lat), -90.0, 90.0)
        area = np.abs(cell_area(lat_edges, _edges(lon), earth=SPHERE))
        return cls(lat, lon, area, whole_circle(lon, "spherical"))


def _edges(centres: np.ndarray) -> np.ndarray:
    """The edges of cells: halfway between the centres, and half a step beyond."""
    middle = 0.5 * (centres[:-1] + centres[1:])
    first = centres[0] - (middle[0] - centres[0])
    last = centres[-1] + (centres[-1] - middle[-1])
    return np.concatenate([[first], middle, [last]])


def planes(field: xr.DataArray) -> xr.DataArray:
    """The field on (time, lat, lon), with a ``time`` of one step if it has none.

    Raises:
        ValueError: If it has any other dim.
    """
    LonLatGrid.of(field)
    if extra := set(field.dims) - {"time", *HORIZONTAL}:
        raise ValueError(
            f"events are found on (time, lat, lon); select one {sorted(extra)} first"
        )
    if "time" in field.dims:
        if "time" not in field.coords:
            raise ValueError("the 'time' dim needs a coordinate")
        if (
            field.sizes["time"] > 1
            and not field.indexes["time"].is_monotonic_increasing
        ):
            raise ValueError("'time' must increase")
    else:
        field = field.drop_vars("time", errors="ignore").expand_dims("time")
    return field.transpose("time", *HORIZONTAL)


def time_step(time: np.ndarray) -> Any:
    """The median step of the times, and no time at all for a single one."""
    if time.size < 2:
        return time[0] - time[0]
    steps = np.sort(np.diff(time))
    return steps[steps.size // 2]


@dataclasses.dataclass(frozen=True)
class Cells:
    """The cells of every event, and sums over those of an event at one time.

    Attributes:
        shape: (events, times).
        key: The position of each cell's event and time in ``shape``, flattened.
        where: The (time, y, x) indices of the cells.
        area: The area of each cell, m².
    """

    shape: tuple[int, int]
    key: np.ndarray
    where: tuple[np.ndarray, np.ndarray, np.ndarray]
    area: np.ndarray

    @classmethod
    def of(
        cls, labels: np.ndarray, grid: LonLatGrid, *, n_events: int | None = None
    ) -> Cells:
        """The cells of labels 1 … N on (time, y, x), N the largest if not given."""
        where = np.nonzero(labels)
        n_events = int(labels.max(initial=0)) if n_events is None else n_events
        shape = (n_events, labels.shape[0])
        key = (labels[where].astype(np.int64) - 1) * shape[1] + where[0]
        return cls(shape, key, where, grid.area[where[1], where[2]])

    def sum(self, values: np.ndarray) -> np.ndarray:
        """∑ over the cells of each event at each time, 0 where it has none."""
        size = self.shape[0] * self.shape[1]
        return np.bincount(self.key, values, minlength=size).reshape(self.shape)

    def mean(self, values: np.ndarray) -> np.ndarray:
        """The area-weighted mean over the cells with a value, NaN without one."""
        known = np.isfinite(values)
        total = self.sum(np.where(known, self.area * values, 0.0))
        area = self.sum(np.where(known, self.area, 0.0))
        return np.divide(total, area, out=np.full(self.shape, np.nan), where=area > 0)

    def max(self, values: np.ndarray) -> np.ndarray:
        """The largest value of each event at each time, NaN without one."""
        out = np.full(self.shape[0] * self.shape[1], -np.inf)
        known = np.isfinite(values)
        np.maximum.at(out, self.key[known], values[known])
        return np.where(np.isinf(out), np.nan, out).reshape(self.shape)


def footprint(cells: Cells, grid: LonLatGrid) -> dict[str, np.ndarray]:
    """The area and the centroid of each event at each time, NaN where it is not.

    The centroid is the direction of the area-weighted mean of the cells' unit
    vectors, so an event across the dateline has one too.
    """
    lat = np.deg2rad(grid.lat)[cells.where[1]]
    lon = np.deg2rad(grid.lon)[cells.where[2]]
    x = cells.sum(cells.area * np.cos(lat) * np.cos(lon))
    y = cells.sum(cells.area * np.cos(lat) * np.sin(lon))
    z = cells.sum(cells.area * np.sin(lat))
    area = cells.sum(cells.area)
    # longitudes on the branch of the grid, [west, west + 360)
    west = min(grid.lon[0], grid.lon[-1]) - 0.5 * abs(grid.lon[1] - grid.lon[0])
    centre = west + (np.rad2deg(np.arctan2(y, x)) - west) % 360.0
    out = {
        "area": area,
        "centroid_lon": centre,
        "centroid_lat": np.rad2deg(np.arctan2(z, np.hypot(x, y))),
    }
    return {name: np.where(area > 0, value, np.nan) for name, value in out.items()}


_ATTRS: dict[str, dict[str, str]] = {
    "label": {"long_name": "event of each cell, 0 for none"},
    "polarity": {"long_name": "1 where a larger intensity is stronger, -1 a smaller"},
    "area": {"long_name": "area of the event", "units": "m2"},
    "centroid_lon": {"long_name": "longitude of the centroid", "units": "degrees_east"},
    "centroid_lat": {"long_name": "latitude of the centroid", "units": "degrees_north"},
    "intensity_max": {"long_name": "largest intensity in the event"},
    "intensity_mean": {"long_name": "area-weighted mean intensity of the event"},
    "start_time": {"long_name": "first time of the event"},
    "end_time": {"long_name": "last time of the event"},
    "duration": {"long_name": "end minus start, plus one time step"},
}


def build_objects(
    labels: np.ndarray,
    field: xr.DataArray,
    *,
    intensity: np.ndarray | None = None,
    sign: np.ndarray | float = 1.0,
    units: str | None = None,
    timeless: bool = False,
    attrs: dict[str, Any] | None = None,
) -> xr.Dataset:
    """The objects Dataset of labels 1 … N on (time, lat, lon).

    Args:
        labels: The event of each cell, 0 for none, with every label in use.
        field: A field on (time, lat, lon), for its coordinates.
        intensity: The intensity of each cell; the schema's intensities are left
            out without it.
        sign: 1 where an event is stronger the larger its intensity, −1 where the
            smaller, one per event or for all.
        units: The unit of the intensity, if known.
        timeless: Whether ``time`` is a stand-in, to leave out.
        attrs: The attributes of the Dataset.
    """
    grid = LonLatGrid.of(field)
    cells = Cells.of(labels, grid)
    n_events = cells.shape[0]
    per_time = footprint(cells, grid)
    polarity = {}
    if intensity is not None:
        values = np.asarray(intensity, dtype=np.float64)[cells.where]
        signs = np.broadcast_to(np.asarray(sign, dtype=np.float64), (n_events,))
        per_cell = signs[labels[cells.where] - 1]
        per_time["intensity_max"] = signs[:, None] * cells.max(per_cell * values)
        per_time["intensity_mean"] = cells.mean(values)
        polarity = {"polarity": ("event", signs.astype(np.int8))}
    ds = xr.Dataset(
        {"label": (("time", *HORIZONTAL), labels.astype(np.int32))}
        | {name: (("event", "time"), value) for name, value in per_time.items()}
        | polarity,
        coords={
            "event": np.arange(1, n_events + 1),
            "time": np.asarray(field["time"]) if "time" in field.coords else [0],
            "lat": field["lat"],
            "lon": field["lon"],
        },
        attrs=attrs,
    )
    if timeless:
        ds = ds.isel(time=0, drop=True)
    else:
        first, last = life(cells)
        time = np.asarray(field["time"])
        start, end = time[first], time[last]
        ds["start_time"] = ("event", start)
        ds["end_time"] = ("event", end)
        ds["duration"] = ("event", end - start + time_step(time))
    for name, variable in ds.data_vars.items():
        variable.attrs.update(_ATTRS[str(name)])
        if units is not None and str(name).startswith("intensity"):
            variable.attrs["units"] = units
    return ds


def event_cells(objects: xr.Dataset) -> xr.DataArray:
    """The row of each cell's event in ``objects``, from 1, on (time, lat, lon).

    It is ``label`` itself as a detector returns it. After a selection of events
    the cells of those left out are in none, 0.
    """
    label = planes(objects["label"]).compute()
    events = np.asarray(objects["event"], dtype=np.int64)
    largest = max(int(label.max()), int(events.max(initial=0)))
    row = np.zeros(largest + 1, dtype=np.int32)
    row[events] = np.arange(1, events.size + 1)
    return label.copy(data=row[label.values])


def life(cells: Cells) -> tuple[np.ndarray, np.ndarray]:
    """The index of the first and the last time of each event."""
    present = cells.sum(cells.area) > 0
    n_times = present.shape[1]
    first = np.argmax(present, axis=1)
    return first, n_times - 1 - np.argmax(present[:, ::-1], axis=1)


def keep_events(
    labels: np.ndarray,
    field: xr.DataArray,
    *,
    min_duration: int | str | None = None,
    min_area: float | None = None,
) -> np.ndarray:
    """The labels without the events too short or too small, renumbered 1 … N.

    Args:
        labels: The event of each cell on (time, y, x), 0 for none.
        field: A field on (time, lat, lon), for its coordinates.
        min_duration: The shortest life: a number of time steps, or a time such as
            ``"5D"``.
        min_area: The smallest area at its largest, m².
    """
    cells = Cells.of(labels, LonLatGrid.of(field))
    keep = np.ones(cells.shape[0], dtype=bool)
    if min_duration is not None and keep.size:
        first, last = life(cells)
        if isinstance(min_duration, str):
            time = np.asarray(field["time"])
            lived = time[last] - time[first] + time_step(time)
            keep &= pd.to_timedelta(lived) >= pd.Timedelta(min_duration)
        else:
            keep &= last - first + 1 >= min_duration
    if min_area is not None and keep.size:
        keep &= cells.sum(cells.area).max(axis=1) >= min_area
    return renumber(labels, keep)


def renumber(labels: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """The labels k with ``keep[k - 1]``, numbered 1 … N in the same order."""
    new = np.zeros(keep.size + 1, dtype=np.int32)
    new[1:][keep] = np.arange(1, np.count_nonzero(keep) + 1)
    return new[labels]


def check_objects(objects: xr.Dataset, name: str = "objects") -> None:
    """Raise unless a Dataset holds events.

    Raises:
        ValueError: If it lacks ``label`` or the ``event`` dim.
    """
    if "label" not in objects or "event" not in objects.dims:
        raise ValueError(
            f"{name} must be the Dataset of a detector or of label_objects, with "
            "'label' and an 'event' dim"
        )
