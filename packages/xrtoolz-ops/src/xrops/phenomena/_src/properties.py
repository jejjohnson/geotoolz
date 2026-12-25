"""What each event was like in any field, and the counts of matched events."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import xarray as xr

from xrops.phenomena._src.schema import (
    Cells,
    LonLatGrid,
    check_objects,
    event_cells,
    footprint,
    planes,
)


def object_properties(
    objects: xr.Dataset,
    ds: xr.Dataset | None = None,
    *,
    variables: Sequence[str] | None = None,
) -> xr.Dataset:
    """The events with their shape, and statistics of other fields inside them.

    Args:
        objects: The events, from a detector or `label_objects`.
        ds: The fields to read, on the grid and times of the events. A field
            without ``time`` is the same at every time.
        variables: The variables of ``ds`` to read; all of them if not given.

    Returns:
        ``objects`` with, on (event, time),

        - ``radius``: that of the circle of the same area, √(A / π), m;
        - ``n_cells``: the number of cells, 0 where the event is not there;
        - ``<variable>_mean``, area-weighted, ``<variable>_min`` and
          ``<variable>_max`` for each variable, without its NaN cells.

    Raises:
        ValueError: If ``objects`` holds no events, a field is on another grid or
            other times, or ``variables`` comes without ``ds``.
        KeyError: If ``ds`` has no such variable.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> from xrops.phenomena import label_objects
        >>> sst = xr.DataArray(
        ...     [[1.0, 3.0, 0.0], [0.0, 0.0, 0.0]], dims=("lat", "lon"),
        ...     coords={"lat": [0.0, 1.0], "lon": [0.0, 1.0, 2.0]}, name="sst",
        ... )
        >>> events = object_properties(label_objects(sst > 0), sst.to_dataset())
        >>> events["sst_mean"].values, events["n_cells"].values
        (array([2.]), array([2]))
    """
    check_objects(objects)
    if ds is None and variables is not None:
        raise ValueError("variables= needs ds, the Dataset that has them")
    timeless = "time" not in objects["label"].dims
    label = event_cells(objects)
    grid = LonLatGrid.of(label)
    cells = Cells.of(label.values, grid, n_events=objects.sizes["event"])
    area = footprint(cells, grid)["area"]
    found = {
        "radius": (
            np.sqrt(area / np.pi),
            {"long_name": "equal-area radius", "units": "m"},
        ),
        "n_cells": (
            cells.sum(np.ones(cells.key.size)).astype(np.int64),
            {"long_name": "number of cells of the event"},
        ),
    }
    fields = xr.Dataset() if ds is None else ds
    for name in fields.data_vars if variables is None else variables:
        field = fields[name]
        xr.align(objects["label"], field, join="exact")
        if timeless and "time" in field.dims:
            raise ValueError(f"the events are of one map: select a time of {name!r}")
        spread = planes(field.broadcast_like(objects["label"]).compute())
        values = spread.values.astype(np.float64)[cells.where]
        units = {"units": field.attrs["units"]} if "units" in field.attrs else {}
        for statistic, value in (
            ("mean", cells.mean(values)),
            ("min", -cells.max(-values)),
            ("max", cells.max(values)),
        ):
            attrs = {"long_name": f"{statistic} of {name} in the event"} | units
            found[f"{name}_{statistic}"] = (value, attrs)
    return objects.assign(
        {
            name: (("event",), value[:, 0], attrs)
            if timeless
            else (("event", "time"), value, attrs)
            for name, (value, attrs) in found.items()
        }
    )


def contingency_table(matches: xr.Dataset) -> xr.Dataset:
    """The hits, misses and false alarms of matched events.

    Over the whole record an event counts once: a pair is a hit, a reference event
    in no pair a miss, and a predicted one in no pair a false alarm. At one time,
    a hit is a pair of which both events are there, and an event that is there
    without its partner, or has none, is a miss or a false alarm.

    Args:
        matches: The matches Dataset of `match_objects`.

    Returns:
        ``hits``, ``misses``, ``false_alarms`` and ``correct_negatives`` on
        ``time``, and the same names with ``_total`` for the whole record. Without
        ``time`` only the totals. Correct negatives are NaN: the events that
        neither side has cannot be counted, so a score that needs them has no value.

    Raises:
        ValueError: If ``matches`` is no matches Dataset.

    Example:
        >>> import xarray as xr
        >>> from xrops.phenomena import label_objects, match_objects
        >>> grid = {"lat": [0.0, 1.0], "lon": [0.0, 1.0, 2.0]}
        >>> ours = [[True, False, True], [False, False, False]]
        >>> theirs = [[True, False, False], [False, False, False]]
        >>> pred, ref = (
        ...     label_objects(xr.DataArray(m, dims=("lat", "lon"), coords=grid))
        ...     for m in (ours, theirs)
        ... )
        >>> table = contingency_table(match_objects(pred, ref))
        >>> int(table["hits_total"]), int(table["false_alarms_total"])
        (1, 1)
    """
    check_matches(matches)
    hits = matches.sizes["pair"]
    table = xr.Dataset(
        {
            "hits_total": hits,
            "misses_total": matches.sizes["event_ref"] - hits,
            "false_alarms_total": matches.sizes["event_pred"] - hits,
            "correct_negatives_total": np.nan,
        }
    )
    if "time" not in matches.dims:
        return table
    ours, theirs = (
        matches[f"area_{side}"].notnull().transpose(f"event_{side}", "time")
        for side in ("pred", "ref")
    )
    both = paired(matches, ours, "pred") & paired(matches, theirs, "ref")
    hits_at = both.sum("pair")
    return table.assign(
        hits=hits_at,
        misses=theirs.sum("event_ref") - hits_at,
        false_alarms=ours.sum("event_pred") - hits_at,
        correct_negatives=xr.full_like(hits_at, np.nan, dtype=np.float64),
    )


def paired(matches: xr.Dataset, values: xr.DataArray, side: str) -> xr.DataArray:
    """The rows of one side's events, in the order of the pairs."""
    return values.sel({f"event_{side}": matches[side]}, drop=True).drop_vars(
        f"event_{side}", errors="ignore"
    )


def check_matches(matches: xr.Dataset) -> None:
    """Raise unless a Dataset is one of matches.

    Raises:
        ValueError: If it has no pairs, or no events of one side.
    """
    if not is_matches(matches):
        raise ValueError(
            "matches must be the Dataset of match_objects, with 'pair', 'event_pred' "
            "and 'event_ref' dims"
        )


def is_matches(value: object) -> bool:
    """Whether a value is a matches Dataset."""
    return isinstance(value, xr.Dataset) and {"pair", "event_pred", "event_ref"} <= set(
        value.dims
    )
