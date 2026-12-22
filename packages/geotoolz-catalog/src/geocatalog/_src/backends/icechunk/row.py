"""The row of one group of an Icechunk collection, as its JSON attribute."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import pyproj
import shapely
import shapely.geometry
import shapely.geometry.base

from geocatalog._src._antimeridian import wrap_to_lonlat
from geocatalog._src.backends.icechunk.cells import cover_cells
from geocatalog._src.backends.icechunk.schema import (
    ROW_ATTR,
    ROW_KEYS,
    CollectionSchema,
    CollectionSchemaError,
    ValueType,
    is_reserved,
)
from geocatalog._src.base import CatalogRow
from geocatalog._src.utils.timeutil import to_naive_utc


KINDS = ("scene", "product", "cube")


def row_uri(repo: str, snapshot: str, group: str) -> str:
    """The ``filepath`` of a row: its group, at one snapshot of a repository."""
    return f"icechunk://{repo}@{snapshot}/{group}"


def encode_row(
    row: Mapping[str, Any],
    *,
    footprint: shapely.geometry.base.BaseGeometry,
    crs: Any,
    schema: CollectionSchema,
) -> dict[str, Any]:
    """Validate a row against the schema and give its `ROW_ATTR` value.

    Args:
        row: ``kind``, ``start_time`` and ``end_time`` (required), ``parent``
            (the source's ``icechunk://`` URI), and any extra field. Extras
            the schema declares are checked against their type; the others are
            stored but not indexed.
        footprint: The footprint in EPSG:4326, split at ±180° or continuing
            past it (see `cover_cells`).
        crs: The group's native CRS.
        schema: The collection's schema.

    Returns:
        A strict-JSON mapping. Times are naive UTC, cut to milliseconds.

    Raises:
        CollectionSchemaError: Naming the field: a required one is missing, a
            time is unreadable, the interval is reversed or longer than Δ, a
            declared field has the wrong type, or an extra is not JSON.
    """
    values = dict(row)
    clash = [name for name in values if name not in ROW_KEYS and is_reserved(name)]
    if clash:
        raise CollectionSchemaError(f"{clash[0]}: reserved by the catalog; rename it")
    kind = values.pop("kind", None)
    if kind not in KINDS:
        raise CollectionSchemaError(f"kind: {kind!r} is not one of {', '.join(KINDS)}")
    start = _time("start_time", values.pop("start_time", None))
    end = _time("end_time", values.pop("end_time", None))
    if end < start:
        raise CollectionSchemaError(f"end_time: {end} is before start_time {start}")
    if end - start > schema.max_duration:
        raise CollectionSchemaError(
            f"end_time: the row lasts {end - start}, longer than the "
            f"collection's max_duration of {schema.max_duration}"
        )
    parent = values.pop("parent", None)
    if parent is not None and not isinstance(parent, str):
        raise CollectionSchemaError(f"parent: {parent!r} is not a URI")
    try:
        native_crs = pyproj.CRS.from_user_input(crs).to_string()
    except pyproj.exceptions.CRSError as exc:
        raise CollectionSchemaError(f"crs: {exc}") from exc
    if footprint.is_empty:
        raise CollectionSchemaError("footprint: is empty")
    try:
        cells = cover_cells(footprint, schema.cell_degrees)
    except ValueError as exc:
        raise CollectionSchemaError(f"footprint: {exc}") from exc
    lonlat = wrap_to_lonlat(shapely.force_2d(footprint))

    encoded: dict[str, Any] = {
        "kind": kind,
        "start_time": start.isoformat(timespec="milliseconds"),
        "end_time": end.isoformat(timespec="milliseconds"),
        "crs": native_crs,
        "bbox": list(lonlat.bounds),
        "footprint": shapely.geometry.mapping(lonlat),
        "cells": list(cells),
    }
    if parent is not None:
        encoded["parent"] = parent
    encoded["extras"] = {
        name: encode_field(name, value, schema.fields.get(name))
        for name, value in values.items()
    }
    # Tuples become lists, as they are when the attribute is read back.
    return json.loads(json.dumps(encoded, allow_nan=False))


def decode_row(attrs: Mapping[str, Any], *, filepath: str) -> CatalogRow:
    """The `CatalogRow` a group's `ROW_ATTR` value describes.

    The row's CRS is EPSG:4326, the footprint's; the group's own CRS is the
    ``native_crs`` extra, beside ``kind``, ``parent`` and the row's extras.

    Args:
        attrs: The value of `ROW_ATTR`.
        filepath: The URI that names the group at a snapshot.

    Raises:
        CollectionSchemaError: The value lacks a field.
    """
    try:
        extras = {
            **attrs["extras"],
            "kind": attrs["kind"],
            "native_crs": attrs["crs"],
        }
        if "parent" in attrs:
            extras["parent"] = attrs["parent"]
        return CatalogRow(
            filepath=filepath,
            geometry=shapely.geometry.shape(attrs["footprint"]),
            interval=pd.Interval(
                pd.Timestamp(attrs["start_time"]),
                pd.Timestamp(attrs["end_time"]),
                closed="both",
            ),
            crs=pyproj.CRS.from_epsg(4326),
            extras=extras,
        )
    except KeyError as exc:
        raise CollectionSchemaError(
            f"{exc.args[0]}: missing from the {ROW_ATTR} of {filepath}"
        ) from exc


def _time(name: str, value: Any) -> pd.Timestamp:
    """A naive-UTC time cut to the milliseconds the row stores."""
    if value is None:
        raise CollectionSchemaError(f"{name}: is required")
    try:
        time = to_naive_utc(value)
    except (TypeError, ValueError) as exc:
        raise CollectionSchemaError(f"{name}: {value!r} is not a time") from exc
    if time is pd.NaT:
        raise CollectionSchemaError(f"{name}: is required, not NaT")
    return time.floor("ms")


def encode_field(name: str, value: Any, value_type: ValueType | None) -> Any:
    """A field as the row stores it, checked against its declared type if any."""
    if isinstance(value, np.generic) and not isinstance(value, np.datetime64):
        value = value.item()
    if value_type is None:
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise CollectionSchemaError(f"{name}: not a JSON value ({exc})") from exc
        return value
    if value_type == "timestamp":
        return _time(name, value).isoformat(timespec="milliseconds")
    number = isinstance(value, int | float) and not isinstance(value, bool)
    valid = {
        "string": isinstance(value, str),
        "bool": isinstance(value, bool),
        "int64": number and isinstance(value, int) and -(2**63) <= value < 2**63,
        "float64": number and math.isfinite(value),
    }[value_type]
    if not valid:
        raise CollectionSchemaError(
            f"{name}: {value!r} is not a {value_type}, the type the collection "
            "declares; leave the field out when it is unknown"
        )
    return float(value) if value_type == "float64" else value


__all__ = ["KINDS", "decode_row", "encode_field", "encode_row", "row_uri"]
