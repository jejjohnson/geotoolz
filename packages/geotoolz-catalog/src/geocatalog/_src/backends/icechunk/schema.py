"""The schema of an Icechunk collection: cell size ρ, longest interval Δ, fields.

The schema lives on the repository's root group as `SCHEMA_ATTR`; each group
under ``scenes/``, ``products/`` and ``cubes/`` carries its row as `ROW_ATTR`.
Decisions D17 to D19 of ``docs/catalog/design/icechunk3-collections.md``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, Literal, get_args

import pandas as pd

from geocatalog._src._schema import INTERNAL_COLUMNS, RESERVED_COLUMNS, STATE_MARKER
from geocatalog._src.base import GeoCatalogError


ValueType = Literal["int64", "float64", "timestamp", "bool", "string"]

ROW_ATTR = "geocatalog:row"
"""The attribute of a group that holds its row."""

SOURCE_ATTR = "geocatalog:source"
"""The attribute that says which files a group's virtual chunks refer to."""

SCHEMA_ATTR = "geocatalog:schema"
"""The attribute of the root group that holds the collection's schema."""

SCHEMA_VERSION = 1

ROOTS = ("scenes", "products", "cubes")
"""The top-level groups whose descendants may carry a row."""

ROW_KEYS = ("kind", "start_time", "end_time", "parent")
"""What a row says about itself, beside its extras."""

DERIVED_KEYS = ("bbox", "cells", "crs", "extras", "footprint", "native_crs")
"""What the catalog adds to a row."""

# Names a catalog frame gives another meaning: its own columns, and the one
# that makes it a catalog of model states.
_FRAME_KEYS = RESERVED_COLUMNS | INTERNAL_COLUMNS | {STATE_MARKER}


def is_reserved(name: str) -> bool:
    """Whether ``name`` cannot be an extra field of a row."""
    return name in {*ROW_KEYS, *DERIVED_KEYS, *_FRAME_KEYS}


_ONE_HOUR = pd.Timedelta(hours=1)

_DOCS = "docs/catalog/how-to/create-icechunk-collection.md, 'Choosing the cell size'"


class CollectionSchemaError(GeoCatalogError, ValueError):
    """A collection's schema is invalid, or a row does not fit it.

    The message names the field at fault.
    """


@dataclasses.dataclass(frozen=True)
class CollectionSchema:
    """What every row of an Icechunk collection holds, and what is indexed.

    A place-and-time query first looks up the rows that share a cell of side
    ρ with the box and start in [T₀ - Δ, T₁], then tests those exactly. Both
    keys are stored with the rows, so ρ and Δ are fixed when the collection
    is created.

    Args:
        cell_degrees: ρ, the side of a spatial cell in degrees. Required,
            because it depends on the dataset's footprints: about half a
            footprint's side.
        max_duration: Δ, the longest interval a row may have.
        fields: Extra row fields to index, by name, with their value type:
            ``"int64"``, ``"float64"``, ``"timestamp"``, ``"bool"`` or
            ``"string"``. Use the STAC property name where there is one.
        cell_scheme: How cells are cut; only ``"lonlat"``.

    Raises:
        CollectionSchemaError: ρ is missing or does not divide 180, Δ is
            negative, or a field has an unknown type, a name the catalog
            reserves, or one that a JSON Pointer would need escaped (``/`` or
            ``~``).

    Examples:
        >>> schema = CollectionSchema(
        ...     cell_degrees=0.5,
        ...     max_duration=pd.Timedelta(minutes=1),
        ...     fields={"eo:cloud_cover": "float64"},
        ... )
        >>> [index["name"] for index in schema.index_definitions()][-1]
        'geocatalog:extras:eo:cloud_cover'
        >>> CollectionSchema.from_attrs(schema.to_attrs()) == schema
        True
    """

    # Required; the None only lets the error say how to choose it.
    cell_degrees: float = None  # type: ignore[assignment]
    max_duration: pd.Timedelta = _ONE_HOUR
    fields: Mapping[str, ValueType] = dataclasses.field(default_factory=dict)
    cell_scheme: Literal["lonlat"] = "lonlat"

    def __post_init__(self) -> None:
        object.__setattr__(self, "cell_degrees", _cell_degrees(self.cell_degrees))
        object.__setattr__(self, "max_duration", _max_duration(self.max_duration))
        object.__setattr__(self, "fields", dict(self.fields))
        for name, value_type in self.fields.items():
            if not isinstance(name, str) or not name or "/" in name or "~" in name:
                raise CollectionSchemaError(
                    f"fields: {name!r} must be a non-empty name without '/' or '~'"
                )
            if is_reserved(name):
                raise CollectionSchemaError(
                    f"fields: {name!r} is reserved by the catalog; rename the field"
                )
            if value_type not in get_args(ValueType):
                raise CollectionSchemaError(
                    f"fields[{name!r}]: {value_type!r} is not one of "
                    f"{', '.join(get_args(ValueType))}"
                )
        if self.cell_scheme != "lonlat":
            raise CollectionSchemaError(
                f"cell_scheme: {self.cell_scheme!r} is not supported; use 'lonlat'"
            )

    def index_definitions(self) -> list[dict[str, Any]]:
        """The ``Session.create_index`` arguments of every index declared.

        Three core indexes (cell, start time, kind), then one per declared
        field. Each covers only groups that carry a row, and is strict: a
        value that does not convert fails the commit that writes it.
        """
        row = f"/{ROW_ATTR}"
        definitions: list[dict[str, Any]] = [
            {
                "name": "geocatalog:cell",
                "value_type": "string",
                "selector": f"{row}/cells",
            },
            {
                "name": "geocatalog:start_time",
                "value_type": "timestamp",
                "selector": f"{row}/start_time",
            },
            {
                "name": "geocatalog:kind",
                "value_type": "string",
                "selector": f"{row}/kind",
            },
        ]
        for name, value_type in self.fields.items():
            definitions.append(
                {
                    "name": f"geocatalog:extras:{name}",
                    "value_type": value_type,
                    "selector": f"{row}/extras/{name}",
                }
            )
        for definition in definitions:
            if definition["value_type"] == "timestamp":
                definition["transforms"] = [{"assume_tz": "UTC"}]
            definition["where"] = {
                "and": [
                    {"node_type": "group"},
                    {"attr": {"pointer": row, "exists": True}},
                ]
            }
            definition["strict"] = True
        return definitions

    def to_attrs(self) -> dict[str, Any]:
        """The JSON value stored on the root group as `SCHEMA_ATTR`."""
        return {
            "version": SCHEMA_VERSION,
            "cell_scheme": self.cell_scheme,
            "cell_degrees": self.cell_degrees,
            "max_duration": self.max_duration.isoformat(),
            "fields": dict(self.fields),
        }

    @classmethod
    def from_attrs(cls, attrs: Mapping[str, Any]) -> CollectionSchema:
        """The schema a root group's `SCHEMA_ATTR` value describes.

        Raises:
            CollectionSchemaError: The value was written by a version of
                geocatalog this one cannot read, or lacks a field.
        """
        if attrs.get("version") != SCHEMA_VERSION:
            raise CollectionSchemaError(
                f"version: this geocatalog reads {SCHEMA_ATTR} version "
                f"{SCHEMA_VERSION}, not {attrs.get('version')!r}"
            )
        names = [field.name for field in dataclasses.fields(cls)]
        missing = [name for name in names if name not in attrs]
        if missing:
            raise CollectionSchemaError(f"{SCHEMA_ATTR} lacks {', '.join(missing)}")
        return cls(**{name: attrs[name] for name in names})


def _cell_degrees(value: Any) -> float:
    if value is None:
        raise CollectionSchemaError(
            "cell_degrees is required: about half the side of the dataset's "
            f"footprints, in degrees. See {_DOCS}."
        )
    try:
        side = float(value)
    except (TypeError, ValueError) as exc:
        raise CollectionSchemaError(f"cell_degrees: {value!r} is not a number") from exc
    # The decimal the caller wrote: 0.1 divides 180, though its float does not.
    if (
        not math.isfinite(side)
        or side <= 0
        or (180 / Fraction(repr(side))).denominator != 1
    ):
        raise CollectionSchemaError(
            f"cell_degrees: {value!r} does not divide 180 degrees. See {_DOCS}."
        )
    return side


def _max_duration(value: Any) -> pd.Timedelta:
    try:
        duration = pd.Timedelta(value)
    except (TypeError, ValueError) as exc:
        raise CollectionSchemaError(
            f"max_duration: {value!r} is not a duration"
        ) from exc
    if duration is pd.NaT or duration < pd.Timedelta(0):
        raise CollectionSchemaError(f"max_duration: {value!r} must be 0 or longer")
    return duration
