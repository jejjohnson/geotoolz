"""What a query of an Icechunk collection asks for, and the exact test of it."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import geopandas as gpd
import pandas as pd

from geocatalog._src._schema import empty_frame
from geocatalog._src.backends.icechunk.row import KINDS, encode_field
from geocatalog._src.backends.icechunk.schema import (
    CollectionSchema,
    CollectionSchemaError,
)
from geocatalog._src.backends.memory import InMemoryGeoCatalog, _coerce_interval
from geocatalog._src.base import CatalogRow
from geocatalog._src.geoslice import GeoSlice


@dataclasses.dataclass(frozen=True)
class Selection:
    """One query: a box, an interval and field filters, as the caller gave them.

    A row r with footprint g_r is kept by a box B and an interval [T₀, T₁] when

        keep(r) ⟺ g_r ∩ B ≠ ∅ ∧ t₀(r) ≤ T₁ ∧ t₁(r) ≥ T₀ ∧ fields(r)

    Args:
        bounds: B, in ``crs`` units; ``None`` keeps every place.
        crs: The CRS of ``bounds``; ``None`` means EPSG:4326, the catalog's.
        interval: [T₀, T₁], naive UTC; ``None`` keeps every time.
        where: Field name → a value, or a ``(lo, hi)`` range.
    """

    bounds: tuple[float, float, float, float] | None = None
    crs: Any = None
    interval: pd.Interval | None = None
    where: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def of(
        cls,
        slice_: GeoSlice | None,
        *,
        bounds: tuple[float, float, float, float] | None,
        crs: Any,
        time: tuple[Any, Any] | pd.Interval | None,
        where: Mapping[str, Any] | None,
        schema: CollectionSchema,
    ) -> Selection:
        """The selection of a `query` call, its filters checked against the schema.

        Raises:
            TypeError: Both ``slice_`` and any of ``bounds``, ``crs`` and
                ``time`` are given.
            CollectionSchemaError: ``where`` names a field the collection does
                not declare, or gives a value that is not of its type.
        """
        if slice_ is not None:
            if bounds is not None or time is not None or crs is not None:
                raise TypeError(
                    "query: pass either slice_ or (bounds + crs + time), not "
                    "both; a GeoSlice carries its own crs"
                )
            bounds, crs, time = slice_.bounds, slice_.crs, slice_.interval
        return cls(
            bounds=bounds,
            crs=crs,
            interval=None if time is None else _coerce_interval(time),
            where={
                name: _field_filter(name, value, schema)
                for name, value in (where or {}).items()
            },
        )

    def refine(self, rows: Sequence[CatalogRow]) -> list[CatalogRow]:
        """The rows that satisfy keep(r) exactly, in their order."""
        if self.where:
            rows = [row for row in rows if self._keeps_fields(row)]
        # The in-memory backend's predicate, so the two cannot drift apart.
        frame = rows_frame(rows)[["geometry"]].assign(position=range(len(rows)))
        kept = InMemoryGeoCatalog(frame, kind="raster").query(
            bounds=self.bounds, crs=self.crs, time=self.interval
        )
        return [rows[position] for position in kept.gdf["position"]]

    def _keeps_fields(self, row: CatalogRow) -> bool:
        for name, wanted in self.where.items():
            value = row.extras.get(name)
            if value is None:
                return False
            if not isinstance(wanted, tuple):
                if value != wanted:
                    return False
                continue
            low, high = wanted
            if (low is not None and value < low) or (
                high is not None and value >= high
            ):
                return False
        return True


def rows_frame(
    rows: Sequence[CatalogRow], *, columns: Iterable[str] = ()
) -> gpd.GeoDataFrame:
    """The rows as a catalog frame in EPSG:4326: extras, path, geometry, interval.

    ``columns`` are the extras a frame without rows still has.
    """
    if not rows:
        return empty_frame("EPSG:4326", dict.fromkeys([*columns, "filepath"], "object"))
    frame = gpd.GeoDataFrame(
        [
            {**row.extras, "filepath": row.filepath, "geometry": row.geometry}
            for row in rows
        ],
        geometry="geometry",
        crs="EPSG:4326",
    )
    frame.index = pd.IntervalIndex(
        [row.interval for row in rows], closed="both", name="datetime"
    )
    return frame


def _field_filter(name: str, value: Any, schema: CollectionSchema) -> Any:
    """``value`` as the rows store the field: one value, or a ``(lo, hi)`` tuple."""
    if name == "kind":
        if value not in KINDS:
            raise CollectionSchemaError(
                f"kind: {value!r} is not one of {', '.join(KINDS)}"
            )
        return value
    if name not in schema.fields:
        raise CollectionSchemaError(
            f"where: the collection declares no field {name!r}; it declares "
            f"{', '.join(['kind', *schema.fields])}"
        )
    value_type = schema.fields[name]
    if not isinstance(value, tuple | list):
        return encode_field(name, value, value_type)
    if len(value) != 2:
        raise CollectionSchemaError(
            f"{name}: a range is (lo, hi), with None for an open end; got {value!r}"
        )
    return tuple(
        None if bound is None else encode_field(name, bound, value_type)
        for bound in value
    )


__all__ = ["Selection", "rows_frame"]
