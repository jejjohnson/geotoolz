"""Coverage counts: scenes per UTC day, H3 cell and sensor, from metadata."""

from __future__ import annotations

import datetime as dt
import itertools
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import pandas as pd
import pyarrow as pa
import shapely
import shapely.geometry.base

from geocatalog._src._extras import require_extra
from geocatalog._src.sources import SourceRow
from geocatalog._src.utils.timeutil import to_naive_utc


_SCHEMA: pa.Schema = pa.schema(
    [
        ("day", pa.date32()),
        ("cell", pa.string()),
        ("sensor", pa.string()),
        ("scenes", pa.int64()),
        ("likely_clear", pa.int64()),
    ]
)
"""Columns of a coverage table, one row per (day, cell, sensor) with a scene."""

_KEYS = ["day", "cell", "sensor"]

_CellCounts = dict[tuple[dt.date, str], Counter[str]]


def counts(
    rows: Iterable[SourceRow],
    *,
    res: int = 7,
    cloud_max: float = 30.0,
    sensor: Callable[[SourceRow], str] | None = None,
) -> pa.Table:
    """Count the scenes, and the likely clear ones, per day, H3 cell and sensor.

    Only metadata is read: a scene covers a cell when its footprint contains
    the cell's centre, and is likely clear when its scene cloud cover
    (``properties["eo:cloud_cover"]``, in percent) is below ``cloud_max``.

    - A scene counts once, on the UTC day its interval starts, so a window is
      the sum of its days.
    - Rows with the same sensor and id are one scene, so overlapping searches
      can be chained; the first row wins.
    - A scene without a usable cloud cover (missing, or outside 0-100, such as
      Landsat's -1) counts in ``scenes`` only. A radar is never likely clear.
    - Every cell under a footprint is counted, also outside the area that was
      searched, where other scenes are missing: keep the area's own cells.

    Args:
        rows: Scenes from any `geocatalog.sources` adapter, with polygon
            footprints in EPSG:4326. Read once, so an iterator works.
        res: H3 resolution, 0-15 (7 is about 5 km² per cell).
        cloud_max: Scene cloud cover, in percent, below which a scene is
            likely clear.
        sensor: Names the sensor of a row. ``None`` uses ``row.collection``.

    Returns:
        A table with columns ``day``, ``cell`` (the H3 index as a string),
        ``sensor``, ``scenes`` and ``likely_clear``, sorted by the first
        three. Cells without a scene are absent.

    Raises:
        ModuleNotFoundError: h3 (the ``[coverage]`` extra) is not installed.
        ValueError: ``res`` is not an H3 resolution, or a row has no start
            time or no polygon in its footprint.

    Examples:
        >>> import pandas as pd
        >>> import shapely
        >>> from geocatalog.sources import SourceRow
        >>> noon = pd.Timestamp("2024-06-01T12:00")
        >>> scene = SourceRow(
        ...     id="a",
        ...     source="stac",
        ...     collection="sentinel-2-l2a",
        ...     geometry=shapely.box(-103.0, 31.0, -102.0, 32.0),
        ...     interval=pd.Interval(noon, noon, closed="both"),
        ...     properties={"eo:cloud_cover": 12.0},
        ... )
        >>> table = counts([scene], res=5)
        >>> table.column_names
        ['day', 'cell', 'sensor', 'scenes', 'likely_clear']
        >>> table["scenes"].unique().to_pylist()
        [1]
    """
    h3 = require_extra("h3", "coverage", feature="`geocatalog.coverage.counts`")
    if not 0 <= res <= 15:
        raise ValueError(f"res must be an H3 resolution, 0-15; got {res}")

    scenes: _CellCounts = defaultdict(Counter)
    likely_clear: _CellCounts = defaultdict(Counter)
    seen: set[tuple[str, str]] = set()
    for row in rows:
        name = row.collection if sensor is None else sensor(row)
        if (name, row.id) in seen:
            continue
        seen.add((name, row.id))
        key = (_start_day(row), name)
        cells = _covered_cells(h3, row, res)
        scenes[key].update(cells)
        if _is_likely_clear(row.properties, cloud_max):
            likely_clear[key].update(cells)

    records = [
        (day, cell, name, n, likely_clear[day, name][cell])
        for (day, name), per_cell in scenes.items()
        for cell, n in per_cell.items()
    ]
    columns = zip(*records, strict=True) if records else [()] * len(_SCHEMA)
    return _sorted(pa.table([list(c) for c in columns], schema=_SCHEMA))


def aggregate(table: pa.Table, *, res: int) -> pa.Table:
    """Sum a coverage table onto the coarser H3 cells of resolution ``res``.

    Each cell's counts are added to its parent's, per day and sensor, so the
    totals of ``scenes`` and ``likely_clear`` are kept. A parent's ``scenes``
    is therefore a sum over its children, not a number of distinct scenes: one
    scene over 40 of its children adds 40.

    Args:
        table: A table from `counts` (or several, concatenated).
        res: H3 resolution to sum to, no finer than the table's.

    Returns:
        A table with the columns and order of `counts`.

    Raises:
        ModuleNotFoundError: h3 (the ``[coverage]`` extra) is not installed.
        ValueError: ``res`` is finer than a cell of the table, or not an H3
            resolution.

    Examples:
        >>> import datetime as dt
        >>> fine = pa.table(
        ...     {
        ...         "day": [dt.date(2024, 6, 1)] * 2,
        ...         "cell": ["872830828ffffff", "87283082affffff"],
        ...         "sensor": ["emit", "emit"],
        ...         "scenes": [3, 2],
        ...         "likely_clear": [1, 0],
        ...     }
        ... )
        >>> coarse = aggregate(fine, res=3)
        >>> coarse["cell"].to_pylist(), coarse["scenes"].to_pylist()
        (['832830fffffffff'], [5])
    """
    h3 = require_extra("h3", "coverage", feature="`geocatalog.coverage.aggregate`")
    if not 0 <= res <= 15:
        raise ValueError(f"res must be an H3 resolution, 0-15; got {res}")

    # One parent lookup per distinct cell: a table repeats its cells every day.
    encoded = table["cell"].combine_chunks().dictionary_encode()
    parents = pa.array(
        [h3.cell_to_parent(cell, res) for cell in encoded.dictionary.to_pylist()],
        type=pa.string(),
    )
    coarse = table.set_column(
        table.column_names.index("cell"), "cell", parents.take(encoded.indices)
    )
    summed = coarse.group_by(_KEYS).aggregate(
        [("scenes", "sum"), ("likely_clear", "sum")]
    )
    columns = [summed[name] for name in (*_KEYS, "scenes_sum", "likely_clear_sum")]
    return _sorted(pa.table(columns, schema=_SCHEMA))


def _sorted(table: pa.Table) -> pa.Table:
    return table.sort_by([(key, "ascending") for key in _KEYS])


def _start_day(row: SourceRow) -> dt.date:
    start = to_naive_utc(row.interval.left)
    if start is pd.NaT:
        raise ValueError(f"scene {row.id!r} has no start time")
    return start.date()


def _is_likely_clear(properties: Mapping[str, Any], cloud_max: float) -> bool:
    try:
        cloud = float(properties.get("eo:cloud_cover"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return 0.0 <= cloud <= 100.0 and cloud < cloud_max


def _covered_cells(h3: Any, row: SourceRow, res: int) -> set[str]:
    """The H3 cells whose centre lies in the row's footprint."""
    polygons = _polygons(row.geometry)
    if not polygons:
        raise ValueError(
            f"scene {row.id!r} has no polygon footprint; got {row.geometry.geom_type}"
        )
    return {
        cell
        for polygon in polygons
        for piece in _narrow_pieces(polygon)
        for cell in h3.geo_to_cells(piece, res)
    }


def _polygons(geometry: shapely.geometry.base.BaseGeometry) -> list[shapely.Polygon]:
    """The non-empty polygons of a geometry, nested collections included."""
    if isinstance(geometry, shapely.Polygon):
        return [] if geometry.is_empty else [geometry]
    return [p for part in getattr(geometry, "geoms", ()) for p in _polygons(part)]


def _narrow_pieces(polygon: shapely.Polygon) -> list[shapely.Polygon]:
    """Cut a polygon into pieces that H3 reads the right way round.

    H3 takes an edge longer than 180° of longitude to cross the antimeridian,
    so a wide footprint (a global mosaic) would select its complement.
    """
    west, south, east, north = polygon.bounds
    if east - west < 180.0:
        return [polygon]
    n = math.ceil((east - west) / 90.0)
    edges = [west + (east - west) * i / n for i in range(n + 1)]
    return [
        piece
        for left, right in itertools.pairwise(edges)
        for piece in _polygons(
            polygon.intersection(shapely.box(left, south, right, north))
        )
    ]


__all__ = ["aggregate", "counts"]
