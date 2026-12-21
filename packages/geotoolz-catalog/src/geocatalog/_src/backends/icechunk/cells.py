"""Lon/lat cells of side ρ, the spatial key of an Icechunk collection."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import shapely
import shapely.geometry.base

from geocatalog._src._antimeridian import wrap_to_lonlat


def cover_cells(
    footprint: shapely.geometry.base.BaseGeometry, cell_degrees: float
) -> tuple[str, ...]:
    """The cells of side ρ that a lon/lat geometry touches.

        cells_ρ(g) = {(i, j) : g ∩ [iρ, (i+1)ρ) × [jρ, (j+1)ρ) ≠ ∅}

    If two geometries share a point they share a cell, so looking rows up by
    cell never drops a row whose footprint intersects the query box. A cell
    that g only touches on its open (east or north) edge may be included.

    Algorithm:
        1. Fold g back into [-180°, 180°] and take its parts.
        2. For each part, take the index range of its bounds:
           i ∈ ⌊west/ρ⌋ … ⌊east/ρ⌋, j ∈ ⌊south/ρ⌋ … ⌊north/ρ⌋.
        3. Keep the cells whose box intersects the part.
        4. Name each "<ρ>/<iρ>/<jρ>". The meridian 180° is -180°, and the
           parallel 90° belongs to the northernmost cells.

    Args:
        footprint: g, in EPSG:4326 degrees. It is read literally, as shapely
            reads it: a footprint across ±180° is either split there (what
            the catalog's ingest and `GeoSlice` queries produce) or continues
            past it (179° to 181°). A ring that jumps from 179° to -179° is
            the 358° wide band, not the 2° one.
        cell_degrees: ρ, the side of a cell in degrees; divides 180.

    Returns:
        The cell strings, sorted and distinct; empty for an empty geometry.

    Raises:
        ValueError: The bounds are not finite, or a latitude is outside
            [-90°, 90°] (swapped axes, or a projected CRS).

    Examples:
        >>> cover_cells(shapely.box(-103.62, 31.52, -102.45, 32.51), 1.0)
        ('1/-103/31', '1/-103/32', '1/-104/31', '1/-104/32')
        >>> cover_cells(shapely.box(179.2, 0.1, 180.3, 0.4), 0.5)
        ('0.5/-180/0', '0.5/179.5/0', '0.5/179/0')
    """
    if footprint.is_empty:
        return ()
    bounds = footprint.bounds
    if not all(map(math.isfinite, bounds)) or bounds[1] < -90 or bounds[3] > 90:
        raise ValueError(f"footprint bounds {bounds} are not lon/lat degrees")

    # Exact arithmetic: 0.3 / 0.1 is 2.999… in floating point, and an index
    # rounded the wrong way is a cell, and so a row, that a query misses.
    side = Fraction(repr(float(cell_degrees)))
    last_row = math.ceil(90 / side) - 1
    cells: set[str] = set()
    for part in shapely.get_parts(wrap_to_lonlat(footprint)):
        west, south, east, north = (math.floor(Fraction(b) / side) for b in part.bounds)
        cols, rows = np.meshgrid(
            np.arange(west, east + 1),
            np.arange(min(south, last_row), min(north, last_row) + 1),
        )
        cols, rows = cols.ravel(), rows.ravel()
        # One ulp outwards, so rounding an edge never excludes a point on it.
        boxes = shapely.box(
            np.nextafter(_edges(cols, side), -np.inf),
            np.nextafter(_edges(rows, side), -np.inf),
            np.nextafter(_edges(cols + 1, side), np.inf),
            np.nextafter(_edges(rows + 1, side), np.inf),
        )
        shapely.prepare(part)
        touched = shapely.intersects(part, boxes)
        for col, row in zip(cols[touched], rows[touched], strict=True):
            lon = int(col) * side
            lon = lon - 360 if lon == 180 else lon
            cells.add(f"{_degrees(side)}/{_degrees(lon)}/{_degrees(int(row) * side)}")
    return tuple(sorted(cells))


def _edges(index: np.ndarray, side: Fraction) -> np.ndarray:
    """The nearest floats to the exact cell edges iρ."""
    return np.array([float(int(i) * side) for i in index])


def _degrees(value: Fraction) -> str:
    """An exact decimal, without exponent or trailing zeros: 1, -103.5, 0.1.

    Exact because every value is a multiple of ρ, itself a finite decimal.
    """
    places = 0
    while (value * 10**places).denominator != 1:
        places += 1
    return f"{float(value):.{places}f}" if places else str(int(value))
