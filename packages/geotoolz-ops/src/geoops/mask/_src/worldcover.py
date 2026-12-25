"""Reading ESA WorldCover 2021 v200 classes over a box.

The archive is one GeoTIFF per 3° x 3° tile, all on one global EPSG:4326
grid of 12,000 pixels per degree (about 10 m), so tiles join by integer
pixel offsets. Tiles that hold no land are not published; the archive's
own index lists the ones that are.
"""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from geoarray import GeoArray


#: The public archive of WorldCover 2021 v200 (no account needed).
WORLDCOVER_ARCHIVE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021"

#: The credit line the CC BY 4.0 licence asks for (Zanaga et al., 2022).
WORLDCOVER_ATTRIBUTION = (
    "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data "
    "(2021) processed by ESA WorldCover consortium (CC BY 4.0, "
    "doi:10.5281/zenodo.7254221)"
)

#: The class code of pixels WorldCover left unclassified.
UNCLASSIFIED = 0

#: Product grid: 36,000 pixels per 3° tile, so 1/12,000° per pixel.
_PER_DEGREE = 12_000
_TILE_DEGREES = 3
_TILE = _TILE_DEGREES * _PER_DEGREE
#: Tile columns around the globe.
_TILE_COLUMNS = 360 // _TILE_DEGREES
#: Southern edge of the product: Antarctica is not mapped.
_SOUTH = -60.0
#: Pixels read beyond the box, so edge pixels average whole neighbourhoods.
_MARGIN = 2


def tile_name(row: int, col: int) -> str:
    """The name of a 3° tile from its row (from 90° N) and column (from 180° W).

    A tile is named after its south-west corner; columns wrap around the
    globe.

    Example:
        >>> tile_name(17, 58)
        'N36W006'
    """
    south = 90 - _TILE_DEGREES * (row + 1)
    west = -180 + _TILE_DEGREES * (col % _TILE_COLUMNS)
    ns, ew = "N" if south >= 0 else "S", "E" if west >= 0 else "W"
    return f"{ns}{abs(south):02d}{ew}{abs(west):03d}"


def read_worldcover(
    bounds: tuple[float, float, float, float], source: str = WORLDCOVER_ARCHIVE
) -> GeoArray:
    """WorldCover class codes over a longitude / latitude box.

    Args:
        bounds: ``(west, south, east, north)`` in degrees. ``west > east``
            is a box across the antimeridian.
        source: The archive's root, a URL or a local copy: a directory
            holding ``esa_worldcover_grid.geojson`` and ``map/``.

    Returns:
        ``(H, W)`` ``uint8`` GeoArray in EPSG:4326 covering the box, ``0``
        where the product has no class (its fill value). Across the
        antimeridian longitudes run on past 180°.

    Raises:
        ValueError: The box reaches south of 60° S, which is not mapped.
    """
    from geoops.io import ReadWindow

    west, south, east, north = bounds
    if south < _SOUTH:
        raise ValueError(
            f"WorldCover does not map south of 60° S; the box reaches {south:.2f}°"
        )
    if east < west:
        east += 360.0
    col0 = math.floor((west + 180) * _PER_DEGREE) - _MARGIN
    col1 = math.ceil((east + 180) * _PER_DEGREE) + _MARGIN
    row0 = max(math.floor((90 - north) * _PER_DEGREE) - _MARGIN, 0)
    row1 = math.ceil((90 - south) * _PER_DEGREE) + _MARGIN

    classes = np.full((row1 - row0, col1 - col0), UNCLASSIFIED, dtype=np.uint8)
    published = _published_tiles(source)
    for tile_row in range(row0 // _TILE, (row1 - 1) // _TILE + 1):
        for tile_col in range(col0 // _TILE, (col1 - 1) // _TILE + 1):
            name = tile_name(tile_row, tile_col)
            if name not in published:
                continue
            top, left = tile_row * _TILE, tile_col * _TILE
            r0, r1 = max(row0, top), min(row1, top + _TILE)
            c0, c1 = max(col0, left), min(col1, left + _TILE)
            tile = ReadWindow(
                src=f"{source}/map/ESA_WorldCover_10m_2021_v200_{name}_Map.tif",
                window=(c0 - left, r0 - top, c1 - c0, r1 - r0),
                boundless=False,
            )()
            classes[r0 - row0 : r1 - row0, c0 - col0 : c1 - col0] = np.asarray(
                tile
            ).reshape(r1 - r0, c1 - c0)
    step = 1 / _PER_DEGREE
    return GeoArray(
        classes,
        (step, 0.0, col0 * step - 180, 0.0, -step, 90 - row0 * step),
        "EPSG:4326",
        fill_value=UNCLASSIFIED,
        dims=("y", "x"),
    )


@cache
def _published_tiles(source: str) -> frozenset[str]:
    """The names of the tiles the archive holds, from its index."""
    index = f"{source}/esa_worldcover_grid.geojson"
    if index.startswith(("http://", "https://")):
        with urlopen(index, timeout=60) as response:
            grid = json.load(response)
    else:
        grid = json.loads(Path(index).read_text())
    return frozenset(f["properties"]["ll_tile"] for f in grid["features"])
