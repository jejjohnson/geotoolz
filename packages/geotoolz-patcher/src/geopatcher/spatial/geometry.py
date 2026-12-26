"""`geopatcher.spatial.geometry` — The patch's spatial extent and boundary policy.

`Rectangular` (an ``(h, w)`` pixel box), `SphericalCap` (a radius on the
sphere), `GeodesicBox` (a box in km that wraps in longitude, whose patches carry
`GeodesicIndices`), the point-cloud neighbourhoods `KNNGraph` / `RadiusGraph`, and
`PolygonIntersection`; `Geometry` is the base for custom shapes.
"""

from __future__ import annotations

from geopatcher._src.spatial.geometry import (
    GeodesicBox,
    GeodesicIndices,
    Geometry,
    KNNGraph,
    PolygonIntersection,
    RadiusGraph,
    Rectangular,
    SphericalCap,
)


__all__ = [
    "GeodesicBox",
    "GeodesicIndices",
    "Geometry",
    "KNNGraph",
    "PolygonIntersection",
    "RadiusGraph",
    "Rectangular",
    "SphericalCap",
]
