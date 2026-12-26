"""`spatial.geometry.Geometry` — shape + scale of the neighborhood the operator sees.

Each `spatial.geometry.Geometry` subclass knows how to translate an anchor into
backend-specific indices on each `Domain` it supports. The dispatch is
explicit ``isinstance`` rather than `functools.singledispatchmethod`
because the raster path matches a protocol (`RasterDomain`: a
`geoarray.Grid`, or anything with a ``grid`` — every `geoarray.RasterSource`)
rather than a single concrete class — Protocol nominal-typing is
unreliable in `singledispatch` registries.

Six geometries:

- `spatial.geometry.Rectangular`     — Raster + Grid
- `spatial.geometry.SphericalCap`    — Grid + Point
- `spatial.geometry.GeodesicBox`     — Grid (longitude and latitude)
- `spatial.geometry.KNNGraph`        — Point + Vector
- `spatial.geometry.RadiusGraph`     — Point + Vector
- `spatial.geometry.PolygonIntersection` — Raster + Vector
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from geophysix.earth import (
    SPHERE,
    great_circle_distance,
    meridian_degree_length,
    parallel_degree_length,
)

from geopatcher._src._serialize import config_from_fields
from geopatcher._src.carrier import raster_grid
from geopatcher._src.domains import GridDomain, PointDomain, VectorDomain


BoundaryMode = Literal["drop", "pad", "shrink", "raise", "reflect"]
_VALID_BOUNDARY_MODES: tuple[str, ...] = (
    "drop",
    "pad",
    "shrink",
    "raise",
    "reflect",
)


def _is_raster_domain(domain: Any) -> bool:
    """A domain is a raster one if it is a `geoarray.Grid` or has a ``grid``.

    Every `geoarray.RasterSource` does (see `RasterDomain`).
    """
    return raster_grid(domain) is not None


class Geometry:
    """Base for spatial neighborhood definitions.

    Subclasses override `neighborhood` (anchor → backend-specific
    indices). Anchor placement is the sampler's job.
    """

    forbid_in_yaml: ClassVar[bool] = False

    def neighborhood(self, domain: Any, anchor: Any) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__} doesn't support {type(domain).__name__} domains."
        )

    def get_config(self) -> dict[str, Any]:
        return {}


@dataclass(eq=False)
class Rectangular(Geometry):
    """Axis-aligned box — the bread-and-butter raster / grid geometry.

    Args:
        size: For raster, ``(height, width)`` in pixels. For grid, one
            length per declared dim in the domain's coord order.
        boundary: How to treat anchors whose patch would overflow the
            domain edge. See `BoundaryMode` and ``docs/patcher/patching.md``.

            - ``"drop"`` (default): samplers only place anchors whose
              patch fits in-domain; the trailing residual is dropped, and
              a patch larger than the domain yields no anchors at all.
            - ``"pad"``: the sampler places the edge anchor (the first
              whose patch reaches the edge); out-of-bounds cells are
              filled with the reader's nodata, or ``pad_value``. A
              `GeoArray` source with ``fill_value=None`` pads float data
              with NaN (the chip declares NaN) and raises for integer or
              bool data.
            - ``"reflect"``: as ``"pad"``, but the overflow is
              mirror-padded from the interior (numpy ``mode="reflect"``,
              repeated when the overflow exceeds the domain).
            - ``"shrink"``: as ``"pad"``, but the window is clipped to the
              domain on every side (a negative anchor included), so the
              patch is smaller at the edge; weights crop to match.
            - ``"raise"``: as ``"pad"``, but `SpatialPatcher.split`
              raises on the first overflowing window.

            Honoured on raster domains and on `GridDomain` slice dicts.
            ``"pad"`` / ``"reflect"`` are applied by the patcher itself —
            the overflowing window is clipped to the domain, read once,
            then padded up to the full geometry size with the chip's
            georeferencing kept exact — so they work for any `Field`.
            Merging is likewise boundary-agnostic: every dense
            aggregation crops chip data and weights to the in-domain part
            of the patch's indices.
        pad_value: Constant fill for ``boundary="pad"``. When ``None``
            (default) the out-of-bounds region is filled with the
            reader's nodata; set a number to force a specific constant.
            It must be representable in the field's dtype (checked at
            read time — ``-999`` into a ``uint16`` raster raises instead
            of wrapping). Ignored by every other boundary mode.
    """

    size: tuple[int, ...]
    boundary: BoundaryMode = "drop"
    pad_value: float | None = None

    def __post_init__(self) -> None:
        if self.boundary not in _VALID_BOUNDARY_MODES:
            raise ValueError(
                f"invalid boundary mode {self.boundary!r}; "
                f"expected one of {_VALID_BOUNDARY_MODES}"
            )
        if self.pad_value is not None and (
            isinstance(self.pad_value, bool)
            or not isinstance(self.pad_value, numbers.Real)
        ):
            raise TypeError(
                f"pad_value must be a real number or None, got {self.pad_value!r}"
            )

    def neighborhood(self, domain: Any, anchor: Any) -> Any:
        if _is_raster_domain(domain):
            from rasterio.windows import Window

            row_off, col_off = int(anchor[0]), int(anchor[1])
            ph, pw = int(self.size[-2]), int(self.size[-1])
            if self.boundary == "shrink":
                dh, dw = int(domain.shape[-2]), int(domain.shape[-1])
                row_off, ph = _shrink_axis(row_off, ph, dh)
                col_off, pw = _shrink_axis(col_off, pw, dw)
            return Window(col_off=col_off, row_off=row_off, width=pw, height=ph)
        if isinstance(domain, GridDomain):
            dims = list(domain.coords)
            if len(self.size) != len(dims):
                raise ValueError(
                    f"size must name every GridDomain dim: got size={tuple(self.size)} "
                    f"for dims {tuple(dims)}."
                )
            out = {}
            for d, sz in zip(dims, self.size, strict=True):
                start, length = int(anchor[d]), int(sz)
                if self.boundary == "shrink":
                    start, length = _shrink_axis(start, length, len(domain.coords[d]))
                out[d] = slice(start, start + length)
            return out
        raise NotImplementedError(
            f"spatial.geometry.Rectangular doesn't support "
            f"{type(domain).__name__} domains."
        )

    def get_config(self) -> dict[str, Any]:
        return config_from_fields(self)


@dataclass(eq=False)
class SphericalCap(Geometry):
    """Geodesic cap of radius ``radius_km`` — for lat/lon fields near the poles.

    On a `GridDomain` the latitude / longitude dims are found by name
    (``lat`` / ``latitude`` and ``lon`` / ``longitude``). The anchor is
    either the index dict a grid sampler yields (the cap is centred on
    the cell at those indices) or a ``(lat, lon)`` value pair. The
    neighborhood is the cap's bounding box as a ``{dim: slice}`` dict —
    every other dim kept whole — plus the boolean mask of cells inside
    the cap, which becomes the patch weights. On a `PointDomain` it is
    the indices of the points inside the cap.

    Args:
        radius_km: Cap radius in kilometres, used as great-circle distance
            from the anchor, on the IUGG mean sphere (R = 6371.0088 km).
    """

    radius_km: float

    def neighborhood(self, domain: Any, anchor: Any) -> Any:
        if isinstance(domain, GridDomain):
            return self._grid_neighborhood(domain, anchor)
        if isinstance(domain, PointDomain):
            # PointDomain coords are (x, y) = (lon, lat), matching the
            # GeoPandas / xvec adapter convention. The KNN/radius haversine
            # paths on PointDomain use anchor[0] = lon, anchor[1] = lat;
            # mirror that here so spherical-cap on the natural (lon, lat)
            # anchor doesn't quietly swap coordinates.
            lon_a, lat_a = float(anchor[0]), float(anchor[1])
            lat_pts = domain.coords[:, 1]
            lon_pts = domain.coords[:, 0]
            d = _haversine_km(lat_a, lon_a, lat_pts, lon_pts)
            return np.flatnonzero(d <= self.radius_km)
        raise NotImplementedError(
            f"spatial.geometry.SphericalCap doesn't support {type(domain).__name__} "
            "domains."
        )

    def _grid_neighborhood(self, domain: GridDomain, anchor: Any) -> _MaskedWindow:
        lat_dim, lon_dim, lat, lon = lat_lon_of(domain, "SphericalCap")
        if isinstance(anchor, dict):
            lat_a, lon_a = lat[int(anchor[lat_dim])], lon[int(anchor[lon_dim])]
        else:
            lat_a, lon_a = float(anchor[0]), float(anchor[1])
        llat, llon = np.meshgrid(lat, lon, indexing="ij")
        inside = _haversine_km(lat_a, lon_a, llat, llon) <= self.radius_km
        rows, cols = (
            np.flatnonzero(inside.any(axis=1)),
            np.flatnonzero(inside.any(axis=0)),
        )
        if rows.size == 0:
            raise ValueError(
                f"spatial.geometry.SphericalCap of {self.radius_km} km around "
                f"({lat_a}, {lon_a}) contains no grid cell."
            )
        box = {
            lat_dim: slice(int(rows[0]), int(rows[-1]) + 1),
            lon_dim: slice(int(cols[0]), int(cols[-1]) + 1),
        }
        mask_2d = inside[box[lat_dim], box[lon_dim]]
        indexer = {
            d: box.get(d, slice(0, len(domain.coords[d]))) for d in domain.coords
        }
        # Lay the (lat, lon) mask out in the domain's dim order, broadcast
        # over every other dim, so it matches the selected chip's shape.
        spatial = [d for d in domain.coords if d in box]
        if spatial != [lat_dim, lon_dim]:
            mask_2d = mask_2d.T
        shape = [s.stop - s.start for s in indexer.values()]
        expand = [1 if d not in box else n for d, n in zip(indexer, shape, strict=True)]
        mask = np.broadcast_to(mask_2d.reshape(expand), shape)
        return _MaskedWindow(window=indexer, mask=mask)

    def get_config(self) -> dict[str, Any]:
        return config_from_fields(self)


#: One degree of latitude on the IUGG mean sphere, in km (111.195).
KM_PER_DEGREE = float(meridian_degree_length(0.0, earth=SPHERE)) / 1000.0

#: Slack on the edge of a box, in degrees (0.1 m), so that rounding leaves no
#: cell between two boxes that touch.
_EDGE_SLACK = 1e-6


class GeodesicIndices(dict[str, Any]):
    """The cells of one `GeodesicBox`, and where on the sphere they are.

    A ``{dim: slice}`` dict, as every grid patch has, except that the
    longitudes of a box over the edge of the grid are an integer array: a
    slice cannot go from the last column to the first. It stays on
    `Patch.indices`, so a method that maps the patch finds its frame here.

    Attributes:
        centre: ``(lat, lon)`` of the box in degrees.
        size_km: Width of the box in km.
        lat: ``(ny,)`` latitudes of the cells in degrees.
        lon: ``(nx,)`` longitudes in degrees, within 180° of the centre. They
            do not jump at the date line, as the coordinates of the grid do.
        edge_km: ``{dim: (n,) array}``, the distance of each cell centre from
            the nearest edge of the patch, in km. It is half a cell or more.
            Infinite for the longitudes of a patch that goes round the Earth.
    """

    def __init__(
        self,
        indexer: dict[str, Any],
        *,
        centre: tuple[float, float],
        size_km: float,
        lat: np.ndarray,
        lon: np.ndarray,
        edge_km: dict[str, np.ndarray],
    ) -> None:
        super().__init__(indexer)
        self.centre = centre
        self.size_km = size_km
        self.lat = lat
        self.lon = lon
        self.edge_km = edge_km

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the patch, one entry for each dim of the domain."""
        return tuple(_index_length(index) for index in self.values())

    @property
    def north_km(self) -> np.ndarray:
        """``(ny,)`` distances north of the centre in km."""
        return (self.lat - self.centre[0]) * KM_PER_DEGREE

    @property
    def east_km(self) -> np.ndarray:
        """``(nx,)`` distances east of the centre in km, at its latitude."""
        return (self.lon - self.centre[1]) * _km_per_degree_east(self.centre[0])

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(west, south, east, north)`` of the box in degrees.

        ``west`` may be below -180 and ``east`` above 180, so ``west < east``
        also over the date line.
        """
        lat, lon = self.centre
        up = 0.5 * self.size_km / KM_PER_DEGREE
        side = 0.5 * _box_width(self.size_km, lat)
        return lon - side, max(lat - up, -90.0), lon + side, min(lat + up, 90.0)

    @property
    def length_error(self) -> float:
        """Largest relative error of `east_km` in the patch.

        ``max_φ |cos φ / cos φ_c - 1|`` over the rows φ, with φ_c the latitude
        of the centre: a flat box is only right along its middle.
        """
        scale = np.cos(np.deg2rad(self.lat)) / np.cos(np.deg2rad(self.centre[0]))
        return float(np.abs(scale - 1.0).max())

    def get_config(self) -> dict[str, Any]:
        """The indices as plain numbers, for a log or a job of its own.

        Cell ``k`` along ``dim`` is ``(start[dim] + k) % n`` for a dim of
        length ``n``. ``GeodesicBox(size_km).neighborhood(domain, centre)``
        gives the same indices.
        """
        return {
            "centre": [float(v) for v in self.centre],
            "size_km": float(self.size_km),
            "bounds": [float(v) for v in self.bounds],
            "start": {
                dim: int(index.start if isinstance(index, slice) else index[0])
                for dim, index in self.items()
            },
            "size": dict(zip(self, self.shape, strict=True)),
        }


@dataclass(eq=False)
class GeodesicBox(Geometry):
    """A box of ``size_km`` by ``size_km`` on a grid of longitude and latitude.

    The number of columns follows the latitude: 1,100 km are 40 cells of 0.25°
    at the equator and 79 at 60°. The box wraps in longitude, so one over the
    date line, or over the edge of a grid from 0° to 360°, is one patch.

    With the centre (φ_c, λ_c) and R the mean radius, the cells inside have::

        R |φ - φ_c| <= size_km / 2
        R cos φ_c |λ - λ_c| <= size_km / 2

    The box is flat, so its width is right along its middle and off by
    ``cos φ / cos φ_c - 1`` at another latitude φ. At the edge of 1,100 km that
    is 0.4 % at the equator, 5 % at 30° and 15 % at 60°
    (`GeodesicIndices.length_error`). Nothing special happens at a pole: a box
    that is wider than its circle of latitude takes the whole circle.

    The latitude and longitude dims of the `GridDomain` are found by name, as
    for `spatial.geometry.SphericalCap`, and every other dim is kept whole. The
    anchor is a ``(lat, lon)`` pair in degrees, as
    `spatial.sampler.GeodesicStride` gives, or the index dict of a cell.

    Args:
        size_km: Width of the box in km, north to south and west to east.

    Examples:
        A box over the date line:

        >>> import numpy as np
        >>> from geopatcher import spatial
        >>> from geopatcher.fields import GridDomain
        >>> lat, lon = np.arange(-59.5, 60.0), np.arange(-179.5, 180.0)
        >>> box = spatial.geometry.GeodesicBox(size_km=1000.0)
        >>> cells = box.neighborhood(GridDomain({"lat": lat, "lon": lon}), (0.0, 180.0))
        >>> cells.shape
        (8, 8)
        >>> [round(v, 1) for v in cells.bounds]
        [175.5, -4.5, 184.5, 4.5]
    """

    size_km: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.size_km) and self.size_km > 0):
            raise ValueError(f"size_km must be finite and > 0, got {self.size_km!r}")

    def neighborhood(self, domain: Any, anchor: Any) -> GeodesicIndices:
        if not isinstance(domain, GridDomain):
            raise NotImplementedError(
                f"spatial.geometry.GeodesicBox doesn't support {type(domain).__name__} "
                "domains; it needs a GridDomain with latitudes and longitudes."
            )
        lat_dim, lon_dim, lat, lon = lat_lon_of(domain, "GeodesicBox")
        if isinstance(anchor, dict):
            centre = float(lat[int(anchor[lat_dim])]), float(lon[int(anchor[lon_dim])])
        else:
            centre = float(anchor[0]), float(anchor[1])

        # --- the cells inside ---
        north = lat - centre[0]
        # the short way round, so that both sides of the date line are near
        east = (lon - centre[1] + 180.0) % 360.0 - 180.0
        width = _box_width(self.size_km, centre[0])
        rows = np.flatnonzero(
            np.abs(north) <= 0.5 * self.size_km / KM_PER_DEGREE + _EDGE_SLACK
        )
        cols = np.flatnonzero(np.abs(east) <= 0.5 * width + _EDGE_SLACK)
        if rows.size == 0 or cols.size == 0:
            raise ValueError(
                f"spatial.geometry.GeodesicBox of {self.size_km} km around "
                f"{centre} contains no grid cell."
            )
        gap = np.flatnonzero(
            (np.diff(cols) > 1) | (np.abs(np.diff(east[cols])) > 180.0)
        )
        if gap.size:
            # over the edge of the grid, or the whole circle: begin after the gap
            # or the far side of the circle, end before it
            cols = np.roll(cols, -(int(gap[0]) + 1))

        edge_km = {
            lat_dim: _edge_distance(north[rows], _spacing(lat)[rows]) * KM_PER_DEGREE,
            lon_dim: np.full(cols.size, np.inf)
            if width >= 360.0
            else _edge_distance(
                east[cols], _spacing(np.unwrap(lon, period=360.0))[cols]
            )
            * _km_per_degree_east(centre[0]),
        }
        box: dict[str, Any] = {
            lat_dim: slice(int(rows[0]), int(rows[-1]) + 1),
            lon_dim: cols if gap.size else slice(int(cols[0]), int(cols[-1]) + 1),
        }
        return GeodesicIndices(
            {d: box.get(d, slice(0, len(domain.coords[d]))) for d in domain.coords},
            centre=centre,
            size_km=float(self.size_km),
            lat=lat[rows],
            lon=centre[1] + east[cols],
            edge_km=edge_km,
        )

    def get_config(self) -> dict[str, Any]:
        return config_from_fields(self)


def lat_lon_of(
    domain: GridDomain, user: str
) -> tuple[str, str, np.ndarray, np.ndarray]:
    """The names and the values of the latitude and longitude dims.

    Args:
        domain: The grid.
        user: The class that asks, for the error of `_find_dim`.

    Returns:
        ``(lat_dim, lon_dim, lat, lon)``, the values in degrees as float64.
    """
    lat_dim = _find_dim(domain, ("lat", "latitude"), user)
    lon_dim = _find_dim(domain, ("lon", "longitude"), user)
    lat = np.asarray(domain.coords[lat_dim], dtype=float)
    lon = np.asarray(domain.coords[lon_dim], dtype=float)
    return lat_dim, lon_dim, lat, lon


def _km_per_degree_east(lat: float) -> float:
    """One degree of longitude at ``lat`` on the mean sphere, in km."""
    return float(parallel_degree_length(lat, earth=SPHERE)) / 1000.0


def _box_width(size_km: float, lat: float) -> float:
    """Width in degrees of ``size_km`` along the circle of ``lat``, 360 at most."""
    circle = 360.0 * _km_per_degree_east(lat)
    return 360.0 if size_km >= circle else 360.0 * size_km / circle


def _spacing(axis: np.ndarray) -> np.ndarray:
    """The width of each cell of an axis, 0 for a single cell."""
    return np.abs(np.gradient(axis)) if axis.size > 1 else np.zeros(1)


def _edge_distance(offset: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Distance of cell centres from the nearest outer face of their patch.

    Infinite on an axis of one cell, which has no neighbour and no known width.
    """
    if not width.any():
        return np.full(offset.shape, np.inf)
    low, high = (offset - 0.5 * width).min(), (offset + 0.5 * width).max()
    return np.minimum(offset - low, high - offset)


def _index_length(index: Any) -> int:
    """How many cells a slice with both ends, or an index array, selects."""
    if isinstance(index, slice):
        return int(index.stop) - int(index.start)
    return len(index)


def _find_dim(
    domain: GridDomain, names: tuple[str, ...], user: str = "SphericalCap"
) -> str:
    """The first of ``names`` that is a dim of ``domain``."""
    for name in names:
        if name in domain.coords:
            return name
    raise ValueError(
        f"spatial.geometry.{user} needs one of the dims {names} on the "
        "GridDomain; "
        f"got {tuple(domain.coords)}."
    )


def _shrink_axis(start: int, size: int, length: int) -> tuple[int, int]:
    """Clip ``[start, start + size)`` to ``[0, length)`` → ``(start, size)``."""
    lo = min(max(start, 0), length)
    hi = min(max(start + size, lo), length)
    return lo, hi - lo


def _haversine_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> np.ndarray:
    """Great-circle distance in km on the IUGG mean sphere (geophysix)."""
    return great_circle_distance(lon1, lat1, lon2, lat2) / 1000.0


@dataclass(eq=False)
class KNNGraph(Geometry):
    """Fixed-k nearest-neighbor neighborhood.

    Args:
        k: Number of neighbors to return per anchor (``>= 1``); capped at
            the number of features, so ``k > N`` returns all ``N``.
        metric: ``"euclidean"`` (planar; uses the domain's kdtree) or
            ``"haversine"`` (great-circle; requires lat/lon coords).

    An integer anchor (e.g. from `spatial.sampler.Random`) is the index of a point,
    or of a vector feature whose centroid is used.
    """

    k: int
    metric: str = "euclidean"

    def __post_init__(self) -> None:
        if int(self.k) != self.k or self.k < 1:
            raise ValueError(f"k must be an integer >= 1, got {self.k!r}")

    def neighborhood(self, domain: Any, anchor: Any) -> np.ndarray:
        if isinstance(domain, PointDomain):
            anchor_xy = _to_xy(domain, anchor)
            if self.metric == "euclidean":
                # scipy pads k > N with the sentinel index N; cap k instead.
                k = min(int(self.k), len(domain.coords))
                _, idx = domain.kdtree.query(anchor_xy, k=k)
                return np.atleast_1d(idx).astype(int)
            if self.metric == "haversine":
                lats = domain.coords[:, 1]
                lons = domain.coords[:, 0]
                d = _haversine_km(anchor_xy[1], anchor_xy[0], lats, lons)
                return np.argsort(d)[: self.k]
            raise ValueError(f"unknown metric: {self.metric!r}")
        if isinstance(domain, VectorDomain):
            anchor_geom = _to_shapely_point(anchor, domain)
            centroids = domain.geometry.centroid
            d = centroids.distance(anchor_geom).values
            return np.argsort(d)[: self.k]
        raise NotImplementedError(
            f"spatial.geometry.KNNGraph doesn't support {type(domain).__name__} "
            "domains."
        )

    def get_config(self) -> dict[str, Any]:
        return config_from_fields(self)


@dataclass(eq=False)
class RadiusGraph(Geometry):
    """All neighbors within a fixed radius — variable patch size.

    Args:
        radius: Radius in the domain's coordinate units.
        metric: ``"euclidean"`` for planar coords, ``"haversine"`` for
            lat/lon (radius then interpreted as km).
    """

    radius: float
    metric: str = "euclidean"

    def neighborhood(self, domain: Any, anchor: Any) -> Any:
        if isinstance(domain, PointDomain):
            anchor_xy = _to_xy(domain, anchor)
            if self.metric == "euclidean":
                idx = domain.kdtree.query_ball_point(anchor_xy, r=self.radius)
                return np.asarray(idx, dtype=int)
            if self.metric == "haversine":
                lats = domain.coords[:, 1]
                lons = domain.coords[:, 0]
                d = _haversine_km(anchor_xy[1], anchor_xy[0], lats, lons)
                return np.flatnonzero(d <= self.radius)
            raise ValueError(f"unknown metric: {self.metric!r}")
        if isinstance(domain, VectorDomain):
            anchor_geom = _to_shapely_point(anchor, domain)
            buf = anchor_geom.buffer(self.radius)
            tree = domain.sindex
            hits = tree.query(buf, predicate="intersects")
            return np.asarray(hits, dtype=int)
        raise NotImplementedError(
            f"spatial.geometry.RadiusGraph doesn't support {type(domain).__name__} "
            "domains."
        )

    def get_config(self) -> dict[str, Any]:
        return config_from_fields(self)


@dataclass(eq=False)
class PolygonIntersection(Geometry):
    """Patch = pixels (or features) lying inside a given polygon.

    On a `RasterDomain`, ``neighborhood`` returns a ``MaskedWindow``: the
    bounding `rasterio.windows.Window` of the polygon's footprint, rounded
    outward to whole pixels and clipped to the domain, + the boolean mask
    of the window's pixels whose centre lies inside the polygon. A polygon
    that does not overlap the raster at all raises ``ValueError``. On a
    `VectorDomain`, it returns the indices of geometries that intersect.

    Args:
        polygons: Sequence (typically a ``geopandas.GeoSeries``) of
            polygons. The ``anchor`` passed to ``neighborhood`` indexes
            into this sequence.

    Note:
        ``forbid_in_yaml = True`` — the polygons are runtime geometries
        with no faithful JSON form, so ``get_config()`` is a debug summary
        (``{"n_polygons": ...}``), not a rebuild recipe, and `PatchCache`
        refuses this geometry as a cache key (two polygon sets of equal
        length would otherwise share keys).
    """

    polygons: Any

    forbid_in_yaml: ClassVar[bool] = True

    def neighborhood(self, domain: Any, anchor: Any) -> Any:
        poly = self.polygons.iloc[int(anchor)]
        if _is_raster_domain(domain):
            return _polygon_masked_window(domain, poly, int(anchor))
        if isinstance(domain, VectorDomain):
            hits = domain.sindex.query(poly, predicate="intersects")
            return np.asarray(hits, dtype=int)
        raise NotImplementedError(
            "spatial.geometry.PolygonIntersection doesn't support "
            f"{type(domain).__name__} domains."
        )

    def get_config(self) -> dict[str, Any]:
        return {"n_polygons": len(self.polygons)}


@dataclass(eq=False)
class _MaskedWindow:
    """A bounding window + an interior boolean mask.

    Returned by `spatial.geometry.PolygonIntersection.neighborhood` on `RasterDomain`
    (a rasterio `Window`) and by `spatial.geometry.SphericalCap.neighborhood` on a
    `GridDomain` (a ``{dim: slice}`` dict). ``Field.select`` reads the
    rectangular window. The wrapper stays on `Patch.indices`, where every
    dense aggregation reads the mask (via ``_resolve_indices``) and skips
    the cells outside it; the mask also becomes the `Patch.weights`.
    """

    window: Any
    mask: np.ndarray


def _polygon_masked_window(domain: Any, poly: Any, anchor: int) -> _MaskedWindow:
    """Pixel-aligned bounding window + interior mask of ``poly`` on a raster.

    ``from_bounds`` yields a fractional window for any polygon whose bounds
    are not on pixel edges, which raster readers cannot slice. The window is
    therefore rounded *outward* to whole pixels and clipped to the domain
    (pixels outside the raster do not exist, and the chip must fit the merge
    accumulator). The mask is rasterised on that exact window's grid, so
    ``mask[i, j]`` is True iff the centre of raster pixel
    ``(row_off + i, col_off + j)`` lies inside ``poly``.
    """
    from geoarray import PixelWindow
    from rasterio import features
    from rasterio.windows import Window

    grid = raster_grid(domain)
    assert grid is not None  # dispatched on a raster domain
    height, width = grid.shape
    # Grid.window rounds the polygon's bounds outward to whole pixels.
    rounded = grid.window(poly.bounds)
    clipped = rounded.intersection(
        PixelWindow(col_off=0, row_off=0, width=width, height=height)
    )
    if clipped is None:
        raise ValueError(
            f"spatial.geometry.PolygonIntersection: polygon {anchor} (bounds "
            f"{poly.bounds}) "
            "does not overlap the raster domain."
        )
    window = Window(
        col_off=int(clipped.col_off),
        row_off=int(clipped.row_off),
        width=int(clipped.width),
        height=int(clipped.height),
    )
    mask = features.geometry_mask(
        [poly],
        out_shape=(window.height, window.width),
        transform=grid.crop(clipped).affine,
        invert=True,
    )
    return _MaskedWindow(window=window, mask=mask)


def _to_xy(domain: PointDomain, anchor: Any) -> np.ndarray:
    """Coerce an anchor into an ``(x, y)`` pair on a `PointDomain`."""
    if isinstance(anchor, int | np.integer):
        return domain.coords[int(anchor)]
    return np.asarray(anchor, dtype=float)


def _to_shapely_point(anchor: Any, domain: VectorDomain) -> Any:
    """Coerce an anchor into a `shapely.Point`.

    An integer anchor (what `spatial.sampler.Random` yields on a `VectorDomain`) is
    a feature index and maps to that feature's centroid.
    """
    import shapely

    if isinstance(anchor, int | np.integer):
        return domain.geometry.iloc[int(anchor)].centroid
    if hasattr(anchor, "x") and hasattr(anchor, "y"):
        return anchor
    return shapely.Point(*anchor)
