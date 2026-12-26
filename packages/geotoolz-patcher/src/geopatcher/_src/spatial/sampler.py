"""`spatial.sampler.Sampler` — where in the field to place anchors.

A `spatial.sampler.Sampler` yields anchors; the `spatial.geometry.Geometry` then turns
each anchor into backend-specific indices. Eight samplers cover the common cases:

- `spatial.sampler.RegularStride` — the canonical lattice (sliding-window inference).
- `spatial.sampler.GeodesicStride` — boxes in km over the sphere, with a strip in km
  between neighbours.
- `spatial.sampler.JitteredStride` — regular grid with per-anchor uniform jitter.
- `spatial.sampler.Random` — N uniformly-random anchors (training-time augmentation).
- `spatial.sampler.PoissonDisk` — well-spaced random anchors (Bridson on rasters,
  greedy random-order thinning on point clouds).
- `spatial.sampler.Explicit` — caller-supplied anchors (event-triggered, station list,
  …).
- `spatial.sampler.ExplicitCoords` — caller-supplied world coordinates, optionally in a
  foreign CRS, with a chip centred on each (event / plume catalogues, …).
- `spatial.sampler.AlongTrack` — anchors along an ordered track, optionally resampled
  to a fixed along-track spacing (altimetry ground tracks, flight lines, …).

Coordinate-consuming samplers (`spatial.sampler.AlongTrack`,
`spatial.sampler.ExplicitCoords`)
accept a ``crs=`` for anchors expressed in a CRS other than the domain's —
the coordinates are reprojected to the domain CRS before the pixel mapping.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache, partial
from itertools import pairwise
from typing import Any, ClassVar, Literal

import numpy as np

from geopatcher._src._serialize import config_from_fields
from geopatcher._src.carrier import raster_grid
from geopatcher._src.domains import GridDomain, PointDomain, VectorDomain
from geopatcher._src.exceptions import IncompleteScanConfiguration
from geopatcher._src.spatial.geometry import (
    KM_PER_DEGREE,
    GeodesicBox,
    Geometry as SpatialGeometry,
    _box_width,
    _is_raster_domain,
    _km_per_degree_east,
    _spacing,
    lat_lon_of,
)
from geopatcher._src.spatial.strip import (
    Strip,
    check_strip,
    forbid_config,
    strip_config,
    strip_km,
)


class Sampler:
    """Base for anchor-placement strategies.

    Subclasses implement `anchors(domain, geometry) -> Iterable[Anchor]`.
    The geometry is passed so size-dependent samplers (`spatial.sampler.RegularStride`,
    `spatial.sampler.JitteredStride`) can compute valid anchor ranges.
    """

    forbid_in_yaml: ClassVar[bool] = False

    def anchors(self, domain: Any, geometry: SpatialGeometry) -> Iterable[Any]:
        raise NotImplementedError

    def get_config(self) -> dict[str, Any]:
        return {}


@dataclass(eq=False)
class RegularStride(Sampler):
    """Regular lattice — step along each axis.

    On a raster, ``step`` is in pixels; the anchors are upper-left
    corners. On a grid, ``step`` is per declared dim in coord order.

    Args:
        step: Stride. A scalar broadcasts; a sequence is per-axis.
        check_full_scan: If ``True``, raise `IncompleteScanConfiguration`
            at anchor time when ``boundary="drop"`` would silently lose
            cells on any axis — ``(domain_len - patch_size) % step != 0``
            (a partial tile at the trailing edge) or a patch larger than
            the domain. Only checked under ``"drop"``: the other boundary
            modes cover the trailing edge themselves. Off by default;
            opt in for xrpatcher-style strict-tiling workloads. The
            temporal counterpart is `exact_quotient` in `temporal/stencils.py`.

    Anchor placement per axis of length ``L``, patch ``P``, step ``S``:

    - ``"drop"``: ``0, S, 2S, …`` while the patch fits (``≤ L - P``);
      none at all when ``P > L``.
    - any other mode: ``0, S, 2S, …`` up to and including the first
      anchor whose patch reaches the edge (``stop = max(L - P, 0) + S``),
      so the trailing strip is covered without a redundant extra row.
    """

    step: int | tuple[int, ...]
    check_full_scan: bool = False

    def __post_init__(self) -> None:
        _validate_step(self.step)

    def anchors(self, domain: Any, geometry: SpatialGeometry) -> Iterator[Any]:
        boundary = getattr(geometry, "boundary", "drop")
        if self.check_full_scan and boundary == "drop":
            self._assert_full_scan(domain, geometry)
        if _is_raster_domain(domain):
            h, w = int(domain.shape[-2]), int(domain.shape[-1])
            sh, sw = self._broadcast(2)
            size = getattr(geometry, "size", (1, 1))
            ph, pw = int(size[-2]), int(size[-1])
            if _drop_oversize(type(self).__name__, boundary, (h, w), (ph, pw)):
                return
            for r in _lattice(h, ph, sh, boundary):
                for c in _lattice(w, pw, sw, boundary):
                    yield (r, c)
            return
        if isinstance(domain, GridDomain):
            dims = list(domain.coords)
            steps = self._broadcast(len(dims))
            size = _grid_size(domain, geometry)
            lens = [len(domain.coords[d]) for d in dims]
            if _drop_oversize(type(self).__name__, boundary, lens, size):
                return
            ranges = [
                _lattice(L, int(p), int(s), boundary)
                for L, p, s in zip(lens, size, steps, strict=True)
            ]
            for idxs in _ndrange(ranges):
                yield dict(zip(dims, idxs, strict=True))
            return
        raise NotImplementedError(
            f"spatial.sampler.RegularStride doesn't support {type(domain).__name__} "
            "domains."
        )

    def _assert_full_scan(self, domain: Any, geometry: SpatialGeometry) -> None:
        """Raise `IncompleteScanConfiguration` if any axis would drop a tile."""
        if _is_raster_domain(domain):
            lens = (int(domain.shape[-2]), int(domain.shape[-1]))
            sizes = tuple(int(s) for s in getattr(geometry, "size", (1, 1)))
            steps = self._broadcast(2)
            axes = ("row", "col")
        elif isinstance(domain, GridDomain):
            dims = list(domain.coords)
            lens = tuple(len(domain.coords[d]) for d in dims)
            sizes = _grid_size(domain, geometry)
            steps = self._broadcast(len(dims))
            axes = tuple(dims)
        else:
            # Domains without a dense axis structure (Point/Vector) — the
            # check doesn't apply; defer to the per-domain anchor logic.
            return
        for axis, length, size, step in zip(axes, lens, sizes, steps, strict=True):
            if size > length:
                raise IncompleteScanConfiguration(
                    f"Incomplete scan on axis {axis!r}: patch size {size} "
                    f"exceeds the axis length {length}, so boundary='drop' "
                    "places no anchor. Use a smaller size, or "
                    "boundary='pad' / 'reflect' / 'shrink'."
                )
            remainder = (length - size) % step
            if remainder != 0:
                raise IncompleteScanConfiguration(
                    f"Incomplete scan on axis {axis!r}: "
                    f"(length - size) % step = ({length} - {size}) % {step} "
                    f"= {remainder} ≠ 0. Adjust size/step or set "
                    "check_full_scan=False to allow the trailing partial tile."
                )

    def _broadcast(self, n: int) -> tuple[int, ...]:
        if isinstance(self.step, int):
            return tuple([self.step] * n)
        return tuple(int(s) for s in self.step)

    def get_config(self) -> dict[str, Any]:
        return config_from_fields(self)


@dataclass(eq=False)
class GeodesicStride(Sampler):
    """Boxes of `spatial.geometry.GeodesicBox` that cover the grid, row by row.

    Every row of boxes has one latitude, and as many boxes as go round it. Two
    neighbours, in a row or between rows, share at least the strip that
    ``overlap_km`` asks for at both of them. Where the strip is the same all
    along, the boxes are evenly spaced. Where it varies, each box is as far from
    the last as the strip allows, and the last gap is smaller.

    A strip that varies along a row counts with its largest value for the
    distance between rows. East to west it is measured at the latitude of the
    centre: the boxes of a row share the same degrees everywhere, which are fewer
    km at the edge towards the pole (`GeodesicIndices.length_error`).

    The anchors are ``(lat, lon)`` of the centres in degrees, with the longitude
    in [-180, 180). They are plain numbers, so a
    `geopatcher.observe.PatchJournal` keeps them.

    Args:
        overlap_km: Width of the strip in km, or a function ``(lat, lon) -> km``
            of two numbers in degrees. Give the same to
            `spatial.window.LinearEdge`. It must be less than the size of the
            box, so cap one that grows without end, as eight deformation radii
            do towards the equator.
        sea: Where the grid has sea, ``(lat, lon)``, boolean: a box without any
            is left out. ``None`` keeps every box.

    Raises:
        TypeError: The geometry is not a `spatial.geometry.GeodesicBox`.
        ValueError: The strip is as wide as the box somewhere, or ``sea`` has
            another shape than the grid.

    Note:
        With a function or a ``sea`` the instance is ``forbid_in_yaml``:
        ``get_config()`` is then a summary, and `from_config` refuses it.

    Examples:
        >>> import numpy as np
        >>> from geopatcher import spatial
        >>> from geopatcher.fields import GridDomain
        >>> lat, lon = np.arange(-59.5, 60.0), np.arange(-179.5, 180.0)
        >>> domain = GridDomain({"lat": lat, "lon": lon})
        >>> box = spatial.geometry.GeodesicBox(size_km=1100.0)
        >>> stride = spatial.sampler.GeodesicStride(overlap_km=280.0)
        >>> len(list(stride.anchors(domain, box)))
        656
    """

    overlap_km: Strip
    sea: Any | None = None

    def __post_init__(self) -> None:
        check_strip(self, "overlap_km")
        if isinstance(self.sea, str):
            raise TypeError(
                f"GeodesicStride.sea must be an array, got {self.sea!r} — a config "
                "that holds its summary cannot be rebuilt; construct it in code."
            )
        if self.sea is not None:
            forbid_config(self)

    def anchors(self, domain: Any, geometry: SpatialGeometry) -> Iterator[Any]:
        if not isinstance(geometry, GeodesicBox):
            raise TypeError(
                "spatial.sampler.GeodesicStride places the boxes of a "
                f"spatial.geometry.GeodesicBox, not of {type(geometry).__name__}."
            )
        if not isinstance(domain, GridDomain):
            raise NotImplementedError(
                "spatial.sampler.GeodesicStride doesn't support "
                f"{type(domain).__name__} domains."
            )
        lat_dim, lon_dim, lat, lon = lat_lon_of(domain, "GeodesicStride")
        sea = None if self.sea is None else np.asarray(self.sea, dtype=bool)
        if sea is not None and sea.shape != (lat.size, lon.size):
            raise ValueError(
                f"sea must be on the (lat, lon) = {(lat.size, lon.size)} of the "
                f"grid, got {sea.shape}."
            )
        size = float(geometry.size_km)
        half_lat = 0.5 * _spacing(lat).max()
        south, north = max(lat.min() - half_lat, -90.0), min(lat.max() + half_lat, 90.0)
        west, span = _longitude_span(lon)
        # enough to see how the strip changes along a row
        along = west + np.arange(0.0, span, 0.25 * size / KM_PER_DEGREE)

        def widest(centre: float) -> float:
            if not callable(self.overlap_km):
                return self._strip(centre, west, size)
            return max(self._strip(centre, float(x), size) for x in along)

        for centre_lat in _cover(south, north, size, KM_PER_DEGREE, widest):
            strip = partial(self._strip, centre_lat, size=size)
            scale = _km_per_degree_east(centre_lat)
            if _box_width(size, centre_lat) >= 360.0:
                row = [west + 0.5 * span]
            else:
                row = _cover(
                    west, west + span, size, scale, strip, circle=span == 360.0
                )
            for centre_lon in row:
                anchor = (centre_lat, (centre_lon + 180.0) % 360.0 - 180.0)
                if sea is not None:
                    cells = geometry.neighborhood(domain, anchor)
                    if not sea[cells[lat_dim]][:, cells[lon_dim]].any():
                        continue
                yield anchor

    def _strip(self, lat: float, lon: float, size: float) -> float:
        """The strip at one place, once it is known to be less than the box."""
        width = strip_km(self.overlap_km, lat, (lon + 180.0) % 360.0 - 180.0)
        if width >= size:
            raise ValueError(
                f"overlap_km must be less than size_km={size}, got {width} at "
                f"({lat}, {lon})."
            )
        return width

    def get_config(self) -> dict[str, Any]:
        sea = None if self.sea is None else f"array{np.shape(self.sea)}"
        return {"overlap_km": strip_config(self.overlap_km), "sea": sea}


def _longitude_span(lon: np.ndarray) -> tuple[float, float]:
    """The western edge of a grid and how far east it reaches, in degrees.

    The widest gap between longitudes on the circle is outside the grid, so one
    that crosses the date line, or from 360° to 0°, is one piece. It goes round
    the Earth, a span of 360, where no gap is wider than twice the others.
    """
    around = np.unique(lon % 360.0)
    if around.size == 1:
        return float(lon[0]), 0.0
    gaps = np.diff(around, append=around[0] + 360.0)
    widest = int(np.argmax(gaps))
    # without the widest, or two columns would look like the whole circle
    cell = float(np.median(np.delete(gaps, widest)))
    if gaps[widest] <= 2.0 * cell:
        return float(around[0]) - 0.5 * cell, 360.0
    first = float(around[(widest + 1) % around.size])
    return first - 0.5 * cell, 360.0 - float(gaps[widest]) + cell


def _cover(
    low: float,
    high: float,
    size: float,
    scale: float,
    strip: Callable[[float], float],
    *,
    circle: bool = False,
) -> list[float]:
    """Centres of boxes that cover an axis and share the strip with the next.

    Args:
        low: One end of the axis in degrees.
        high: The other.
        size: Width of a box in km.
        scale: Length of a degree in km.
        strip: The strip at a place of the axis, in km, less than ``size``.
        circle: Whether ``high`` is the same place as ``low``.

    Returns:
        The centres in degrees. Those of two neighbours are at most
        ``size - max(strip)`` apart, with the strips of the two.
    """
    low, high = float(low), float(high)
    first = low + 0.5 * size / scale
    last = first + (high - low) if circle else high - 0.5 * size / scale
    if last <= first:
        return [0.5 * (low + high)]

    def allowed(one: float, other: float) -> float:
        return (size - max(strip(one), strip(other))) / scale + 1e-9

    centres = [first]
    while last - centres[-1] > allowed(centres[-1], last):
        here = centres[-1]
        step = (size - strip(here)) / scale
        if here + step >= last:
            step = 0.5 * (last - here)
        # the strip there may ask for less; each turn is a shorter step
        while step > allowed(here, here + step):
            step = allowed(here, here + step) - 1e-9
        centres.append(here + step)
    centres.append(last)

    even = np.linspace(first, last, len(centres)).tolist()
    if all(b - a <= allowed(a, b) for a, b in pairwise(even)):
        centres = even
    return centres[:-1] if circle else centres


@dataclass(eq=False)
class JitteredStride(Sampler):
    """`spatial.sampler.RegularStride` + per-anchor uniform jitter (training
    augmentation).

    Each offset is ``floor(u · step)`` with ``u ~ U(-jitter, jitter)``, so
    with ``jitter=0.5`` and ``step=16`` the offsets are uniform over the 16
    integers ``-8 … 7`` (truncating toward zero would pile ~2/16 of the
    mass on ``0`` and never reach ``±8``). Jittered anchors are clamped to
    ``[0, L - P]``.

    Args:
        step: As for `spatial.sampler.RegularStride`.
        jitter: Maximum jitter in step-units (0.0 = no jitter, 0.5 = ± half
            a step). Must be finite and non-negative.
        seed: Integer seed for reproducible draws. When set, two
            samplers with the same configuration return bit-identical
            anchors across calls and across instances (the contract
            tested in ``tests/test_determinism.py`` for issue jejjohnson/geopatcher#18).
            ``None`` (the default) re-seeds from OS entropy on every
            call — anchors will differ between calls.
    """

    step: int | tuple[int, ...]
    jitter: float = 0.5
    seed: int | None = None

    def __post_init__(self) -> None:
        _validate_step(self.step)
        if not (np.isfinite(self.jitter) and self.jitter >= 0):
            raise ValueError(f"jitter must be finite and >= 0, got {self.jitter!r}")

    def anchors(self, domain: Any, geometry: SpatialGeometry) -> Iterator[Any]:
        rng = np.random.default_rng(self.seed)
        base = RegularStride(step=self.step)
        if _is_raster_domain(domain):
            sh, sw = base._broadcast(2)
            h, w = int(domain.shape[-2]), int(domain.shape[-1])
            size = getattr(geometry, "size", (1, 1))
            ph, pw = int(size[-2]), int(size[-1])
            # Clamp jittered anchors to [0, L - P]: the patch fits, or —
            # when it is larger than the domain under a non-drop mode —
            # sits at the origin and the boundary policy handles the
            # overflow. (Under "drop" an oversize patch places nothing.)
            rmax, cmax = max(h - ph, 0), max(w - pw, 0)
            for r, c in base.anchors(domain, geometry):
                dr = _jitter_offset(rng, self.jitter, sh)
                dc = _jitter_offset(rng, self.jitter, sw)
                yield (min(rmax, max(0, r + dr)), min(cmax, max(0, c + dc)))
            return
        if isinstance(domain, GridDomain):
            dims = list(domain.coords)
            steps = base._broadcast(len(dims))
            size = _grid_size(domain, geometry)
            lens = [len(domain.coords[d]) for d in dims]
            maxes = {
                d: max(L - int(p), 0) for d, L, p in zip(dims, lens, size, strict=True)
            }
            for anchor in base.anchors(domain, geometry):
                out: dict[str, int] = {}
                for d, s in zip(dims, steps, strict=True):
                    dj = _jitter_offset(rng, self.jitter, s)
                    out[d] = min(maxes[d], max(0, int(anchor[d]) + dj))
                yield out
            return
        raise NotImplementedError(
            f"spatial.sampler.JitteredStride doesn't support {type(domain).__name__} "
            "domains."
        )

    def get_config(self) -> dict[str, Any]:
        return config_from_fields(self)


@dataclass(eq=False)
class Random(Sampler):
    """N uniformly-random anchors over the domain's placement space.

    On a `PointDomain` / `VectorDomain` the anchors are feature indices;
    the graph geometries resolve them to the point / the feature's
    centroid.

    Args:
        n_samples: Number of anchors to draw (``>= 0``).
        seed: Integer seed for reproducible draws. When set, two
            samplers with the same configuration return bit-identical
            anchors across calls and across instances (the contract
            tested in ``tests/test_determinism.py`` for issue jejjohnson/geopatcher#18).
            ``None`` (the default) re-seeds from OS entropy on every
            call — anchors will differ between calls.
    """

    n_samples: int
    seed: int | None = None

    def __post_init__(self) -> None:
        if int(self.n_samples) != self.n_samples or self.n_samples < 0:
            raise ValueError(
                f"n_samples must be a non-negative integer, got {self.n_samples!r}"
            )

    def anchors(self, domain: Any, geometry: SpatialGeometry) -> Iterator[Any]:
        rng = np.random.default_rng(self.seed)
        boundary = getattr(geometry, "boundary", "drop")
        if _is_raster_domain(domain):
            h, w = int(domain.shape[-2]), int(domain.shape[-1])
            size = getattr(geometry, "size", (1, 1))
            ph, pw = int(size[-2]), int(size[-1])
            # Draw from [0, L - P] so every patch fits; an anchor past
            # L - P would only add padding. A patch larger than the
            # domain sits at the origin (non-drop) or places nothing.
            if _drop_oversize(type(self).__name__, boundary, (h, w), (ph, pw)):
                return
            rhi, chi = max(h - ph, 0) + 1, max(w - pw, 0) + 1
            rs = rng.integers(0, rhi, size=self.n_samples)
            cs = rng.integers(0, chi, size=self.n_samples)
            for r, c in zip(rs, cs, strict=True):
                yield (int(r), int(c))
            return
        if isinstance(domain, GridDomain):
            dims = list(domain.coords)
            size = _grid_size(domain, geometry)
            lens = [len(domain.coords[d]) for d in dims]
            if _drop_oversize(type(self).__name__, boundary, lens, size):
                return
            for _ in range(self.n_samples):
                yield {
                    d: int(rng.integers(0, max(L - int(p), 0) + 1))
                    for d, L, p in zip(dims, lens, size, strict=True)
                }
            return
        if isinstance(domain, PointDomain | VectorDomain):
            n = (
                len(domain.coords)
                if isinstance(domain, PointDomain)
                else len(domain.geometry)
            )
            idx = rng.integers(0, n, size=self.n_samples)
            for i in idx:
                yield int(i)
            return
        raise NotImplementedError(
            f"spatial.sampler.Random doesn't support {type(domain).__name__} domains."
        )

    def get_config(self) -> dict[str, Any]:
        return config_from_fields(self)


@dataclass(eq=False)
class PoissonDisk(Sampler):
    """Well-spaced random anchors (raster + point).

    Anchors are returned in arbitrary order; no two anchors are closer
    than ``min_dist`` in pixel (raster) or coord (point) units — exactly,
    between the integer anchors actually yielded.

    - Raster: Bridson's algorithm on the integer pixel lattice — each
      annulus candidate is snapped to its pixel *before* the distance
      test, so the guarantee holds for the yielded integer anchors.
    - `PointDomain`: greedy random-order thinning (dart throwing) of the
      existing points — a maximal subset with pairwise distance
      ``>= min_dist`` — in ``O(N)`` expected time via a background grid.
      ``max_tries`` does not apply: every point is tried exactly once.

    Args:
        min_dist: Minimum allowed separation between anchors (``> 0``).
        max_tries: Bridson parameter — attempts per active anchor
            (raster only, ``>= 1``).
        seed: Optional integer seed.
    """

    min_dist: float
    max_tries: int = 30
    seed: int | None = None

    def __post_init__(self) -> None:
        if not (np.isfinite(self.min_dist) and self.min_dist > 0):
            raise ValueError(f"min_dist must be finite and > 0, got {self.min_dist!r}")
        if int(self.max_tries) != self.max_tries or self.max_tries < 1:
            raise ValueError(
                f"max_tries must be an integer >= 1, got {self.max_tries!r}"
            )

    def anchors(self, domain: Any, geometry: SpatialGeometry) -> Iterator[Any]:
        rng = np.random.default_rng(self.seed)
        boundary = getattr(geometry, "boundary", "drop")
        if _is_raster_domain(domain):
            h, w = int(domain.shape[-2]), int(domain.shape[-1])
            size = getattr(geometry, "size", (1, 1))
            ph, pw = int(size[-2]), int(size[-1])
            # See spatial.sampler.Random — anchors are drawn from [0, L - P].
            if _drop_oversize(type(self).__name__, boundary, (h, w), (ph, pw)):
                return
            region = (max(h - ph, 0) + 1, max(w - pw, 0) + 1)
            yield from _bridson_2d(region, self.min_dist, self.max_tries, rng)
            return
        if isinstance(domain, PointDomain):
            yield from _poisson_subset(domain.coords, self.min_dist, rng)
            return
        raise NotImplementedError(
            f"spatial.sampler.PoissonDisk doesn't support {type(domain).__name__} "
            "domains."
        )

    def get_config(self) -> dict[str, Any]:
        return config_from_fields(self)


@dataclass(eq=False)
class Explicit(Sampler):
    """Caller-supplied anchors — the universal escape hatch.

    Args:
        anchors_: Sequence of anchors. Type must match what the
            `spatial.geometry.Geometry` expects on the target domain. Accepts any
            iterable at construction time; materialised to a list in
            ``__post_init__`` so ``anchors()`` and ``get_config()`` can
            both walk it independently (the previous Iterable typing
            meant ``get_config()`` consumed one-shot iterators and
            silently left ``anchors()`` empty afterwards).

    Note:
        ``forbid_in_yaml = True`` — anchors are backend-native objects
        (pixel tuples, point indices, shapely geometries, …) with no
        faithful JSON form, so ``get_config()`` is a debug summary
        (``{"n_anchors": ...}``), not a rebuild recipe.
    """

    anchors_: Iterable[Any] = field(default_factory=list)

    forbid_in_yaml: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if not isinstance(self.anchors_, list):
            self.anchors_ = list(self.anchors_)

    def anchors(self, domain: Any, geometry: SpatialGeometry) -> Iterator[Any]:
        yield from self.anchors_

    def get_config(self) -> dict[str, Any]:
        return {"n_anchors": len(self.anchors_)}


@dataclass(eq=False)
class AlongTrack(Sampler):
    """Anchors along an ordered track, optionally resampled to fixed spacing.

    The track is an ordered polyline of ``(x, y)`` coordinates in the
    domain's CRS (an altimetry ground track, a flight line, a ship
    transect, …). With ``spacing`` set, the track is resampled to points
    at a fixed along-track distance (linear interpolation along the
    cumulative Euclidean arc length, in coordinate units), always ending
    on the final vertex — the last interval is shorter when the track
    length is not a multiple of ``spacing``; with ``spacing=None`` the
    original vertices are used as-is.

    On a raster domain, each track point maps through the inverse affine
    to a pixel and the yielded anchor is the upper-left corner that
    **centres** the geometry's patch on that pixel; track points falling
    outside the raster are skipped, and (under the default ``"drop"``
    boundary) anchors are clamped so the patch stays in-domain. On a
    `PointDomain`, the ``(x, y)`` coordinates themselves are yielded —
    ready for `spatial.geometry.KNNGraph` / `spatial.geometry.RadiusGraph`
    neighborhoods.

    Args:
        track: Ordered ``(N, 2)`` array of ``(x, y)`` coordinates. Also
            accepts a `geopandas.GeoDataFrame` / `GeoSeries` of points
            or a `shapely.LineString` — anything exposing ``.geometry``,
            ``.x`` / ``.y``, or ``.coords``.
        spacing: Along-track resampling distance in coordinate units, or
            ``None`` to anchor at the original vertices. Requires at
            least two distinct vertices when set.
        crs: CRS the ``track`` coordinates are expressed in. When set and
            different from ``domain.crs``, the track is reprojected to the
            domain CRS before anchoring; the ``spacing`` resample then runs
            in domain-CRS units. ``None`` (default) assumes the track is
            already in the domain's CRS (bit-identical to the old path).
        polar_guard: Behaviour when a *geographic* ``crs`` places points
            beyond ±80° latitude or a track straddles the ±180°
            antimeridian — reprojection is unreliable there. ``"warn"``
            (default) emits a `RuntimeWarning`, ``"raise"`` errors,
            ``"ignore"`` is silent.
    """

    track: Any
    spacing: float | None = None
    crs: Any | None = None
    polar_guard: Literal["warn", "raise", "ignore"] = "warn"

    def __post_init__(self) -> None:
        self.track = _track_coords(self.track)
        if self.spacing is not None and not (
            np.isfinite(self.spacing) and self.spacing > 0
        ):
            raise ValueError(f"spacing must be positive, got {self.spacing}")
        _validate_polar_guard(self.polar_guard)

    def anchors(self, domain: Any, geometry: SpatialGeometry) -> Iterator[Any]:
        track = self.track
        if self.crs is not None:
            track = _to_domain_crs(
                track, self.crs, _domain_crs(domain), self.polar_guard, ordered=True
            )
        points = self._resampled(track)
        if _is_raster_domain(domain):
            yield from _raster_center_anchors(points, domain, geometry)
            return
        if isinstance(domain, PointDomain):
            for x, y in points:
                yield (float(x), float(y))
            return
        raise NotImplementedError(
            f"spatial.sampler.AlongTrack doesn't support {type(domain).__name__} "
            "domains."
        )

    def _resampled(self, track: np.ndarray | None = None) -> np.ndarray:
        """Return track vertices, resampled to `spacing` when it is set."""
        pts = np.asarray(self.track if track is None else track, dtype=float)
        if self.spacing is None:
            return pts
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        keep = seg > 0
        # Collapse zero-length segments so the arc-length axis is
        # strictly increasing for np.interp.
        pts = np.concatenate([pts[:1], pts[1:][keep]])
        if len(pts) < 2:
            raise ValueError(
                "spatial.sampler.AlongTrack with spacing needs at least two distinct "
                "track vertices."
            )
        dist = np.concatenate([[0.0], np.cumsum(seg[keep])])
        total = float(dist[-1])
        n_steps = int(np.floor(total / self.spacing + 1e-9))
        s = np.arange(n_steps + 1, dtype=float) * self.spacing
        if total - s[-1] > 1e-9 * max(total, 1.0):
            # Keep the final vertex: the track's end is a real anchor.
            s = np.append(s, total)
        return np.column_stack(
            [np.interp(s, dist, pts[:, 0]), np.interp(s, dist, pts[:, 1])]
        )

    def get_config(self) -> dict[str, Any]:
        return {
            **config_from_fields(self, exclude=("crs",)),
            "crs": None if self.crs is None else str(self.crs),
        }


@dataclass(eq=False)
class ExplicitCoords(Sampler):
    """Caller-supplied world coordinates, one centred chip per coordinate.

    The coordinate analogue of `spatial.sampler.Explicit` (which passes
    backend-native anchors through untouched): each ``(x, y)`` is a world
    coordinate, optionally in a foreign ``crs``, and the yielded anchor is
    the upper-left corner that **centres** the geometry's patch on the
    pixel that coordinate lands in — the same geo→pixel→centred-UL contract
    as `spatial.sampler.AlongTrack`. Coordinates outside the raster are skipped.
    On a `PointDomain`, the (reprojected) ``(x, y)`` is yielded directly.
    The coordinates are an unordered catalogue, so the antimeridian guard
    (which looks for consecutive steps across ±180°) does not apply.

    Args:
        coords: Ordered ``(N, 2)`` array of ``(x, y)`` world coordinates,
            or any track-like object (`GeoDataFrame` / `GeoSeries` /
            `LineString`) `spatial.sampler.AlongTrack` accepts.
        crs: CRS the coordinates are in. When set and different from
            ``domain.crs`` they are reprojected to the domain CRS before
            the pixel mapping. ``None`` (default) assumes the domain's CRS.
        polar_guard: Same geographic-edge guard as `spatial.sampler.AlongTrack`.

    Centring convention: the coordinate's pixel lands at chip index
    ``(size_h // 2, size_w // 2)``, for odd and even sizes alike.
    `georeader.read.read_from_center_coords` instead rounds the continuous
    upper-left corner (``round(px - size / 2)``, banker's rounding), so
    for an even size it can place the chip one pixel up/left of this
    one, depending on where in the pixel the coordinate falls.
    """

    coords: Any
    crs: Any | None = None
    polar_guard: Literal["warn", "raise", "ignore"] = "warn"

    def __post_init__(self) -> None:
        self.coords = _track_coords(self.coords)
        _validate_polar_guard(self.polar_guard)

    def anchors(self, domain: Any, geometry: SpatialGeometry) -> Iterator[Any]:
        points = self.coords
        if self.crs is not None:
            points = _to_domain_crs(
                points, self.crs, _domain_crs(domain), self.polar_guard, ordered=False
            )
        if _is_raster_domain(domain):
            yield from _raster_center_anchors(points, domain, geometry)
            return
        if isinstance(domain, PointDomain):
            for x, y in points:
                yield (float(x), float(y))
            return
        raise NotImplementedError(
            f"spatial.sampler.ExplicitCoords doesn't support {type(domain).__name__} "
            "domains."
        )

    def get_config(self) -> dict[str, Any]:
        return {
            **config_from_fields(self, exclude=("crs",)),
            "crs": None if self.crs is None else str(self.crs),
        }


def _raster_center_anchors(
    points: Any, domain: Any, geometry: SpatialGeometry
) -> Iterator[tuple[int, int]]:
    """Map world coords to centred upper-left anchors on a raster domain.

    Shared by `spatial.sampler.AlongTrack` and `spatial.sampler.ExplicitCoords`: each
    point
    goes through the inverse affine to the pixel containing it
    (``floor``), and the yielded anchor is that pixel minus
    ``(size_h // 2, size_w // 2)`` — so the pixel sits at that chip index
    for odd and even sizes alike. Points outside the raster are skipped.
    Only the default ``"drop"`` boundary clamps anchors to keep the patch
    fully in-domain (and places none when the patch is larger than the
    domain); the other modes preserve the raw
    (possibly negative / overflowing) anchor so ``"pad"`` reads context
    past the edge, ``"shrink"`` clips the window, and ``"raise"`` can
    detect the overflow instead of silently shifting the patch inward.
    """
    h, w = int(domain.shape[-2]), int(domain.shape[-1])
    size = getattr(geometry, "size", (1, 1))
    ph, pw = int(size[-2]), int(size[-1])
    boundary = getattr(geometry, "boundary", "drop")
    if _drop_oversize("centred-anchor sampler", boundary, (h, w), (ph, pw)):
        return
    grid = raster_grid(domain)
    assert grid is not None  # callers dispatch on a raster domain
    inv = ~grid.affine
    for x, y in points:
        col_f, row_f = inv * (float(x), float(y))
        r, c = int(np.floor(row_f)), int(np.floor(col_f))
        if not (0 <= r < h and 0 <= c < w):
            continue
        ar, ac = r - ph // 2, c - pw // 2
        if boundary == "drop":
            ar = min(h - ph, max(0, ar))
            ac = min(w - pw, max(0, ac))
        yield (ar, ac)


def _validate_polar_guard(policy: str) -> None:
    if policy not in ("warn", "raise", "ignore"):
        raise ValueError(
            f"invalid polar_guard {policy!r}; expected 'warn', 'raise', or 'ignore'."
        )


def _domain_crs(domain: Any) -> Any:
    grid = raster_grid(domain)
    crs = grid.crs if grid is not None else getattr(domain, "crs", None)
    if crs is None:
        raise ValueError(
            "cannot reproject anchors: the domain exposes no CRS. Provide "
            "coordinates already in the domain's grid and leave crs=None."
        )
    return crs


@lru_cache(maxsize=128)
def _transformer(src: str, dst: str) -> Any:
    import pyproj

    return pyproj.Transformer.from_crs(src, dst, always_xy=True)


def _to_domain_crs(
    coords: Any,
    src_crs: Any,
    dst_crs: Any,
    polar_guard: str,
    *,
    ordered: bool,
) -> np.ndarray:
    """Reproject ``(N, 2)`` xy from ``src_crs`` to ``dst_crs``.

    A no-op (returns the coordinates unchanged) when the two CRSs compare
    equal, so ``crs`` equal to the domain CRS is bit-identical to
    ``crs=None``. ``ordered`` marks a track (consecutive points are
    neighbours), which is what the antimeridian check needs.
    """
    coords = np.asarray(coords, dtype=float)
    from georeader import compare_crs

    if compare_crs(str(src_crs), str(dst_crs)):
        return coords
    _polar_dateline_check(coords, src_crs, dst_crs, polar_guard, ordered=ordered)
    transformer = _transformer(str(src_crs), str(dst_crs))
    xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
    return np.column_stack([np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)])


def _polar_dateline_check(
    coords: np.ndarray,
    src_crs: Any,
    dst_crs: Any,
    policy: str,
    *,
    ordered: bool,
) -> None:
    """Warn / raise when a geographic source CRS hits unreliable reprojection.

    Only meaningful for a geographic (lon/lat) source CRS:

    - Poles: a point beyond ``|lat| > 80`` is flagged unless the
      destination CRS's area of use reaches its latitude (a polar
      stereographic domain is fine; UTM, valid to 84°N / 80°S, is not
      past those).
    - Antimeridian: a step of more than 180° between *consecutive*
      points — only for an ``ordered`` track; an unordered catalogue
      holding both 179° and -179° is not a crossing.
    """
    if policy == "ignore":
        return
    import pyproj

    crs = pyproj.CRS.from_user_input(src_crs)
    if not crs.is_geographic:
        return
    lon, lat = coords[:, 0], coords[:, 1]
    problems = []
    polar = np.abs(lat) > 80.0
    if lat.size and np.any(polar):
        area = pyproj.CRS.from_user_input(dst_crs).area_of_use
        if area is not None:
            polar &= (lat < area.south) | (lat > area.north)
        if np.any(polar):
            problems.append(
                "a latitude beyond ±80° outside the destination CRS's area of use"
            )
    if ordered and lon.size > 1 and np.any(np.abs(np.diff(lon)) > 180.0):
        problems.append("a step across the ±180° antimeridian")
    if not problems:
        return
    message = (
        "reprojecting geographic coordinates with "
        + " and ".join(problems)
        + " is unreliable; set polar_guard='ignore' to silence or "
        "'raise' to fail."
    )
    if policy == "raise":
        raise ValueError(message)
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _track_coords(track: Any) -> np.ndarray:
    """Coerce a track-like object into an ``(N, 2)`` float coordinate array."""
    if hasattr(track, "geometry"):  # GeoDataFrame
        track = track.geometry
    if hasattr(track, "x") and hasattr(track, "y"):  # GeoSeries of points
        coords = np.column_stack([np.asarray(track.x), np.asarray(track.y)])
    elif hasattr(track, "coords"):  # shapely LineString
        coords = np.asarray(track.coords, dtype=float)
    else:
        coords = np.asarray(track, dtype=float)
    if coords.ndim != 2 or coords.shape[1] not in (2, 3) or len(coords) == 0:
        raise ValueError(
            f"track must be an ordered (N, 2) or (N, 3) coordinate array, "
            f"got shape {coords.shape}."
        )
    # A z column (3-D LineString or (N, 3) array) is dropped alike.
    return coords[:, :2]


def _grid_size(domain: GridDomain, geometry: SpatialGeometry) -> tuple[int, ...]:
    """The geometry's patch size on a `GridDomain`, one entry per dim.

    Grid samplers tile *every* coord dim, so a size that omits a dim
    (e.g. a 2-D ``size`` on a ``(time, lat, lon)`` cube) is ambiguous;
    raise a clear error instead of a bare ``zip()`` length mismatch.
    A geometry without a ``size`` defaults to ``1`` per dim.
    """
    dims = list(domain.coords)
    size = getattr(geometry, "size", None)
    if size is None:
        return tuple([1] * len(dims))
    size = tuple(int(p) for p in size)
    if len(size) != len(dims):
        raise ValueError(
            f"size must name every GridDomain dim: got size={size} "
            f"({len(size)} entries) for dims {tuple(dims)} ({len(dims)} dims). "
            "Pass one entry per dim (use the full dim length to keep a dim "
            "whole, e.g. size=(n_time, 32, 32))."
        )
    return size


def _validate_step(step: int | tuple[int, ...]) -> None:
    """Reject a non-positive or non-integer stride (``range`` would fail late)."""
    steps: tuple[Any, ...] = (step,) if np.ndim(step) == 0 else tuple(step)
    for s in steps:
        if isinstance(s, bool) or int(s) != s or s < 1:
            raise ValueError(f"step must be a positive integer per axis, got {step!r}")


def _jitter_offset(rng: np.random.Generator, jitter: float, step: int) -> int:
    """``floor(u · step)``, ``u ~ U(-jitter, jitter)`` — uniform over the integers."""
    return int(np.floor(rng.uniform(-jitter, jitter) * step))


def _lattice(length: int, size: int, step: int, boundary: str) -> range:
    """Regular-stride anchor offsets along one axis.

    ``"drop"``: every anchor whose patch fits, ``0 … L - P``. Any other
    mode: up to and including the first anchor whose patch reaches the
    edge — ``stop = max(L - P, 0) + S`` — so the trailing strip is
    covered, never by a redundant extra anchor.
    """
    if boundary == "drop":
        return range(0, length - size + 1, step)
    return range(0, max(length - size, 0) + step, step)


def _drop_oversize(
    sampler: str,
    boundary: str,
    lengths: Iterable[int],
    sizes: Iterable[int],
) -> bool:
    """True (with a warning) when ``"drop"`` leaves no room for any anchor.

    Under ``"drop"`` only patches lying wholly in-domain are placed, so a
    patch larger than the domain on any axis places nothing. That is the
    mode's literal meaning — and it keeps a loop over mixed-size scenes
    running — but an empty split is rarely intended, so it warns.
    """
    if boundary != "drop":
        return False
    for length, size in zip(lengths, sizes, strict=True):
        if int(size) > int(length):
            warnings.warn(
                f"{sampler}: patch size {int(size)} exceeds the domain length "
                f"{int(length)} under boundary='drop', so no anchors are "
                "placed; use boundary='pad', 'reflect' or 'shrink' to cover "
                "a domain smaller than the patch.",
                RuntimeWarning,
                stacklevel=3,
            )
            return True
    return False


def _ndrange(ranges: list[range]) -> Iterator[tuple[int, ...]]:
    """Cartesian product over a list of ranges, yielded as tuples."""
    if not ranges:
        yield ()
        return
    head, *tail = ranges
    for h in head:
        for rest in _ndrange(tail):
            yield (h, *rest)


def _bridson_2d(
    shape: tuple[int, int],
    min_dist: float,
    k: int,
    rng: np.random.Generator,
) -> Iterator[tuple[int, int]]:
    """Bridson Poisson-disk sampling on a 2-D integer grid.

    Returns integer anchors ``(r, c)`` within ``shape`` whose pairwise
    Euclidean distance is at least ``min_dist``. Candidates are drawn in
    the annulus ``[min_dist, 2·min_dist)`` around an active sample and
    snapped to their pixel (``floor``) *before* the distance test, so the
    guarantee holds for the integer anchors themselves — testing the float
    candidate and casting afterwards could shorten a gap by up to √2.

    The background grid has cell ``min_dist / √2``: two accepted points
    can never share a cell, and every conflicting point lies within two
    cells of the candidate.
    """
    H, W = shape
    if H <= 0 or W <= 0:
        return
    cell = min_dist / np.sqrt(2)
    gh = int(np.ceil(H / cell))
    gw = int(np.ceil(W / cell))
    grid: np.ndarray = np.full((gh, gw), -1, dtype=int)
    samples: list[tuple[int, int]] = []
    active: list[int] = []
    min_d2 = min_dist**2

    def fits(p: tuple[int, int]) -> bool:
        gi, gj = int(p[0] / cell), int(p[1] / cell)
        for ni in range(max(gi - 2, 0), min(gi + 3, gh)):
            for nj in range(max(gj - 2, 0), min(gj + 3, gw)):
                idx = grid[ni, nj]
                if idx >= 0:
                    other = samples[idx]
                    if (p[0] - other[0]) ** 2 + (p[1] - other[1]) ** 2 < min_d2:
                        return False
        return True

    def emit(p: tuple[int, int]) -> tuple[int, int]:
        samples.append(p)
        idx = len(samples) - 1
        grid[int(p[0] / cell), int(p[1] / cell)] = idx
        active.append(idx)
        return p

    yield emit((int(rng.integers(0, H)), int(rng.integers(0, W))))

    while active:
        ai = int(rng.integers(0, len(active)))
        anchor = samples[active[ai]]
        found = False
        for _ in range(k):
            theta = rng.uniform(0, 2 * np.pi)
            r = rng.uniform(min_dist, 2 * min_dist)
            cand = (
                int(np.floor(anchor[0] + r * np.cos(theta))),
                int(np.floor(anchor[1] + r * np.sin(theta))),
            )
            if not (0 <= cand[0] < H and 0 <= cand[1] < W):
                continue
            if fits(cand):
                yield emit(cand)
                found = True
                break
        if not found:
            active.pop(ai)


def _poisson_subset(
    coords: np.ndarray,
    min_dist: float,
    rng: np.random.Generator,
) -> Iterator[int]:
    """Greedy random-order Poisson-disk thinning of an existing point cloud.

    Walks ``coords`` in random order and accepts each point at least
    ``min_dist`` from every previously accepted one — a maximal subset
    (dart throwing, not Bridson: there is no candidate generation over an
    existing cloud). Accepted points go in a background grid of cell
    ``min_dist``, so each test inspects the 3x3 neighbouring cells:
    ``O(N)`` expected instead of a KD-tree rebuild per acceptance.
    """
    pts = np.asarray(coords, dtype=float)
    if len(pts) == 0:
        return
    origin = pts.min(axis=0)
    buckets: dict[tuple[int, ...], list[int]] = {}
    min_d2 = min_dist**2
    for i in rng.permutation(len(pts)):
        cand = pts[i]
        key = tuple(int(v) for v in np.floor((cand - origin) / min_dist))
        neighbours = (
            j
            for offset in np.ndindex(*(3,) * len(key))
            for j in buckets.get(
                tuple(k + o - 1 for k, o in zip(key, offset, strict=True)), ()
            )
        )
        if any(np.sum((pts[j] - cand) ** 2) < min_d2 for j in neighbours):
            continue
        buckets.setdefault(key, []).append(int(i))
        yield int(i)
