"""Terrain correction of a SAR image onto a DEM's grid, for `TerrainCorrect` (#865).

The recipe of the SAR geocoding design (geostack ``docs/design/sar_geocoding.md``,
§8 to §10), composed from radiomax's geometry and geoops' ``coordinate_plan``:

```
# Shapes: N_Ω DEM cells; N_ℓ × N_j radar pixels (the window the DEM covers)

# P, the ECEF position of every cell centre; Vₖ of every cell corner
# (N_Ω,) ×3 → (N_Ω, 3)
target = geodetic_to_ecef(lon, lat, h)

# (ℓ, j) of every cell, and the orbit state S, V, A at its zero-Doppler time
line, column = radar_coordinates(target, annotation)

# H: radar window → DEM cells, and its adjoint Hᵀ
plan = coordinate_plan((N_ℓ, N_j), line − ℓ₀, column − j₀, scheme=scheme)

# aₖ cos θ_loc,k / A_β,k, zero in shadow: each facet's projected area in radar pixels
weight = gamma_area(facet_area, local_incidence) / (δ_az δ_r)

# A_γ / A_β = Hᵀ weight, then γ⁰_T = H (β⁰ A_β / A_γ)
gamma0 = plan(beta0 / plan.adjoint(weight))
```

**Cells and facets.** `radiomax.sar.facet_area` takes a grid of vertices and
returns one facet per four of them, ``(rows − 1, cols − 1)``. Here the DEM's
pixels are the facets: their corners are the vertices, each corner's height
the mean of the (up to four) valid pixels that share it, with the edge
pixels repeated outward, so the facets are exactly the DEM's cells, ``(H, W)``,
and every output value sits on the DEM's own grid. A cell's centre, at its own
height, is the target P whose radar coordinates, angles and value it gets.

**Profiles for shadow and layover.** Shadow and passive layover need whole
range lines (`radiomax.sar.profile_masks`). Each radar line of the window is
sampled at its own pixels' ground positions, the swath's ``lat`` and ``lon``
(on the ellipsoid, at the geolocation grid's heights), with the DEM's height
read there bilinearly. Each sample's slant range r and look angle α (from
the sensor's geocentric vertical) at the line's azimuth time give the masks
of the ground points, near range first. Samples off the DEM are neutral: before
the line's first sample on the DEM they read r = α = −∞, after its last
r = +∞ and α = −∞. Each flagged sample, and the radar columns between it and its
neighbours, ``g(r) / Δg``, flag the radar pixels it is imaged into; the DEM
cells then read those radar masks through the same plan H (a cell is flagged
where H reads at least ½). A DEM pixel with no height takes the nearest
valid one's for the profiles only.

**Memory.** The arrays over the DEM cells are float64 and held at once: the
positions of the centres and corners, the normals, the radar coordinates,
the orbit state at each cell's time, the angles and areas, the plan's weights
and the outputs. Over the radar grid only the window the DEM covers is read
(the DN and calibration tables are sliced, not copied whole), and the
β⁰, A_γ / A_β and mask arrays are that window's size. The profiles run
``PROFILE_BLOCK`` radar lines at a time. A full scene is therefore corrected
DEM tile by DEM tile, each with a halo (see `TerrainCorrect`).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from affine import Affine
from geophysix.earth import geodetic_to_ecef
from jaxtyping import Bool, Float
from pyproj import CRS, Transformer
from radiomax.sar import (
    dn_to_backscatter,
    facet_area,
    gamma_area,
    ground_range,
    layover_shadow_mask,
    local_angles,
    orbit_state,
    profile_masks,
    radar_coordinates,
    slant_range,
)
from scipy.ndimage import distance_transform_edt, map_coordinates

from geoops._src.geo import affine_of
from geoops._src.scattered import x64
from geoops.geom._src.warp import coordinate_plan


__all__ = ["PROFILE_BLOCK", "TerrainProducts", "terrain_correct"]

#: Radar lines per block of the shadow and layover profiles.
PROFILE_BLOCK = 256
#: Radar pixels kept around the DEM's footprint, for the scheme's taps.
WINDOW_PAD = 3
_LONLAT = CRS.from_epsg(4326)
_FEATURE = "geoops.geom.TerrainCorrect"


class TerrainProducts(NamedTuple):
    """The per-cell outputs of `terrain_correct`, each ``(H, W)`` float64.

    Attributes:
        value: γ⁰_T, terrain-flattened, or σ⁰ geocoded without flattening.
        local_incidence: θ_loc, degrees.
        mask: The layover and shadow bitmask (0, 1 shadow, 2 layover, 3 both)
            as floats, or ``None`` when masks were not asked for.
    """

    value: Float[np.ndarray, "h w"]
    local_incidence: Float[np.ndarray, "h w"]
    mask: Float[np.ndarray, "h w"] | None


def terrain_correct(
    dn: Float[np.ndarray, "line column"],
    lat: Float[np.ndarray, "line column"],
    lon: Float[np.ndarray, "line column"],
    heights: Float[np.ndarray, "h w"],
    transform: Any,
    crs: Any,
    annotation: Any,
    calibration: Any,
    *,
    dn_fill: Any = None,
    scheme: str = "linear",
    flatten: bool = True,
    masks: bool = True,
) -> TerrainProducts:
    """γ⁰_T (or σ⁰), θ_loc and the layover and shadow mask on a DEM's grid.

    γ⁰_T = H (β⁰ ⊙ A_β ⊘ A_γ), A_γ / A_β = Hᵀ (a ⊙ cos θ_loc ⊘ A_β)

    with H the geocoding plan from the radar grid to the DEM cells and A_β
    the slant-plane area of a radar pixel at each cell, δ_az δ_r:
    δ_az = Δt (‖V‖² + (S − P) · A) / ‖V‖, the ground distance between two
    lines along the track at the target (the zero-Doppler condition's
    derivative), and δ_r = Δg / g′(r), the slant range spanned by one
    ground-range column. Facets in shadow add no area.

    Args:
        dn: The image's digital numbers, ``(line, column)``.
        lat: The swath's latitude of every pixel, degrees, ``(line, column)``.
        lon: Its longitude, degrees.
        heights: Ellipsoidal heights of the DEM, m, ``(H, W)``; NaN is
            nodata.
        transform: The DEM's geotransform.
        crs: The DEM's CRS.
        annotation: The geometry record (`geoproducts.sentinel1.S1Annotation`
            or any object with its fields; see
            `radiomax.sar.radar_coordinates`).
        calibration: Has ``beta0`` and ``sigma0``, the calibration tables at
            every pixel, ``(line, column)``.
        dn_fill: The DN of nodata pixels (Sentinel-1: 0), or ``None``.
        scheme: The plan's ``coordinate_plan`` scheme.
        flatten: γ⁰_T when true, σ⁰ geocoded when false.
        masks: Whether to return the bitmask.

    Returns:
        The `TerrainProducts`; NaN where a cell has no height or falls off
        the image.
    """
    rows, cols = heights.shape
    valid_cell = np.isfinite(heights)
    (lon_c, lat_c), (lon_v, lat_v) = _cell_lonlat(transform, crs, (rows, cols))
    centre = _ecef(lon_c, lat_c, np.where(valid_cell, heights, 0.0)).reshape(-1, 3)
    vertex = _ecef(lon_v, lat_v, _corner_heights(heights))
    area, normal = facet_area(vertex)

    line, column = radar_coordinates(centre, annotation)
    time = annotation.first_line_time + line * annotation.azimuth_interval
    position, velocity, acceleration = orbit_state(
        time,
        annotation.orbit_time,
        annotation.orbit_position,
        annotation.orbit_velocity,
    )
    incidence, _ = local_angles(centre, position, velocity, normal.reshape(-1, 3))

    lines, columns = dn.shape
    ok = valid_cell.ravel() & np.isfinite(line) & np.isfinite(column)
    on_image = (
        ok
        & (line >= -0.5)
        & (line <= lines - 0.5)
        & (column >= -0.5)
        & (column <= columns - 0.5)
    )
    empty = np.full((rows, cols), np.nan)
    if not on_image.any():
        return TerrainProducts(empty, empty.copy(), empty.copy() if masks else None)
    l0, l1 = _span(line[on_image], lines)
    c0, c1 = _span(column[on_image], columns)
    window = (slice(l0, l1), slice(c0, c1))
    # cells off the image read NaN forward and add nothing to the adjoint
    off = -10.0 * WINDOW_PAD
    row = np.where(ok, line - l0, off)
    col = np.where(ok, column - c0, off)

    with x64(_FEATURE):
        plan = coordinate_plan((l1 - l0, c1 - c0), row, col, scheme=scheme)
        layover = shadow = np.zeros(rows * cols, dtype=bool)
        if masks or flatten:
            layover_radar, shadow_radar = _radar_masks(
                np.asarray(lat[window], dtype=np.float64),
                np.asarray(lon[window], dtype=np.float64),
                (l0, c0),
                heights,
                transform,
                crs,
                annotation,
            )
            # NaN (off the window) compares False
            layover = np.asarray(plan(layover_radar.ravel().astype(np.float64))) >= 0.5
            shadow = np.asarray(plan(shadow_radar.ravel().astype(np.float64))) >= 0.5
        dn_window = np.asarray(dn[window], dtype=np.float64)
        if dn_fill is not None:
            dn_window = np.where(dn_window == dn_fill, np.nan, dn_window)
        if flatten:
            beta0 = dn_to_backscatter(dn_window, np.asarray(calibration.beta0[window]))
            weight = _projected_area(
                centre,
                position,
                velocity,
                acceleration,
                time,
                area,
                incidence,
                annotation,
            )
            weight = np.where(ok & ~shadow & np.isfinite(weight), weight, 0.0)
            # A_γ / A_β in radar geometry, Hᵀ (a cos θ_loc / A_β)
            ratio = np.asarray(plan.adjoint(weight))
            flattened = np.full(ratio.shape, np.nan)
            np.divide(beta0.ravel(), ratio, out=flattened, where=ratio > 0.0)
            value = np.asarray(plan(flattened))
        else:
            sigma0 = dn_to_backscatter(
                dn_window, np.asarray(calibration.sigma0[window])
            )
            value = np.asarray(plan(sigma0.ravel()))

    value = np.where(on_image, value, np.nan).reshape(rows, cols)
    incidence = np.where(ok, incidence, np.nan).reshape(rows, cols)
    bitmask = None
    if masks:
        bits = layover_shadow_mask(layover, shadow).astype(np.float64)
        bitmask = np.where(on_image, bits, np.nan).reshape(rows, cols)
    return TerrainProducts(value, incidence, bitmask)


def _span(position: Float[np.ndarray, " n"], size: int) -> tuple[int, int]:
    """The ``[start, stop)`` of the radar pixels the positions read, padded."""
    start = max(0, int(np.floor(position.min())) - WINDOW_PAD)
    stop = min(size, int(np.ceil(position.max())) + WINDOW_PAD + 1)
    return start, stop


def _ecef(lon: Any, lat: Any, height: Any) -> Float[np.ndarray, "... 3"]:
    """P = (X, Y, Z), m, stacked on a last axis of 3."""
    return np.stack(geodetic_to_ecef(lon, lat, height), axis=-1)


def _cell_lonlat(
    transform: Any, crs: Any, shape: tuple[int, int]
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Lon and lat of the cell centres ``(H, W)`` and corners ``(H + 1, W + 1)``."""
    affine = affine_of(transform)
    rows, cols = shape
    # centres at (i + ½, j + ½) in pixel space, corners at (i, j)
    centre = _pixel_to_lonlat(affine, crs, np.indices((rows, cols)), 0.5)
    corner = _pixel_to_lonlat(affine, crs, np.indices((rows + 1, cols + 1)), 0.0)
    return centre, corner


def _pixel_to_lonlat(
    affine: Affine, crs: Any, index: np.ndarray, offset: float
) -> tuple[np.ndarray, np.ndarray]:
    """Lon and lat of pixel-space points ``index + offset``, ``index`` (2, ...)."""
    rows, cols = index
    r = rows.astype(np.float64) + offset
    c = cols.astype(np.float64) + offset
    x = affine.c + affine.a * c + affine.b * r
    y = affine.f + affine.d * c + affine.e * r
    source = CRS.from_user_input(crs)
    if source == _LONLAT:
        return x, y
    to_lonlat = Transformer.from_crs(source, _LONLAT, always_xy=True)
    lon, lat = to_lonlat.transform(x, y)
    return np.asarray(lon), np.asarray(lat)


def _corner_heights(heights: Float[np.ndarray, "h w"]) -> Float[np.ndarray, "h+1 w+1"]:
    """Each corner's height: the mean of the valid cells around it, edges repeated."""
    padded = np.pad(heights, 1, mode="edge")
    around = np.stack(
        [padded[:-1, :-1], padded[:-1, 1:], padded[1:, :-1], padded[1:, 1:]]
    )
    valid = np.isfinite(around)
    count = valid.sum(axis=0)
    total = np.where(valid, around, 0.0).sum(axis=0)
    mean = np.zeros(count.shape)
    np.divide(total, count, out=mean, where=count > 0)
    # a corner with no valid cell around it only shapes facets with no height
    return mean


def _projected_area(
    target: Float[np.ndarray, "n 3"],
    position: Float[np.ndarray, "n 3"],
    velocity: Float[np.ndarray, "n 3"],
    acceleration: Float[np.ndarray, "n 3"],
    time: Float[np.ndarray, " n"],
    area: Float[np.ndarray, "h w"],
    incidence: Float[np.ndarray, " n"],
    annotation: Any,
) -> Float[np.ndarray, " n"]:
    """aₖ cos θ_loc,k / A_β,k: each facet's γ area in radar pixels."""
    speed = np.sqrt(np.sum(velocity * velocity, axis=-1))
    # δ_az = Δt D′ / ‖V‖, D′ = ‖V‖² + (S − P) · A
    derivative = speed * speed + np.sum((position - target) * acceleration, axis=-1)
    azimuth = annotation.azimuth_interval * derivative / speed
    slant = slant_range(target, position)
    sets = (annotation.srgr_time, annotation.srgr_origin, annotation.srgr_coefficients)
    # g′(r) by a central difference over ±1 m; δ_r = Δg / g′(r)
    rate = (
        ground_range(slant + 1.0, time, *sets) - ground_range(slant - 1.0, time, *sets)
    ) / 2.0
    pixel_area = azimuth * annotation.ground_spacing / rate
    return gamma_area(area.ravel(), incidence) / pixel_area


def _fill_nearest(heights: Float[np.ndarray, "h w"]) -> Float[np.ndarray, "h w"]:
    """Nodata heights replaced by the nearest valid cell's."""
    bad = ~np.isfinite(heights)
    if not bad.any():
        return heights
    if bad.all():
        return np.zeros_like(heights)
    nearest = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return heights[tuple(nearest)]


def _radar_masks(
    lat: Float[np.ndarray, "line column"],
    lon: Float[np.ndarray, "line column"],
    origin: tuple[int, int],
    heights: Float[np.ndarray, "h w"],
    transform: Any,
    crs: Any,
    annotation: Any,
) -> tuple[Bool[np.ndarray, "line column"], Bool[np.ndarray, "line column"]]:
    """Layover and shadow of the radar window, from range-line profiles."""
    lines, columns = lat.shape
    line0, col0 = origin
    filled = _fill_nearest(heights)
    inverse = ~affine_of(transform)
    source = CRS.from_user_input(crs)
    to_dem = (
        None
        if source == _LONLAT
        else Transformer.from_crs(_LONLAT, source, always_xy=True)
    )
    layover = np.zeros((lines, columns), dtype=bool)
    shadow = np.zeros((lines, columns), dtype=bool)
    sets = (annotation.srgr_time, annotation.srgr_origin, annotation.srgr_coefficients)
    for start in range(0, lines, PROFILE_BLOCK):
        stop = min(start + PROFILE_BLOCK, lines)
        la, lo = lat[start:stop], lon[start:stop]
        x, y = (lo, la) if to_dem is None else to_dem.transform(lo, la)
        x, y = np.asarray(x), np.asarray(y)
        # fractional DEM (row, col), pixel centres at the integers
        col = inverse.a * x + inverse.b * y + inverse.c - 0.5
        row = inverse.d * x + inverse.e * y + inverse.f - 0.5
        inside = (
            np.isfinite(row)
            & np.isfinite(col)
            & (row >= -0.5)
            & (row <= filled.shape[0] - 0.5)
            & (col >= -0.5)
            & (col <= filled.shape[1] - 0.5)
        )
        coords = np.stack([np.nan_to_num(row), np.nan_to_num(col)])
        height = map_coordinates(filled, coords, order=1, mode="nearest")
        target = _ecef(lo, la, height)
        time = (
            annotation.first_line_time
            + (line0 + np.arange(start, stop, dtype=np.float64))
            * annotation.azimuth_interval
        )
        position, _, _ = orbit_state(
            time,
            annotation.orbit_time,
            annotation.orbit_position,
            annotation.orbit_velocity,
        )
        sight = target - position[:, None, :]
        slant = np.sqrt(np.sum(sight * sight, axis=-1))
        nadir = -position / np.linalg.norm(position, axis=-1, keepdims=True)
        # α, the look angle from the sensor's geocentric vertical
        look = np.arccos(
            np.clip(np.sum(sight * nadir[:, None, :], axis=-1) / slant, -1.0, 1.0)
        )
        before = np.cumsum(inside, axis=1) == 0
        after = np.cumsum(inside[:, ::-1], axis=1)[:, ::-1] == 0
        slant_profile = np.where(before, -np.inf, np.where(after, np.inf, slant))
        look_profile = np.where(inside, look, -np.inf)
        lay, sha = profile_masks(look_profile, slant_profile)
        ground = ground_range(slant, np.broadcast_to(time[:, None], slant.shape), *sets)
        imaged = ground / annotation.ground_spacing - col0
        layover[start:stop] = _paint(imaged, np.asarray(lay) & inside, inside, columns)
        shadow[start:stop] = _paint(imaged, np.asarray(sha) & inside, inside, columns)
    return layover, shadow


def _paint(
    imaged: Float[np.ndarray, "line sample"],
    flag: Bool[np.ndarray, "line sample"],
    inside: Bool[np.ndarray, "line sample"],
    columns: int,
) -> Bool[np.ndarray, "line column"]:
    """The radar columns a line's flagged samples are imaged into.

    Each flagged sample's column, and every column between two neighbouring
    samples on the DEM of which one is flagged, is set.
    """
    lines = imaged.shape[0]
    imaged = np.where(inside, imaged, 0.0)
    pair = inside[:, :-1] & inside[:, 1:] & (flag[:, :-1] | flag[:, 1:])
    low = np.rint(np.minimum(imaged[:, :-1], imaged[:, 1:]))
    high = np.rint(np.maximum(imaged[:, :-1], imaged[:, 1:]))
    keep = pair & (high >= 0) & (low <= columns - 1)
    which, _ = np.nonzero(keep)
    first = np.clip(low[keep], 0, columns - 1).astype(np.intp)
    last = np.clip(high[keep], 0, columns - 1).astype(np.intp)
    steps = np.zeros((lines, columns + 1), dtype=np.int64)
    np.add.at(steps, (which, first), 1)
    np.add.at(steps, (which, last + 1), -1)
    painted = np.cumsum(steps[:, :columns], axis=1) > 0
    single = np.rint(imaged[flag])
    on = (single >= 0) & (single <= columns - 1)
    painted[np.nonzero(flag)[0][on], single[on].astype(np.intp)] = True
    return painted
