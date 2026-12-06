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

# w = aₖ cos θ_loc,k / A_β,k, zero in shadow: each facet's γ area in radar pixels
weight = gamma_area(facet_area, local_incidence) / (δ_az δ_r)

# n: each facet's signed footprint in radar pixels, from its corners' (ℓ, j)
# A_γ / A_β = Hᵀ w ⊘ Hᵀ n, then γ⁰_T = H (β⁰ A_β / A_γ)
gamma0 = plan(beta0 * plan.adjoint(footprint) / plan.adjoint(weight))
```

**Cells and facets.** `radiomax.sar.facet_area` takes a grid of vertices and
returns one facet per four of them, ``(rows − 1, cols − 1)``. Here the DEM is
first interpolated bilinearly onto a grid ``upsample`` times finer, and the
pixels of that grid are the facets: their corners are the vertices, each
corner's height the mean of the (up to four) valid pixels that share it,
with the edge pixels repeated outward, so the facets tile the DEM's cells
and every output value sits on the DEM's own grid, the mean of its facets'.
A facet's centre, at its own height, is the target P whose radar
coordinates, angles and value it gets.

**The reference area.** Spreading point-sampled facets onto the radar grid
with the plan's weights aliases: on flat ground Hᵀ w alone ripples by
several per cent between radar pixels unless the facets are many times
finer, and the pixels at the edge of the DEM's footprint are half covered.
The footprint n of the same facets, through the same adjoint, carries the
same ripple and the same partial cover, and sums to 1 per radar pixel where
the facets tile it once; the folds of a layover cancel in it, since active
layover reverses a facet's orientation. Dividing by it leaves A_γ / A_β.
A reference of the facets' areas on the ellipsoid instead would also cancel
the terrain's own crowding of facets into a foreshortened radar pixel,
which is what terrain flattening measures.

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

**Memory.** The arrays over the facets are float64 and held at once: the
positions of the centres and corners, the normals, the radar coordinates
of the centres and of the corners, the orbit state at each cell's time, the angles and areas, the plan's weights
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
    upsample: int | None = None,
) -> TerrainProducts:
    """γ⁰_T (or σ⁰), θ_loc and the layover and shadow mask on a DEM's grid.

    γ⁰_T = H (β⁰ ⊙ Hᵀ n ⊘ Hᵀ w), w = a ⊙ cos θ_loc ⊘ A_β

    with H the geocoding plan from the radar grid to the facets, w each
    facet's γ area in radar pixels and n its signed footprint in radar
    pixels (the area of its four corners' (ℓ, j) quadrilateral, negative
    where active layover folds it over). Hᵀ w is Small's A_γ / A_β, and
    Hᵀ n is 1 wherever the facets tile the radar grid once, the folds of a
    layover cancelling; spreading both through the same adjoint makes the
    aliasing of point-sampled facets on the radar grid, and the partial
    cover at the DEM's edge, cancel in the ratio. A_β, the slant-plane
    area of a radar pixel at each facet, is δ_az δ_r:
    δ_az = Δt (‖V‖² + (S − P) · A) / ‖V‖, the ground distance between two
    lines along the track (the zero-Doppler condition's derivative), and
    δ_r = Δg / g′(r), the slant range spanned by one ground-range column.
    Facets in shadow add no area.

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
        upsample: Facets per DEM cell along each axis: the DEM is
            interpolated bilinearly onto a grid ``upsample`` times finer, the
            products are computed on it, and each DEM cell gets the mean of
            its facets' values (the bitmask, their union). ``None`` picks the
            smallest factor that makes the facets no larger than the finer
            of the radar grid's two ground spacings.

    Returns:
        The `TerrainProducts`; NaN where a cell has no height or falls off
        the image.
    """
    if upsample is None:
        upsample = _auto_upsample(heights, transform, crs, annotation)
    if upsample < 1:
        raise ValueError(f"upsample must be a positive integer, got {upsample}")
    fine, fine_transform = _upsampled(heights, transform, upsample)
    value, incidence, layover, shadow = _correct(
        dn,
        lat,
        lon,
        fine,
        fine_transform,
        (heights, transform),
        crs,
        annotation,
        calibration,
        dn_fill=dn_fill,
        scheme=scheme,
        flatten=flatten,
        masks=masks,
    )
    value = _block_mean(value, upsample)
    incidence = _block_mean(incidence, upsample)
    bitmask = None
    if masks:
        bits = layover_shadow_mask(
            _block_any(layover, upsample), _block_any(shadow, upsample)
        ).astype(np.float64)
        bitmask = np.where(np.isfinite(value) | np.isfinite(incidence), bits, np.nan)
    return TerrainProducts(value, incidence, bitmask)


def _correct(
    dn: Float[np.ndarray, "line column"],
    lat: Float[np.ndarray, "line column"],
    lon: Float[np.ndarray, "line column"],
    heights: Float[np.ndarray, "h w"],
    transform: Any,
    profile_dem: tuple[Float[np.ndarray, "h0 w0"], Any],
    crs: Any,
    annotation: Any,
    calibration: Any,
    *,
    dn_fill: Any,
    scheme: str,
    flatten: bool,
    masks: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The products on the facets' grid: value, θ_loc, layover and shadow."""
    rows, cols = heights.shape
    valid_cell = np.isfinite(heights)
    (lon_c, lat_c), (lon_v, lat_v) = _cell_lonlat(transform, crs, (rows, cols))
    centre = _ecef(lon_c, lat_c, np.where(valid_cell, heights, 0.0)).reshape(-1, 3)
    corner_heights = _corner_heights(heights)
    vertex = _ecef(lon_v, lat_v, corner_heights)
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
    layover = np.zeros((rows, cols), dtype=bool)
    shadow = np.zeros((rows, cols), dtype=bool)
    empty = np.full((rows, cols), np.nan)
    if not on_image.any():
        return empty, empty.copy(), layover, shadow
    l0, l1 = _span(line[on_image], lines)
    c0, c1 = _span(column[on_image], columns)
    window = (slice(l0, l1), slice(c0, c1))
    # cells off the image read NaN forward and add nothing to the adjoint
    off = -10.0 * WINDOW_PAD
    row = np.where(ok, line - l0, off)
    col = np.where(ok, column - c0, off)

    with x64(_FEATURE):
        plan = coordinate_plan((l1 - l0, c1 - c0), row, col, scheme=scheme)
        if masks or flatten:
            layover_radar, shadow_radar = _radar_masks(
                np.asarray(lat[window], dtype=np.float64),
                np.asarray(lon[window], dtype=np.float64),
                (l0, c0),
                *profile_dem,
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
            gamma_area_sum = np.asarray(plan.adjoint(weight))
            # the radar pixels' cover by the facets, Hᵀ n: 1 up to aliasing
            cover = _reference_density(
                plan, (lon_v, lat_v, corner_heights), ok, (l0, c0), annotation
            )
            flattened = np.full(gamma_area_sum.shape, np.nan)
            usable = (gamma_area_sum > 0.0) & (cover > 0.0)
            np.divide(
                beta0.ravel() * cover, gamma_area_sum, out=flattened, where=usable
            )
            value = np.asarray(plan(flattened))
        else:
            sigma0 = dn_to_backscatter(
                dn_window, np.asarray(calibration.sigma0[window])
            )
            value = np.asarray(plan(sigma0.ravel()))

    value = np.where(on_image, value, np.nan).reshape(rows, cols)
    incidence = np.where(ok, incidence, np.nan).reshape(rows, cols)
    inside = on_image.reshape(rows, cols)
    return (
        value,
        incidence,
        layover.reshape(rows, cols) & inside,
        (shadow.reshape(rows, cols) & inside),
    )


def _reference_density(
    plan: Any,
    corners: tuple[np.ndarray, np.ndarray, np.ndarray],
    ok: Bool[np.ndarray, " n"],
    origin: tuple[int, int],
    annotation: Any,
) -> Float[np.ndarray, " pixels"]:
    """Hᵀ n: each facet's signed footprint in radar pixels, spread by Hᵀ."""
    footprint = _footprint(*corners, annotation)
    footprint = np.where(ok & np.isfinite(footprint), footprint, 0.0)
    return np.asarray(plan.adjoint(footprint))


def _footprint(
    lon: Float[np.ndarray, "h+1 w+1"],
    lat: Float[np.ndarray, "h+1 w+1"],
    height: Float[np.ndarray, "h+1 w+1"],
    annotation: Any,
) -> Float[np.ndarray, " n"]:
    """n: each facet's signed area in radar pixels, from its corners' (ℓ, j).

    The shoelace area of the quadrilateral V₀ V₁ V₂ V₃, oriented so that the
    median facet is positive: a facet folded over by active layover is
    negative.
    """
    shape = lon.shape
    corner = _ecef(lon, lat, height).reshape(-1, 3)
    line, column = radar_coordinates(corner, annotation)
    line, column = line.reshape(shape), column.reshape(shape)
    ring = [
        (column[:-1, :-1], line[:-1, :-1]),
        (column[:-1, 1:], line[:-1, 1:]),
        (column[1:, 1:], line[1:, 1:]),
        (column[1:, :-1], line[1:, :-1]),
    ]
    twice = sum(
        ring[k][0] * ring[(k + 1) % 4][1] - ring[(k + 1) % 4][0] * ring[k][1]
        for k in range(4)
    )
    footprint = (twice / 2.0).ravel()
    finite = footprint[np.isfinite(footprint)]
    if finite.size and np.median(finite) < 0.0:
        footprint = -footprint
    return footprint


def _auto_upsample(
    heights: Float[np.ndarray, "h w"], transform: Any, crs: Any, annotation: Any
) -> int:
    """The smallest factor making the facets no larger than the radar spacing.

    The radar grid's ground spacings are Δg across and the orbit speed scaled
    to the ground, ‖V‖ Δt R_E / ‖S‖, along; the DEM's are measured between
    the centres of its middle cells.
    """
    rows, cols = heights.shape
    i, j = max(rows // 2 - 1, 0), max(cols // 2 - 1, 0)
    points = np.array([[i, j], [i + 1, j], [i, j + 1]], dtype=np.float64)
    affine = affine_of(transform)
    lon, lat = _pixel_to_lonlat(affine, crs, points.T[:, :, None], 0.5)
    xyz = _ecef(lon[:, 0], lat[:, 0], 0.0)
    dem_spacing = max(
        float(np.linalg.norm(xyz[1] - xyz[0])), float(np.linalg.norm(xyz[2] - xyz[0]))
    )
    middle = annotation.orbit_time.size // 2
    position = np.asarray(annotation.orbit_position[middle], dtype=np.float64)
    speed = float(np.linalg.norm(annotation.orbit_velocity[middle]))
    ground_speed = (
        speed * float(np.linalg.norm(xyz[0])) / float(np.linalg.norm(position))
    )
    radar_spacing = min(
        float(annotation.ground_spacing),
        ground_speed * float(annotation.azimuth_interval),
    )
    return max(1, int(np.ceil(dem_spacing / radar_spacing - 1e-9)))


def _upsampled(
    heights: Float[np.ndarray, "h w"], transform: Any, factor: int
) -> tuple[Float[np.ndarray, "fh fw"], Affine]:
    """The DEM bilinearly on a grid ``factor`` times finer, and its transform.

    A fine cell takes NaN when its DEM cell has no height.
    """
    affine = affine_of(transform)
    if factor == 1:
        return heights, affine
    rows, cols = heights.shape
    # fine centre (p + ½)/u − ½ in coarse pixel coordinates
    offsets = (np.arange(factor) + 0.5) / factor - 0.5
    fine_rows = (np.arange(rows)[:, None] + offsets[None, :]).ravel()
    fine_cols = (np.arange(cols)[:, None] + offsets[None, :]).ravel()
    r, c = np.meshgrid(fine_rows, fine_cols, indexing="ij")
    fine = map_coordinates(_fill_nearest(heights), [r, c], order=1, mode="nearest")
    parent = np.repeat(np.repeat(np.isfinite(heights), factor, 0), factor, 1)
    fine = np.where(parent, fine, np.nan)
    return fine, affine * Affine.scale(1.0 / factor)


def _block_mean(values: Float[np.ndarray, "fh fw"], factor: int) -> np.ndarray:
    """The mean of each ``factor`` × ``factor`` block, NaN where all are NaN."""
    if factor == 1:
        return values
    rows, cols = values.shape[0] // factor, values.shape[1] // factor
    blocks = values.reshape(rows, factor, cols, factor)
    finite = np.isfinite(blocks)
    count = finite.sum(axis=(1, 3))
    total = np.where(finite, blocks, 0.0).sum(axis=(1, 3))
    mean = np.full((rows, cols), np.nan)
    np.divide(total, count, out=mean, where=count > 0)
    return mean


def _block_any(flags: Bool[np.ndarray, "fh fw"], factor: int) -> np.ndarray:
    """Whether any flag of each ``factor`` × ``factor`` block is set."""
    if factor == 1:
        return flags
    rows, cols = flags.shape[0] // factor, flags.shape[1] // factor
    return flags.reshape(rows, factor, cols, factor).any(axis=(1, 3))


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
