"""Tier-A primitives for geometry operators — pure-numpy helpers.

The carrier-aware Operator wrappers in
:mod:`geoops.geom._src.operators` lift these into the ``GeoArray``
pipeline. Each helper here is deliberately framework-agnostic: it
operates on ``numpy.ndarray`` (and tuples of plain ints / floats) so the
same primitive is callable from notebooks and tests without constructing
a ``GeoArray``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from affine import Affine
from jaxtyping import Bool, Float, Shaped

from geoops._src.blending import triangular_weights
from geoops._src.optional import optional_module, optional_name


if TYPE_CHECKING:
    from rasterio.enums import Resampling


# Aliases between the user-friendly resampling names and rasterio's.
_RASTERIO_ALIASES: dict[str, str] = {"bicubic": "cubic", "linear": "bilinear"}


def resolve_resampling(name: str | Resampling) -> Resampling:
    """Translate a string or `Resampling` to the canonical `rasterio` enum.

    Accepts the user-friendly aliases ``"linear"`` (= ``"bilinear"``) and
    ``"bicubic"`` (= ``"cubic"``) in addition to all
    :class:`rasterio.enums.Resampling` members.

    Args:
        name: Either a `Resampling` enum value or a string alias.

    Returns:
        The matching :class:`rasterio.enums.Resampling` enum member.
    """
    Resampling = optional_name(
        "rasterio.enums",
        "Resampling",
        "raster",
        feature="geoops.geom",
    )
    if isinstance(name, Resampling):
        return name
    return Resampling[_RASTERIO_ALIASES.get(name, name)]


# `resampling=` names for the functax engine (`Reproject(engine="interp")`):
# the functax scheme, its arguments, and the boundary its taps read past the
# edge with (a B-spline's prefilter needs the mirror boundary). "average"
# would be functax's Conservative, whose cells across two CRSs need a
# curvilinear target and host-side polygon clipping: not wired here.
_FUNCTAX_SCHEMES: dict[str, tuple[str, dict[str, Any], str]] = {
    "nearest": ("Nearest", {}, "edge"),
    "bilinear": ("Linear", {}, "edge"),
    "cubic": ("Cubic", {}, "edge"),
    "cubic_spline": ("BSpline", {"order": 3}, "mirror"),
}


def interp_resampling(name: str) -> str:
    """The canonical ``resampling`` name for the functax engine, or ValueError.

    Accepts the aliases ``"linear"`` and ``"bicubic"``; imports nothing.

    Example:
        >>> interp_resampling("linear")
        'bilinear'
    """
    canonical = _RASTERIO_ALIASES.get(name, name)
    if canonical not in _FUNCTAX_SCHEMES:
        raise ValueError(
            "engine='interp' resamples with "
            f"{sorted(_FUNCTAX_SCHEMES)} (or 'linear', 'bicubic'), got {name!r}; "
            "use engine='gdal' for the others"
        )
    return canonical


def resolve_scheme(name: str) -> tuple[Any, str]:
    """The functax scheme of a ``resampling`` name, and its edge boundary.

    ``nearest`` is ``Nearest``, ``bilinear`` ``Linear``, ``cubic`` ``Cubic``
    (Keys, a = −½) and ``cubic_spline`` ``BSpline(3)``.

    Raises:
        ValueError: The name has no functax scheme here.
        ImportError: functax's plans are missing (the ``[interp]`` extra).
    """
    scheme, kwargs, boundary = _FUNCTAX_SCHEMES[interp_resampling(name)]
    interp = optional_module(
        "functax.interp", "interp", feature="geoops.geom.Reproject(engine='interp')"
    )
    return getattr(interp, scheme)(**kwargs), boundary


def center_offsets(
    current: tuple[int, int], target: tuple[int, int]
) -> tuple[int, int]:
    """Pixel offsets to center-anchor a ``target`` shape inside ``current``.

    Returns ``((current_h - target_h) // 2, (current_w - target_w) // 2)``,
    the row/col offsets used by `CropTo(anchor="center")`.

    Args:
        current: Source spatial shape ``(H, W)``.
        target: Target spatial shape ``(H', W')``.

    Returns:
        ``(row_off, col_off)`` integer pair.
    """
    return ((current[0] - target[0]) // 2, (current[1] - target[1]) // 2)


def is_north_up(transform: Affine) -> bool:
    """Return ``True`` iff the affine transform is axis-aligned, north-up.

    Equivalent to ``b == 0 and d == 0 and a > 0 and e < 0`` on
    :class:`affine.Affine` — no rotation or shear, columns increasing
    eastward and rows increasing southward. North-up transforms are the
    only ones that admit pixel-aligned mosaicking with the `Stitch`
    operator (a south-up ``e > 0`` grid would be placed upside down).

    Args:
        transform: An :class:`affine.Affine` transform.

    Returns:
        ``True`` if the transform is axis-aligned and north-up.
    """
    return transform.b == 0 and transform.d == 0 and transform.a > 0 and transform.e < 0


def feather_weights(shape: tuple[int, int], width: int) -> Float[np.ndarray, "h w"]:
    r"""Edge-feathered weight kernel for tile blending.

    Builds a 2-D weight array where each pixel's weight is the minimum
    of:

    .. math::

        w(i, j) \;=\; \min\!\left(
            1,\,
            \frac{\min(i + 1,\,H - i)}{W_f},\,
            \frac{\min(j + 1,\,W - j)}{W_f}
        \right)

    so the centre of the tile is at full weight ``1`` and a band of
    ``width`` pixels along each edge ramps linearly down to
    ``1 / W_f``. Used by ``Stitch(blend="feather")``.

    Args:
        shape: Tile spatial shape ``(H, W)``.
        width: Feather band width in pixels. ``<= 0`` returns
            ``np.ones(shape)``.

    Returns:
        ``float32`` array of shape ``(H, W)`` with values in ``[0, 1]``.
    """
    return triangular_weights(shape, width)


def target_slices(
    tile_transform: Affine,
    tile_shape: tuple[int, int],
    target_transform: Affine,
    target_shape: tuple[int, int],
) -> tuple[tuple[slice, slice], tuple[slice, slice]]:
    """Project a tile onto a target grid as ``(out_slice, tile_slice)``.

    Computes the pixel-space slices into ``target`` and ``tile`` arrays
    that overlap. Returns empty slices when the tile lies fully outside
    the target. Both transforms are assumed north-up (call
    :func:`is_north_up` first).

    Args:
        tile_transform: Affine of the tile.
        tile_shape: Tile spatial shape ``(h, w)``.
        target_transform: Affine of the target mosaic.
        target_shape: Target spatial shape ``(H, W)``.

    Returns:
        ``((row_slice, col_slice), (tile_row_slice, tile_col_slice))``.
        When the tile is fully outside the target grid (e.g. when
        ``target_shape``/``target_transform`` describe a region smaller
        than the union of tile bounds), all four slices are empty
        ``slice(0, 0)`` so downstream blending becomes a no-op.
    """
    row = round((tile_transform.f - target_transform.f) / target_transform.e)
    col = round((tile_transform.c - target_transform.c) / target_transform.a)
    height, width = tile_shape
    target_h, target_w = target_shape
    # Clamp the output window to ``[0, target_*]`` so we never produce
    # negative starts/stops (which numpy would silently interpret as
    # "count from the end" and wrap around to invalid memory).
    row0 = min(max(row, 0), target_h)
    col0 = min(max(col, 0), target_w)
    row1 = min(max(row + height, 0), target_h)
    col1 = min(max(col + width, 0), target_w)
    # Empty intersection: return empty slices for both output and tile.
    if row1 <= row0 or col1 <= col0:
        empty = slice(0, 0)
        return ((empty, empty), (empty, empty))
    tile_row0 = row0 - row
    tile_col0 = col0 - col
    tile_row1 = tile_row0 + (row1 - row0)
    tile_col1 = tile_col0 + (col1 - col0)
    # Clamp the tile window too, defensively, so a bad caller cannot
    # index past the tile's own array bounds.
    tile_row0 = min(max(tile_row0, 0), height)
    tile_col0 = min(max(tile_col0, 0), width)
    tile_row1 = min(max(tile_row1, 0), height)
    tile_col1 = min(max(tile_col1, 0), width)
    return (
        (slice(row0, row1), slice(col0, col1)),
        (slice(tile_row0, tile_row1), slice(tile_col0, tile_col1)),
    )


def valid_pixel_mask(
    tile: Shaped[np.ndarray, "*batch h w"], fill: float | int | None
) -> Bool[np.ndarray, "h w"]:
    """Boolean mask of pixels not equal to ``fill``, collapsed over band axis.

    Tiles produced by ``Tile(include_incomplete=True, boundless=True)``
    pad the right/bottom edges with the carrier's ``fill_value``;
    blending must not aggregate those sentinel pixels into the output.

    Args:
        tile: Numpy view of the tile values, shape ``(..., H, W)``.
        fill: Sentinel value. ``None`` short-circuits to all-True.

    Returns:
        Boolean ``(H, W)`` mask where ``True`` means "real data".
    """
    if fill is None:
        return np.ones(tile.shape[-2:], dtype=bool)
    if np.issubdtype(tile.dtype, np.floating) and np.isnan(fill):
        per_band = ~np.isnan(tile)
    else:
        per_band = tile != fill
    if per_band.ndim == 2:
        return per_band
    return per_band.reshape(-1, *per_band.shape[-2:]).any(axis=0)
