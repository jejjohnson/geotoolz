"""Shared test factories for the geotoolz suite.

Every test module used to carry its own copy of a toy-GeoArray
factory (``_gt`` / ``_toy_geoarray``); this is the single shared
implementation. Import it as::

    from _helpers import toy_geoarray

(pytest puts ``tests/`` on ``sys.path`` via rootdir conftest discovery).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import rasterio
from geoarray import GeoArray

from geoops._src.contract import frames  # noqa: F401 - re-exported for the tests
from geoops._src.dtype import holds_fill


#: 10 m UTM grid anchored in zone 29N — arbitrary but stable, so tests
#: can assert on exact transform round-trips.
DEFAULT_TRANSFORM = rasterio.Affine(10.0, 0.0, 500_000.0, 0.0, -10.0, 4_000_000.0)
DEFAULT_CRS = "EPSG:32629"

#: Named toy grids, ``name -> (transform, crs)``, for the bug classes the
#: 10 m UTM default cannot catch. All anchor near the default origin.
#:
#: * ``"utm"`` -- the default square, north-up 10 m grid.
#: * ``"non_square"`` -- 10 m wide, 20 m tall pixels: code that reads one
#:   resolution for both axes, or swaps ``a`` and ``e``, is off by 2x.
#: * ``"rotated"`` -- the 10 m grid rotated 30 degrees: ``a`` / ``e`` are
#:   no longer the pixel size and the bounds are not the corner pixels.
#: * ``"sheared"`` -- a column shear (``b != 0``) with square-looking
#:   ``a`` / ``e``: catches code that ignores ``b`` / ``d``.
#: * ``"geographic"`` -- an EPSG:4326 grid of 1e-4 degree pixels: metric
#:   computations (areas, slopes, distances) must reject or convert it.
#: The toy fill: ``-9999`` where the dtype holds it, else no fill. A
#: GeoArray refuses a fill its data cannot hold; before it did, ``-9999``
#: on ``bool`` / ``uint`` data matched no pixel, which ``None`` keeps.
DEFAULT_FILL = -9999

_DEFAULT: Any = object()


def toy_fill(values: Any, fill: Any = DEFAULT_FILL) -> Any:
    """``fill`` if ``values``' dtype holds it, else ``None`` (no fill)."""
    return fill if holds_fill(np.asarray(values).dtype, fill) else None


TOY_GRIDS: dict[str, tuple[rasterio.Affine, str]] = {
    "utm": (DEFAULT_TRANSFORM, DEFAULT_CRS),
    "non_square": (
        rasterio.Affine(10.0, 0.0, 500_000.0, 0.0, -20.0, 4_000_000.0),
        DEFAULT_CRS,
    ),
    "rotated": (
        rasterio.Affine.translation(500_000.0, 4_000_000.0)
        * rasterio.Affine.rotation(30.0)
        * rasterio.Affine.scale(10.0, -10.0),
        DEFAULT_CRS,
    ),
    "sheared": (
        rasterio.Affine(10.0, 5.0, 500_000.0, 0.0, -10.0, 4_000_000.0),
        DEFAULT_CRS,
    ),
    "geographic": (
        rasterio.Affine(1e-4, 0.0, -8.0, 0.0, -1e-4, 53.0),
        "EPSG:4326",
    ),
}


def toy_geoarray(
    values: np.ndarray,
    *,
    transform: rasterio.Affine | None = None,
    crs: Any = None,
    fill_value: Any = _DEFAULT,
    attrs: dict[str, Any] | None = None,
    with_fill_pixels: bool = False,
    grid: str = "utm",
) -> GeoArray:
    """Wrap an array in a GeoArray with stable toy georeferencing.

    Args:
        values: The pixel array, 2-D ``(H, W)`` up to 4-D ``(T, C, H, W)``.
        transform: Affine geotransform; defaults to the ``grid``'s.
        crs: Coordinate reference system; defaults to the ``grid``'s.
        fill_value: Fill value stored on the carrier; default `toy_fill`
            (``-9999``, or no fill when the dtype cannot hold it).
        attrs: Optional metadata dict.
        with_fill_pixels: Write ``fill_value`` into every band of
            the pixels marked by :func:`fill_pixel_mask` (the first and
            last pixel of the grid). ``values`` is copied first.
        grid: A :data:`TOY_GRIDS` name supplying the default transform
            and CRS. Default ``"utm"`` (10 m, EPSG:32629).

    Returns:
        A ``GeoArray`` viewing ``values`` (a copy when
        ``with_fill_pixels`` is set).
    """
    grid_transform, grid_crs = TOY_GRIDS[grid]
    if fill_value is _DEFAULT:
        fill_value = toy_fill(values)
    if with_fill_pixels:
        if fill_value is None:
            raise ValueError("with_fill_pixels needs a fill_value")
        values = np.array(values, copy=True)
        values[..., fill_pixel_mask(values.shape)] = fill_value
    return GeoArray(
        values,
        grid_transform if transform is None else transform,
        grid_crs if crs is None else crs,
        fill_value=fill_value,
        attrs=attrs,
    )


def fill_pixel_mask(shape: tuple[int, ...]) -> np.ndarray:
    """``(H, W)`` mask of the pixels ``toy_geoarray(with_fill_pixels=True)`` fills.

    The first and the last pixel of the grid -- the ``[0, 0]`` and
    ``[-1, -1]`` corners -- so tests can check both edges.

    Args:
        shape: The carrier's shape; only the trailing two dims are used.

    Returns:
        A boolean ``(H, W)`` array, ``True`` at fill pixels.
    """
    mask = np.zeros(shape[-2:], dtype=bool)
    mask[0, 0] = True
    mask[-1, -1] = True
    return mask


#: Shape of :func:`time_stack`: 2 frames, 3 bands, 4 x 4 pixels. The band
#: axis (3) differs from the time axis (2), so an operator that takes axis
#: 0 as the band axis fails loudly or produces a visibly wrong shape.
TIME_STACK_SHAPE: tuple[int, int, int, int] = (2, 3, 4, 4)


def time_stack(
    shape: tuple[int, int, int, int] = TIME_STACK_SHAPE,
    *,
    seed: int = 0,
    fill_value: Any = _DEFAULT,
    attrs: dict[str, Any] | None = None,
    with_fill_pixels: bool = False,
) -> GeoArray:
    """A ``(T, C, H, W)`` GeoArray time stack (dims ``time, band, y, x``).

    Values are in ``[0.01, 1)`` and differ between frames and bands. The
    default ``attrs`` carry one ``band_names`` / ``wavelengths`` entry per
    *band* (``shape[1]``), as a reader of a time series would write them.

    Args:
        shape: ``(T, C, H, W)``. Default :data:`TIME_STACK_SHAPE`.
        seed: RNG seed. Default ``0``.
        fill_value: Fill value stored on the carrier.
        attrs: Metadata; defaults to per-band ``band_names`` and
            ``wavelengths`` (nm).
        with_fill_pixels: Write the fill into every band and frame of the
            pixels marked by :func:`fill_pixel_mask`.

    Returns:
        A float64 ``GeoArray`` of the given shape.
    """
    n_bands = shape[1]
    if attrs is None:
        attrs = {
            "band_names": [f"b{i}" for i in range(n_bands)],
            "wavelengths": [490.0 + 100.0 * i for i in range(n_bands)],
        }
    values = np.random.default_rng(seed).uniform(0.01, 1.0, shape)
    return toy_geoarray(
        values,
        fill_value=fill_value,
        attrs=attrs,
        with_fill_pixels=with_fill_pixels,
    )


def uint16_dn_cube(n_bands: int = 2, *, size: int = 4, seed: int = 0) -> np.ndarray:
    """A ``uint16`` DN cube whose band arithmetic would wrap in its own dtype.

    Band ``k`` holds DN drawn from ``[1000 + 1000 * k, 2000 + 1000 * k)``,
    so every band is strictly darker than the next: ``band[0] - band[1]``
    is negative everywhere, which in ``uint16`` silently wraps to ~65 000.
    Values stay far below the ``uint16`` limit, so the float64 reference
    ``cube.astype(np.float64)`` is exact.

    Args:
        n_bands: Number of bands (the leading axis). Default ``2``.
        size: Height and width in pixels. Default ``4``.
        seed: RNG seed. Default ``0``.

    Returns:
        A ``(n_bands, size, size)`` ``uint16`` array.
    """
    rng = np.random.default_rng(seed)
    offsets = (1000 + 1000 * np.arange(n_bands)).reshape(-1, 1, 1)
    noise = rng.integers(0, 1000, size=(n_bands, size, size))
    return (offsets + noise).astype(np.uint16)


def all_operator_classes() -> list[type]:
    """Every ``pipekit_ops.Operator`` subclass defined in ``geotoolz``.

    Imports every ``geotoolz`` submodule first (skipping ones whose
    optional extras are missing) so that lazily-registered subclasses
    are visible, then walks ``Operator`` subclasses transitively.

    Returns:
        The classes sorted by qualified name, for stable parametrisation.
    """
    import importlib
    import pkgutil

    from pipekit_ops import Operator

    import geoops

    for info in pkgutil.walk_packages(geoops.__path__, "geoops."):
        try:
            importlib.import_module(info.name)
        except ImportError:
            continue

    seen: set[type] = set()
    stack = [Operator]
    while stack:
        for sub in stack.pop().__subclasses__():
            if sub not in seen:
                seen.add(sub)
                stack.append(sub)
    return sorted(
        (c for c in seen if c.__module__.startswith("geoops")),
        key=lambda c: f"{c.__module__}.{c.__qualname__}",
    )


def worldcover_archive(root: Any, tiles: dict[str, Any]) -> str:
    """A local WorldCover archive holding ``tiles``, and nothing else.

    ``tiles`` maps a tile name to ``paint(lon, lat)``, which returns the
    class codes at pixel centres. Only the 0.1 degree corners of each 3
    degree tile are written; the rest of the (sparse) file reads as ``0``.
    """
    import json
    from pathlib import Path

    root = Path(root)
    (root / "map").mkdir(parents=True, exist_ok=True)
    n, size, step = 1200, 36_000, 1 / 12_000
    for name, paint in tiles.items():
        south = int(name[1:3]) * (1 if name[0] == "N" else -1)
        west = int(name[4:]) * (1 if name[3] == "E" else -1)
        with rasterio.open(
            root / "map" / f"ESA_WorldCover_10m_2021_v200_{name}_Map.tif",
            "w",
            driver="GTiff",
            width=size,
            height=size,
            count=1,
            dtype="uint8",
            nodata=0,
            crs="EPSG:4326",
            transform=rasterio.Affine(step, 0, west, 0, -step, south + 3),
            tiled=True,
            compress="deflate",
            sparse_ok=True,
        ) as dst:
            for row in (0, size - n):
                for col in (0, size - n):
                    lon = west + (np.arange(col, col + n) + 0.5) * step
                    lat = south + 3 - (np.arange(row, row + n) + 0.5) * step
                    codes = np.broadcast_to(paint(lon, lat[:, None]), (n, n))
                    window = rasterio.windows.Window(col, row, n, n)
                    dst.write(codes.astype(np.uint8), 1, window=window)
    features = [{"properties": {"ll_tile": name}} for name in tiles]
    (root / "esa_worldcover_grid.geojson").write_text(
        json.dumps({"features": features})
    )
    return str(root)
