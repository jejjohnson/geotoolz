"""H(x): a grid read at points, the observation operator (GA-B6, #631).

`interp_at` reads a `GeoArray` at the positions of a `GeoPoints`: the
observation operator H(x) of data assimilation and of training against
in-situ data. Bilinear weights blend the four pixels around each point, so
it computes new values and lives in geoops; `geoarray.to_pixel`, which maps
positions to pixels, is coordinate maths and stays in geoarray.

On JAX the stencil is a functax plan (#643): ``Linear`` or ``Nearest`` on
the grid's ``AffineGrid``, with the policies that are this function's
convention (``outside="nan"``, ``extent="cells"``, ``boundary="edge"``).
The plan carries H and its adjoint, needs the ``[interp]`` extra, and runs
under ``jit`` / ``grad``. A NumPy grid at NumPy points takes the same
stencil from `geoops.geom._src.stencil`, without JAX (#1004). This module
adds the nodata rule, the per-point frames and the `GeoPoints` wrapping,
once for both.
"""

from __future__ import annotations

import warnings
from types import ModuleType
from typing import Any

import numpy as np
from functax.geometry import to_pixel
from geoarray import SPATIAL_DIMS, GeoArray, GeoPoints
from pipekit_ops import backend_of, is_traced

from geoops._src.scattered import functax_module
from geoops.geom._src.stencil import Stencil, pixel_stencil


__all__ = ["interp_at"]

_PROMOTION_WARNING = (
    "interp_at: a NumPy grid read at JAX points is moved to JAX, which is "
    "deprecated (it hides a host-to-device copy); call .to_jax() on the grid "
    "first."
)


def interp_at(
    grid: GeoArray,
    points: GeoPoints,
    method: str = "bilinear",
    *,
    frame: Any = None,
    along: str = "time",
) -> GeoPoints:
    """H(x): ``grid`` read at the positions of ``points``.

    On JAX the read-out is a functax plan on the grid (`functax.interp.Linear`
    or `Nearest`); a NumPy grid at NumPy points is read by the same stencil in
    NumPy, without JAX. A point is inside when its fractional pixel position lies in
    [−½, R − ½] × [−½, C − ½] (``extent="cells"``), and taps past the last
    row or column read the edge pixel (``boundary="edge"``), so the half
    pixel at the border takes the edge value. Nearest-neighbour ties (a
    position exactly half way between two pixel centres) go to the lower
    pixel, as functax's ``Nearest`` does. A point outside the grid's
    extent, at a non-finite position, or reading a nodata pixel (non-finite
    or the grid's fill, in any band, with a non-zero weight) gives NaN and
    ``valid=False``; nodata never blends into a value. A padded point
    (``valid=False`` on ``points``) gives 0 and stays invalid, so a masked
    cost and its gradient are finite and unchanged by the padding (GA-G16).
    JAX points read a NumPy grid on JAX (a constant under ``jit``), so the
    values can be differentiated with respect to the positions.

    Inside the grid this equals `scipy.ndimage.map_coordinates` at the same
    fractional pixel positions, with ``order=1`` for ``"bilinear"`` and
    ``order=0`` for ``"nearest"`` (``mode="nearest"``), up to round-off
    (geostack CS-F10). Two differences are deliberate: outside the grid,
    where SciPy extends the edge, the value is NaN; and a nearest-neighbour
    tie goes to the lower pixel, where SciPy takes the upper one.

    Args:
        grid: A carrier ``(..., y, x)``; its leading dims stay, before ``obs``.
        points: Where to read, in ``grid``'s CRS.
        method: ``"bilinear"`` or ``"nearest"``.
        frame: Optional ``(obs,)`` integer index into ``along`` per point:
            each observation reads its own frame of a series (tracks over a
            ``GeoMapSeries``); ``along`` is then dropped from the result.
        along: The dim ``frame`` indexes.

    Returns:
        A `GeoPoints` with ``points``' leaves, ``valid`` combining the
        points' validity and being inside the grid, and the grid's leading
        dims and coordinates: a ``(time, variable, y, x)`` stack sampled at
        stations is a ``GeoTimeSeries``.

    Raises:
        ValueError: The CRSs differ, the grid is batched, or ``method`` is
            unknown.
        ImportError: The grid or the points are on JAX, and functax's plans
            are missing (the ``[interp]`` extra).

    Example:
        >>> import numpy as np
        >>> from geoarray import GeoArray, GeoPoints
        >>> from geoops.geom import interp_at
        >>> t = (1.0, 0.0, 0.0, 0.0, -1.0, 4.0)
        >>> g = GeoArray(np.arange(16.0).reshape(4, 4), t, None, dims="y x")
        >>> p = GeoPoints(np.zeros(2), xy=np.array([[0.5, 3.5], [9.0, 9.0]]),
        ...               dims="obs", crs=None)
        >>> out = interp_at(g, p)
        >>> out.data.tolist(), out.valid.tolist()
        ([0.0, nan], [True, False])
    """
    check_args(grid, points, method)
    return interp_with_plan(grid, points, method, frame=frame, along=along)


def check_args(grid: GeoArray, points: GeoPoints, method: str) -> None:
    """Raise unless `interp_at` can read ``grid`` at ``points`` by ``method``."""
    if grid.crs != points.crs:
        raise ValueError(
            f"interp_at: the grid is in {grid.crs} and the points in {points.crs}; "
            "transform the points first"
        )
    if grid.batch_shape:
        raise ValueError(
            "interp_at reads one grid; map a batched carrier with geoarray.map_over"
        )
    if method not in ("bilinear", "nearest"):
        raise ValueError(
            f"interp_at: method is 'bilinear' or 'nearest', got {method!r}"
        )


def interp_with_plan(
    grid: GeoArray,
    points: GeoPoints,
    method: str,
    *,
    frame: Any = None,
    along: str = "time",
    plan: Any = None,
) -> GeoPoints:
    """`interp_at` after its argument checks, reading through ``plan`` if given.

    ``plan`` is `plan_at`'s for this grid and these points (`InterpAt`
    passes its cached one); ``None`` builds it. A NumPy grid at NumPy points
    is read without one.
    """
    if grid.backend == "numpy" and backend_of(points.xy) == "jax":
        # compute where the positions live; eagerly that hides a host-to-
        # device copy (C1's deprecation), under a trace the grid is a constant
        if not is_traced(points.xy):
            warnings.warn(_PROMOTION_WARNING, DeprecationWarning, stacklevel=2)
        grid = grid.to_jax()
    if frame is not None and along not in grid.dims:
        raise ValueError(
            f"interp_at: frame indexes {along!r}, not a dim of {grid.dims}"
        )
    values, observed = _read(grid, points, method, frame, along, plan)
    leading = tuple(
        d
        for d in grid.dims
        if d not in SPATIAL_DIMS and not (frame is not None and d == along)
    )
    coords = tuple(c for c in grid.coords if c.dim in leading)
    return GeoPoints(
        values,
        points.xy,
        z=points.z,
        vertical=points.vertical,
        time=points.time,
        valid=observed,
        dims=(*leading, "obs"),
        coords=coords,
        crs=points.crs,
        fill_value=float("nan"),
        attrs=grid.attrs,
    )


def _plan(
    interp: ModuleType, grid: GeoArray, xy: Any, located: Any, method: str
) -> Any:
    """The functax plan H of ``grid`` read at ``xy`` ``(obs, 2)``: interp_at's.

    ``Linear`` (bilinear) or ``Nearest`` on the grid's ``AffineGrid``, with
    ``outside="nan"`` (rows off the grid invalid, zero weights),
    ``extent="cells"`` (the domain is the pixels' union, half a pixel past
    the edge centres) and ``boundary="edge"`` (taps past the edge read it).
    Built from the carrier's transform leaf, so it traces under ``jit``.
    """
    import jax.numpy as jnp
    from functax.geometry import AffineGrid, Points

    scheme = interp.Linear() if method == "bilinear" else interp.Nearest()
    policies = interp.Policies(
        outside="nan", missing="propagate", boundary="edge", extent="cells"
    )
    source = AffineGrid(jnp.asarray(grid.transform), (grid.height, grid.width))
    return scheme.plan(source, Points(xy, valid=located), policies=policies)


def _host_stencil(grid: GeoArray, xy: np.ndarray, method: str) -> Stencil:
    """The stencil of `_plan`, for a NumPy ``grid`` at NumPy ``xy``."""
    rowcol = to_pixel(np.asarray(grid.transform), xy)
    shape = (grid.height, grid.width)
    return pixel_stencil(shape, rowcol[:, 0], rowcol[:, 1], method)


def _located(xp: ModuleType, points: GeoPoints) -> tuple[Any, Any, Any]:
    """``given``, ``located`` and the positions to read at, on ``xp``.

    A padded point (``valid=False``) or a non-finite position is not
    located, and is read at the origin so nothing NaN enters the stencil.
    """
    xy = xp.asarray(points.xy)
    given = (
        xp.asarray(points.valid)
        if points.valid is not None
        else xp.ones(points.size, dtype=bool)
    )
    # a missing position is not an observation at some other place
    located = given & xp.all(xp.isfinite(xy), axis=-1)
    # padded or missing positions are read at the origin, and masked after
    safe_xy = xp.where(located[:, None], xy, 0.0)
    return given, located, safe_xy


def plan_at(interp: ModuleType, grid: GeoArray, points: GeoPoints, method: str) -> Any:
    """The functax plan H of `interp_at` for ``grid`` at ``points``.

    Runs on JAX: a NumPy grid's caller enters 64-bit mode first.
    """
    import jax.numpy as jnp

    _, located, safe_xy = _located(jnp, points)
    return _plan(interp, grid, safe_xy, located, method)


def _read(
    grid: GeoArray,
    points: GeoPoints,
    method: str,
    frame: Any,
    along: str,
    plan: Any = None,
) -> tuple[Any, Any]:
    """The values ``(..., obs)`` and ``valid`` ``(obs,)`` of H(x).

    In the grid's namespace: NumPy with `_host_stencil`, or JAX with ``plan``.
    """
    xp = grid.xp
    given, located, safe_xy = _located(xp, points)
    if grid.backend == "numpy":
        stencil: Any = _host_stencil(grid, safe_xy, method)
    elif plan is None:
        interp = functax_module("interp", feature="geoops.geom.interp_at")
        stencil = _plan(interp, grid, safe_xy, located, method).read
    else:
        stencil = plan.read
    data = xp.asarray(grid.data)
    if frame is not None:
        data = xp.moveaxis(data, grid.dims.index(along), 0)
    # y: the grid flattened row-major, (..., y, x) -> (..., N)
    flat = data.reshape(*data.shape[:-2], grid.height * grid.width)
    if frame is None:
        # y[..., iₘₛ]: the raw values of every tap, (..., M, S)
        taps = flat[..., stencil.indices]
    else:
        # each point reads its own frame: y[frame[m], ..., iₘₛ], (..., M, S)
        rows = xp.asarray(frame)[:, None]
        taps = xp.moveaxis(flat[rows, ..., stencil.indices], (0, 1), (-2, -1))
    fill = grid.fill_value
    # taps that are data: finite and not the fill (M·S checks, not N)
    taps_usable = (
        xp.isfinite(taps)
        if taps.dtype.kind in "fc"
        else xp.ones(taps.shape, dtype=bool)
    )
    if fill is not None and fill == fill:
        taps_usable = taps_usable & (taps != fill)
    # nodata is zeroed, so 0 · NaN never spreads; it is masked below
    clean = xp.where(taps_usable, taps, xp.zeros((), taps.dtype))
    # f̂ₘ = Σₛ wₘₛ yₘₛ, the stencil's weights on the gathered taps
    values = xp.einsum("...ms,ms->...m", clean, stencil.weights)
    if method == "nearest" and flat.dtype.kind in "fc":
        # one tap of weight 1: the pixel's own value, in the grid's dtype
        values = values.astype(flat.dtype)
    # a nodata tap with weight > 0 leaves the point unsupported; with
    # weight 0 it is ignored
    supported = xp.all(taps_usable | (stencil.weights == 0), axis=-1)
    # a point is data when every band it reads is (valid_mask's rule)
    lead_axes = tuple(range(supported.ndim - 1))
    supported = xp.all(supported, axis=lead_axes) if lead_axes else supported
    observed = located & stencil.valid & supported
    floating = values if values.dtype.kind in "fc" else values.astype(float)
    nan = xp.asarray(float("nan"), dtype=floating.dtype)
    values = xp.where(observed, floating, nan)
    values = xp.where(given, values, xp.zeros_like(values))
    return values, observed
