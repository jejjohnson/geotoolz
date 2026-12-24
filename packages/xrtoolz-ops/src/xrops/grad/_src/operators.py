"""Geometry-dispatched finite-difference operators.

Public entrypoints route to the geometry-specific implementations in
:mod:`xrops.grad._src.cartesian`,
:mod:`xrops.grad._src.rectilinear`, and
:mod:`xrops.grad._src.spherical`. Vector-calculus operators
(``divergence``, ``curl``, ``laplacian``) are defined in terms of the
per-axis :func:`partial`. On a sphere they take the flux form, as
``gridax.divergence``, ``gridax.curl`` and ``gridax.laplacian`` do, so a
diagnostic agrees with the same term in a model on that grid.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any, Literal, cast

import numpy as np
import xarray as xr

from xrops.grad._src import cartesian, rectilinear, spherical
from xrops.grad._src.constants import EARTH_RADIUS


Geometry = Literal["cartesian", "rectilinear", "spherical"]

# Which ``**geom_kw`` keys each geometry backend understands. Used to route
# kwargs when ``divergence`` runs a different geometry per dimension: a
# spherical-only key like ``radius`` must not reach the cartesian backend.
_GEOM_KWARGS: dict[str, frozenset[str]] = {
    "cartesian": frozenset({"uniform_rtol"}),
    "rectilinear": frozenset({"uniform_rtol"}),
    "spherical": frozenset({"lon", "lat", "radius", "ellipsoid", "uniform_rtol"}),
}

# |cos φ| below this is a pole, as in gridax
_POLE = 1e-12

Periodic = str | Sequence[str] | None
NanPolicy = Literal["propagate", "adaptive"]


def _periodic_set(
    periodic: Periodic, dims: tuple[Hashable, ...]
) -> frozenset[Hashable]:
    """Normalise the ``periodic`` argument to a validated set of dim names.

    Raises:
        ValueError: if a named dimension is not among ``dims``.
    """
    if periodic is None:
        return frozenset()
    names: tuple[str, ...] = (
        (periodic,) if isinstance(periodic, str) else tuple(periodic)
    )
    unknown = [n for n in names if n not in dims]
    if unknown:
        raise ValueError(
            f"periodic={periodic!r} names {unknown!r}, which are not among "
            f"the differentiated dims {tuple(dims)!r}."
        )
    return frozenset(names)


def _resolve_geometries(
    geometry: Geometry | Sequence[Geometry], dims: tuple[Hashable, ...]
) -> tuple[Geometry, ...]:
    """Broadcast a scalar geometry over ``dims``, or validate a per-dim tuple.

    Raises:
        ValueError: for an unknown geometry name, or a sequence whose
            length does not match ``dims``.
    """
    # ``str`` is itself a ``Sequence[str]``, so the isinstance check is what
    # separates the scalar form from the per-dim one; the cast records that
    # the else-branch really does yield whole geometry names, not characters.
    per_dim: tuple[Geometry, ...]
    if isinstance(geometry, str):
        per_dim = (cast("Geometry", geometry),) * len(dims)
    else:
        per_dim = cast("tuple[Geometry, ...]", tuple(geometry))
        if len(per_dim) != len(dims):
            raise ValueError(
                f"geometry sequence length ({len(per_dim)}) does not match "
                f"number of dims ({len(dims)})."
            )
    unknown = [g for g in per_dim if g not in _GEOM_KWARGS]
    if unknown:
        raise ValueError(
            f"Unknown geometry {unknown[0]!r}; expected one of {tuple(_GEOM_KWARGS)!r}."
        )
    return per_dim


def _geom_kw_for(geometry: Geometry, geom_kw: dict[str, Any]) -> dict[str, Any]:
    """Select the ``geom_kw`` entries that ``geometry``'s backend accepts."""
    allowed = _GEOM_KWARGS[geometry]
    return {k: v for k, v in geom_kw.items() if k in allowed}


def _sphere_only(geom_kw: dict[str, Any], what: str) -> None:
    """The flux form of ``what`` is a sphere's; refuse an ellipsoid."""
    if geom_kw.get("ellipsoid") is not None:
        raise NotImplementedError(
            f"{what} keeps the spherical metric (its flux form is a "
            "sphere's); ellipsoid= is for partial and gradient."
        )


def _validate_geom_kw(
    geometries: tuple[Geometry, ...], geom_kw: dict[str, Any]
) -> None:
    """Reject kwargs no geometry in play understands.

    Filtering per geometry would otherwise swallow a typo silently.

    Raises:
        ValueError: if a keyword is not accepted by any active geometry.
    """
    accepted = frozenset().union(*(_GEOM_KWARGS[g] for g in geometries))
    unknown = sorted(set(geom_kw) - accepted)
    if unknown:
        raise ValueError(
            f"Unexpected keyword(s) {unknown!r} for geometry "
            f"{tuple(dict.fromkeys(geometries))!r}; accepted: "
            f"{sorted(accepted)!r}."
        )


def partial(
    da: xr.DataArray,
    dim: str,
    *,
    order: int = 1,
    geometry: Geometry = "cartesian",
    accuracy: int = 1,
    method: str = "central",
    periodic: bool = False,
    nan_policy: NanPolicy = "propagate",
    **geom_kw: Any,
) -> xr.DataArray:
    """Partial derivative ``∂ᵒʳᵈᵉʳda/∂<dim>ᵒʳᵈᵉʳ`` under the given geometry.

    Args:
        da: Input field.
        dim: Dimension along which to differentiate.
        order: Derivative order. ``1`` (default) is the first derivative.
            ``order > 1`` is supported for ``geometry="cartesian"`` (and
            for ``"rectilinear"`` when the coordinate turns out to be
            uniformly spaced, which delegates to the cartesian backend);
            see Raises for the other geometries.
        geometry: One of ``"cartesian"`` (uniform grid), ``"rectilinear"``
            (non-uniform 1-D coords), ``"spherical"`` (lon/lat in degrees).
        accuracy: Accuracy order forwarded to :func:`gridax.analysis.difference`.
        method: ``"central"`` (default), ``"forward"``, or ``"backward"``.
        periodic: Treat ``dim`` as wrapping, so the first and last points
            are differentiated against each other rather than falling
            back to one-sided stencils. For ``geometry="spherical"`` this
            is valid on the longitude axis of a full 360° grid only.
        nan_policy: How to treat NaN (typically a land mask).
            ``"propagate"`` (default) is plain stencil arithmetic, so a
            masked cell costs a halo of roughly ``accuracy`` valid cells
            around it. ``"adaptive"`` instead picks, per point, the
            widest stencil that lies wholly on finite data, recovering
            those cells at one order lower accuracy; masked cells stay
            NaN. Raising ``accuracy`` improves the recovered cells.
        **geom_kw: Geometry-specific keyword arguments (e.g. ``radius``
            and coord names for spherical, ``uniform_rtol`` for cartesian).

    Returns:
        DataArray with the same dims/coords as ``da``.

    Raises:
        ValueError: for an unknown ``geometry``, a non-positive ``order``,
            or ``periodic`` on a spherical grid that is not global.
        NotImplementedError: for ``order > 1`` under
            ``geometry="spherical"``, or under ``geometry="rectilinear"``
            with a genuinely non-uniform coordinate; likewise for
            ``periodic`` on a latitude axis or a non-uniform coordinate.

    Example:
        ``d(x²)/dx = 2x`` — exact on interior points with the central
        stencil; the boundary points fall back to one-sided differences
        of the requested accuracy:

        ```pycon
        >>> import numpy as np
        >>> import xarray as xr
        >>> x = np.linspace(0.0, 3.0, 4)
        >>> da = xr.DataArray(x**2, dims="x", coords={"x": x})
        >>> partial(da, "x").values
        array([1., 2., 4., 5.])

        ```

        The second derivative ``d²(x²)/dx² = 2`` comes from a single
        order-2 stencil rather than two composed passes:

        ```pycon
        >>> partial(da, "x", order=2).values
        array([2., 2., 2., 2.])

        ```

        A masked cell costs its neighbour too, because the centred
        stencil there reads the NaN. ``nan_policy="adaptive"`` gives that
        neighbour a one-sided estimate instead, while the masked cell
        itself stays NaN:

        ```pycon
        >>> v = np.linspace(0.0, 5.0, 6) ** 2
        >>> v[0] = np.nan
        >>> masked = xr.DataArray(v, dims="x", coords={"x": np.linspace(0.0, 5.0, 6)})
        >>> partial(masked, "x").values
        array([nan, nan,  4.,  6.,  8.,  9.])
        >>> partial(masked, "x", nan_policy="adaptive").values
        array([nan,  3.,  4.,  6.,  8.,  9.])

        ```
    """
    kw: dict[str, Any] = dict(
        order=order,
        accuracy=accuracy,
        method=method,
        periodic=periodic,
        nan_policy=nan_policy,
        **geom_kw,
    )
    if geometry == "cartesian":
        return cartesian.cartesian_partial(da, dim, **kw)
    if geometry == "rectilinear":
        return rectilinear.rectilinear_partial(da, dim, **kw)
    if geometry == "spherical":
        return spherical.spherical_partial(da, dim, **kw)
    raise ValueError(
        f"Unknown geometry {geometry!r}; expected one of "
        "'cartesian', 'rectilinear', 'spherical'."
    )


def gradient(
    da: xr.DataArray,
    *,
    dims: tuple[str, ...] | None = None,
    geometry: Geometry = "cartesian",
    accuracy: int | tuple[int, ...] = 1,
    method: str = "central",
    periodic: Periodic = None,
    nan_policy: NanPolicy = "propagate",
    **geom_kw: Any,
) -> xr.Dataset:
    """Gradient ``∇da`` under the given geometry.

    Args:
        da: Input scalar field.
        dims: Dimensions to differentiate against (defaults to ``da.dims``).
        geometry: ``"cartesian"`` | ``"rectilinear"`` | ``"spherical"``.
        accuracy: Scalar or per-dim tuple.
        method: Forwarded to :func:`gridax.analysis.difference`.
        periodic: Dimension name, or sequence of names, to treat as
            wrapping. Must be among the differentiated dims.
        nan_policy: ``"propagate"`` or ``"adaptive"``; see
            :func:`partial`.
        **geom_kw: Geometry-specific keyword arguments.

    Returns:
        Dataset with one DataArray per dim in ``dims``, named
        ``d<name>_d<axis>`` (``f`` when the input is unnamed).

    Example:
        ```pycon
        >>> import numpy as np
        >>> import xarray as xr
        >>> x = np.linspace(0.0, 3.0, 4)
        >>> X, Y = np.meshgrid(x, x, indexing="xy")
        >>> f = xr.DataArray(
        ...     X**2 + Y**2, dims=("y", "x"), coords={"y": x, "x": x},
        ... )
        >>> grads = gradient(f, dims=("x", "y"))
        >>> sorted(grads.data_vars)
        ['df_dx', 'df_dy']

        ```
    """
    if geometry == "spherical":
        target = (
            (geom_kw.get("lon", "lon"), geom_kw.get("lat", "lat"))
            if dims is None
            else tuple(dims)
        )
    else:
        target = tuple(da.dims) if dims is None else tuple(dims)
    wrap = _periodic_set(periodic, target)

    if geometry == "cartesian":
        return cartesian.cartesian_gradient(
            da,
            dims=dims,
            accuracy=accuracy,
            method=method,
            periodic=wrap,
            nan_policy=nan_policy,
            **geom_kw,
        )
    if geometry == "rectilinear":
        return rectilinear.rectilinear_gradient(
            da,
            dims=dims,
            accuracy=accuracy,
            method=method,
            periodic=wrap,
            nan_policy=nan_policy,
            **geom_kw,
        )
    if geometry == "spherical":
        return spherical.spherical_gradient(
            da,
            dims=dims,
            accuracy=accuracy,
            method=method,
            periodic=wrap,
            nan_policy=nan_policy,
            **geom_kw,
        )
    raise ValueError(
        f"Unknown geometry {geometry!r}; expected one of "
        "'cartesian', 'rectilinear', 'spherical'."
    )


def _cos_lat(da: xr.DataArray, lat: str) -> xr.DataArray:
    """cos φ on the latitudes of ``da``, in float64, without attributes."""
    cartesian._require_1d_coord(da[lat])
    phi = np.deg2rad(np.asarray(da[lat].values, dtype=np.float64))
    return xr.DataArray(np.cos(phi), dims=da[lat].dims, coords={lat: da[lat]})


def _over_cos(da: xr.DataArray, cos: xr.DataArray) -> xr.DataArray:
    """``da / cos φ``, NaN on a pole (as gridax), where the metric is singular."""
    return da / cos.where(np.abs(cos) > _POLE)


def _plain(out: xr.DataArray, *inputs: xr.DataArray) -> xr.DataArray:
    """``out`` without its name, in the precision of ``inputs`` (float32 at least)."""
    dtype = np.result_type(*(x.dtype for x in inputs), np.float32)
    return out.astype(dtype, copy=False).rename(None)


def divergence(
    ds: xr.Dataset,
    components: tuple[str, str] | tuple[str, str, str],
    *,
    dims: tuple[str, ...],
    geometry: Geometry | Sequence[Geometry] = "cartesian",
    accuracy: int | tuple[int, ...] = 1,
    method: str = "central",
    periodic: Periodic = None,
    nan_policy: NanPolicy = "propagate",
    **geom_kw: Any,
) -> xr.DataArray:
    r"""Divergence ``∇·F`` of a vector field stored as Dataset variables.

    Args:
        ds: Dataset containing the vector components.
        components: Variable names for ``(F_x, F_y, …)``. Must match the
            length of ``dims``.
        dims: Spatial dimensions that pair with each component (e.g.
            ``("x", "y")`` for cartesian, ``("lon", "lat")`` for spherical).
        geometry: A single geometry applied to every dim, or a per-dim
            sequence pairing with ``dims``. The per-dim form supports
            mixed grids — the common case being a spherical horizontal
            pair plus a rectilinear vertical axis, e.g.
            ``("spherical", "spherical", "rectilinear")`` with
            ``dims=("lon", "lat", "depth")``.
        accuracy: Scalar (applied to every dim) or per-dim tuple matching
            the length of ``dims``.
        method: ``"central"`` | ``"forward"`` | ``"backward"``.
        periodic: Dimension name, or sequence of names, to treat as
            wrapping. Must be among ``dims``.
        nan_policy: ``"propagate"`` or ``"adaptive"``; see
            :func:`partial`. Applies to each component's stencil.
        **geom_kw: Geometry-specific kwargs (``radius``, ``lon``, ``lat``,
            ``uniform_rtol``). Each is routed only to the backends that
            accept it, so ``radius`` may accompany a mixed geometry
            without reaching the cartesian or rectilinear axes.

    Returns:
        Scalar DataArray with the same dims/coords as the components.

    Raises:
        ValueError: if ``components`` and ``dims`` lengths differ, if a
            geometry sequence does not match ``dims``, or if exactly one
            axis (or more than two) is marked spherical — the metric
            needs the lon/lat pair together.

    Notes:
        When the longitude and latitude axes are spherical, the meridional
        term is the difference of the flux through a parallel, whose length
        goes as cos φ. This is the form of ``gridax.divergence``:

        .. math::

            \nabla \cdot \mathbf{F} =
            \frac{1}{R\cos\varphi} \left[
            \frac{\partial F_x}{\partial \lambda}
            + \frac{\partial (F_y \cos\varphi)}{\partial \varphi}
            \right]

        A pole itself is NaN.

    Example:
        The radial field ``F = (x, y)`` has constant divergence 2:

        ```pycon
        >>> import numpy as np
        >>> import xarray as xr
        >>> x = np.linspace(0.0, 3.0, 4)
        >>> X, Y = np.meshgrid(x, x, indexing="xy")
        >>> coords = {"y": x, "x": x}
        >>> ds = xr.Dataset(
        ...     {
        ...         "u": xr.DataArray(X, dims=("y", "x"), coords=coords),
        ...         "v": xr.DataArray(Y, dims=("y", "x"), coords=coords),
        ...     }
        ... )
        >>> np.unique(divergence(ds, ("u", "v"), dims=("x", "y")).values)
        array([2.])

        ```

        A 3-D ocean budget mixes a spherical horizontal pair with a
        rectilinear (stretched) vertical axis in one call:

        ```pycon
        >>> depth = np.array([0.0, 10.0, 30.0, 70.0])
        >>> lon, lat = np.array([0.0, 1.0, 2.0]), np.array([10.0, 11.0, 12.0])
        >>> shape = (depth.size, lat.size, lon.size)
        >>> dims3 = ("depth", "lat", "lon")
        >>> coords3 = {"depth": depth, "lat": lat, "lon": lon}
        >>> flow = xr.Dataset(
        ...     {
        ...         name: xr.DataArray(np.zeros(shape), dims=dims3, coords=coords3)
        ...         for name in ("u", "v", "w")
        ...     }
        ... )
        >>> div = divergence(
        ...     flow,
        ...     ("u", "v", "w"),
        ...     dims=("lon", "lat", "depth"),
        ...     geometry=("spherical", "spherical", "rectilinear"),
        ... )
        >>> div.dims
        ('depth', 'lat', 'lon')

        ```
    """
    _sphere_only(geom_kw, "divergence")
    if len(components) != len(dims):
        raise ValueError(
            f"components ({len(components)}) and dims ({len(dims)}) "
            "must have the same length."
        )
    geometries = _resolve_geometries(geometry, dims)
    _validate_geom_kw(geometries, geom_kw)
    per_dim = cartesian._per_dim_accuracy(accuracy, dims)
    wrap = _periodic_set(periodic, dims)

    lon = geom_kw.get("lon", "lon")
    lat = geom_kw.get("lat", "lat")
    spherical_dims = [
        d for d, g in zip(dims, geometries, strict=True) if g == "spherical"
    ]
    # Validated up front so the geometry-level message wins over whichever
    # per-axis partial would otherwise fail first.
    if spherical_dims and sorted(spherical_dims) != sorted({lon, lat}):
        if all(g == "spherical" for g in geometries):
            raise ValueError(
                "spherical divergence is defined for 2-D (lon, lat) "
                f"fields; got dims={tuple(dims)!r}. For a 3-D field pass "
                "a per-dim geometry sequence marking the vertical axis "
                "'rectilinear' or 'cartesian', e.g. geometry="
                "('spherical', 'spherical', 'rectilinear')."
            )
        raise ValueError(
            f"spherical axes {spherical_dims!r} must be exactly the "
            f"longitude/latitude pair ({lon!r}, {lat!r}): the metric "
            "1/(R cos φ) ∂(v cos φ)/∂φ couples the two, so neither can be "
            "spherical on its own. Mark the remaining axes "
            "'rectilinear' or 'cartesian'."
        )

    total: xr.DataArray | None = None
    for comp_name, dim, geom, acc in zip(
        components, dims, geometries, per_dim, strict=True
    ):
        component = ds[comp_name]
        flux = geom == "spherical" and dim == lat
        if flux:
            # 1/(R cos φ) ∂(v cos φ)/∂φ
            cos = _cos_lat(component, lat)
            component = component * cos
        d = partial(
            component,
            dim,
            geometry=geom,
            accuracy=acc,
            method=method,
            periodic=dim in wrap,
            nan_policy=nan_policy,
            **_geom_kw_for(geom, geom_kw),
        )
        if flux:
            d = _over_cos(d, cos)
        total = d if total is None else total + d
    assert total is not None  # narrows Optional; only empty components trips this

    return _plain(total, *(ds[name] for name in components))


def curl(
    ds: xr.Dataset,
    components: tuple[str, str],
    *,
    dims: tuple[str, str],
    geometry: Geometry = "cartesian",
    accuracy: int | tuple[int, ...] = 1,
    method: str = "central",
    periodic: Periodic = None,
    nan_policy: NanPolicy = "propagate",
    **geom_kw: Any,
) -> xr.DataArray:
    r"""2-D scalar curl ``∂v/∂x − ∂u/∂y`` (vertical component of ``∇×F``).

    Args:
        ds: Dataset with the two horizontal components.
        components: ``(u_name, v_name)`` — eastward then northward.
        dims: ``(x_dim, y_dim)`` paired with the components.
        geometry: ``"cartesian"`` | ``"rectilinear"`` | ``"spherical"``.
        accuracy: Scalar (applied to both dims) or a 2-tuple pairing with
            ``dims``, forwarded to :func:`gridax.analysis.difference`.
        periodic: Dimension name, or sequence of names, to treat as
            wrapping. Must be among ``dims``.
        nan_policy: ``"propagate"`` or ``"adaptive"``; see
            :func:`partial`.
        method: Stencil family (e.g. ``"central"``), forwarded to
            :func:`gridax.analysis.difference`.
        **geom_kw: Forwarded to :func:`partial`.

    Returns:
        Scalar DataArray with the same dims/coords as the components.

    Notes:
        For spherical geometry this is the flux form of ``gridax.curl``,
        the circulation round a cell over its area; a pole itself is NaN:

        .. math::

            \zeta =
            \frac{1}{R\cos\varphi} \left[
            \frac{\partial v}{\partial \lambda}
            - \frac{\partial (u \cos\varphi)}{\partial \varphi}
            \right]

    Example:
        Rigid rotation ``F = (-y, x)`` has constant vorticity 2:

        ```pycon
        >>> import numpy as np
        >>> import xarray as xr
        >>> x = np.linspace(0.0, 3.0, 4)
        >>> X, Y = np.meshgrid(x, x, indexing="xy")
        >>> coords = {"y": x, "x": x}
        >>> ds = xr.Dataset(
        ...     {
        ...         "u": xr.DataArray(-Y, dims=("y", "x"), coords=coords),
        ...         "v": xr.DataArray(X, dims=("y", "x"), coords=coords),
        ...     }
        ... )
        >>> np.unique(curl(ds, ("u", "v"), dims=("x", "y")).values)
        array([2.])

        ```
    """
    _sphere_only(geom_kw, "curl")
    if len(components) != 2 or len(dims) != 2:
        raise ValueError("2-D curl needs exactly two components and two dims.")
    u_name, v_name = components
    x_dim, y_dim = dims
    acc_x, acc_y = cartesian._per_dim_accuracy(accuracy, dims)
    wrap = _periodic_set(periodic, dims)
    dvdx = partial(
        ds[v_name],
        x_dim,
        geometry=geometry,
        accuracy=acc_x,
        method=method,
        periodic=x_dim in wrap,
        nan_policy=nan_policy,
        **geom_kw,
    )
    east = ds[u_name]
    if geometry == "spherical":
        # 1/(R cos φ) ∂(u cos φ)/∂φ
        cos = _cos_lat(east, geom_kw.get("lat", "lat"))
        east = east * cos
    dudy = partial(
        east,
        y_dim,
        geometry=geometry,
        accuracy=acc_y,
        method=method,
        periodic=y_dim in wrap,
        nan_policy=nan_policy,
        **geom_kw,
    )
    if geometry == "spherical":
        dudy = _over_cos(dudy, cos)
    return _plain(dvdx - dudy, ds[u_name], ds[v_name])


def laplacian(
    da: xr.DataArray,
    *,
    dims: tuple[str, ...] | None = None,
    geometry: Geometry = "cartesian",
    accuracy: int | tuple[int, ...] = 1,
    method: str = "central",
    periodic: Periodic = None,
    nan_policy: NanPolicy = "propagate",
    **geom_kw: Any,
) -> xr.DataArray:
    """Laplacian ``Δf = ∇·∇f``.

    For ``geometry="cartesian"`` this sums direct second-derivative
    stencils (``Σ ∂²f/∂dim²``), which is exact for quadratic fields at
    the default ``accuracy=1`` and contaminates only a single boundary
    ring. An axis too short to host a second-derivative stencil falls
    back to the composed form below, so short axes keep working.

    For ``geometry="spherical"`` it is the form of ``gridax.laplacian``,
    ``[∂²f/∂λ² / cos²φ + ∂/∂φ(cos φ ∂f/∂φ) / cos φ] / R²``, also from
    second-derivative stencils, with the same fallback for a short axis. A
    pole itself is NaN.

    A rectilinear grid composes gradient followed by divergence, also when
    its coordinate is uniform enough to delegate each partial to the
    cartesian backend. There the second derivative is two stacked first-derivative
    stencils, so pass ``accuracy=2`` (or higher) when you need the
    interior to reproduce polynomial fields exactly.

    Args:
        da: Input scalar field.
        dims: Dimensions to differentiate against. Defaults to ``da.dims``
            (``(lon, lat)`` for spherical geometry).
        geometry: ``"cartesian"`` | ``"rectilinear"`` | ``"spherical"``.
        accuracy: Scalar (applied to every dim) or per-dim tuple matching
            the length of ``dims``.
        method: Forwarded to :func:`gridax.analysis.difference`.
        periodic: Dimension name, or sequence of names, to treat as
            wrapping. Must be among the differentiated dims.
        nan_policy: ``"propagate"`` or ``"adaptive"``; see
            :func:`partial`. On the composed (rectilinear) path it is
            applied to both the gradient and the divergence stage, so a
            masked cell costs one halo rather than two.
        **geom_kw: Geometry-specific keyword arguments.

    Returns:
        Unnamed scalar DataArray with the same dims/coords as ``da``.

    Raises:
        ValueError: if ``dims`` resolves to an empty tuple, or for an
            unknown ``geometry``.

    Example:
        ``Δ(x² + y²) = 4``, exact on interior points:

        ```pycon
        >>> import numpy as np
        >>> import xarray as xr
        >>> x = np.linspace(0.0, 3.0, 4)
        >>> X, Y = np.meshgrid(x, x, indexing="xy")
        >>> f = xr.DataArray(
        ...     X**2 + Y**2, dims=("y", "x"), coords={"y": x, "x": x},
        ... )
        >>> lap = laplacian(f, dims=("x", "y"))
        >>> np.unique(lap.values[1:-1, 1:-1])
        array([4.])

        ```
    """
    _sphere_only(geom_kw, "laplacian")
    if dims is None:
        if geometry == "spherical":
            target_dims: tuple[str, ...] = (
                geom_kw.get("lon", "lon"),
                geom_kw.get("lat", "lat"),
            )
        else:
            target_dims = tuple(da.dims)
    else:
        target_dims = tuple(dims)

    if not target_dims:
        raise ValueError("laplacian needs at least one dimension to sum over.")

    per_dim = cartesian._per_dim_accuracy(accuracy, target_dims)
    wrap = _periodic_set(periodic, target_dims)

    if geometry == "cartesian":
        total: xr.DataArray | None = None
        for dim, acc in zip(target_dims, per_dim, strict=True):
            wrapped = dim in wrap
            try:
                second = cartesian.cartesian_partial(
                    da,
                    dim,
                    order=2,
                    accuracy=acc,
                    method=method,
                    periodic=wrapped,
                    nan_policy=nan_policy,
                    **geom_kw,
                )
            except ValueError:
                # The stencil kernel rejects a direct second-derivative stencil when
                # the axis is too short to host one (e.g. two samples). Fall
                # back to the composed two-pass form, which is what this
                # function used before the order=2 fast path existed, so short
                # axes keep working. A ValueError raised for any other reason
                # — missing, non-1-D, or non-uniform coordinate — is raised
                # again by these same calls.
                first = cartesian.cartesian_partial(
                    da,
                    dim,
                    accuracy=acc,
                    method=method,
                    periodic=wrapped,
                    nan_policy=nan_policy,
                    **geom_kw,
                )
                second = cartesian.cartesian_partial(
                    first,
                    dim,
                    accuracy=acc,
                    method=method,
                    periodic=wrapped,
                    nan_policy=nan_policy,
                    **geom_kw,
                )
            total = second if total is None else total + second
        assert total is not None  # narrowed by the empty-dims guard above
        return total.rename(None)

    if geometry == "spherical":
        compact = _spherical_laplacian(
            da,
            target_dims,
            accuracy=per_dim,
            method=method,
            periodic=wrap,
            nan_policy=nan_policy,
            **geom_kw,
        )
        if compact is not None:
            return compact

    grad = gradient(
        da,
        dims=target_dims,
        geometry=geometry,
        accuracy=per_dim,
        method=method,
        periodic=sorted(wrap),  # type: ignore[arg-type]
        nan_policy=nan_policy,
        **geom_kw,
    )
    component_names = tuple(grad.data_vars)
    return divergence(
        grad,
        components=component_names,  # type: ignore[arg-type]
        dims=target_dims,
        geometry=geometry,
        accuracy=per_dim,
        method=method,
        periodic=sorted(wrap),  # type: ignore[arg-type]
        nan_policy=nan_policy,
        **geom_kw,
    )


def _spherical_laplacian(
    da: xr.DataArray,
    dims: tuple[str, ...],
    *,
    accuracy: tuple[int, ...],
    method: str,
    periodic: frozenset[Hashable],
    nan_policy: NanPolicy,
    lon: str = "lon",
    lat: str = "lat",
    radius: float = EARTH_RADIUS,
    ellipsoid: None = None,
    uniform_rtol: float = 1e-6,
) -> xr.DataArray | None:
    """The Laplacian of ``gridax.laplacian`` on a sphere, any accuracy and policy.

    ``∇²f = [∂²f/∂λ² / cos²φ + ∂/∂φ(cos φ ∂f/∂φ) / cos φ] / R²``

    None when the axes cannot host a second-derivative stencil, or are not
    the (lon, lat) pair, which the composed form then reports.
    """
    if sorted(dims) != sorted((lon, lat)):
        return None
    for dim in dims:
        spherical._validate_dim(
            da, dim, periodic=dim in periodic, lon=lon, lat=lat, rtol=uniform_rtol
        )
    acc = dict(zip(dims, accuracy, strict=True))

    def second(values: Any, dim: str, axis: int, step: float) -> Any:
        return cartesian._difference_dispatch(
            values,
            axis=axis,
            step_size=step,
            accuracy=acc[dim],
            method=method,
            derivative=2,
            periodic=dim in periodic,
            nan_policy=nan_policy,
        )

    for dim in dims:
        try:
            second(np.zeros(da.sizes[dim]), dim, 0, 1.0)
        except ValueError:
            return None

    def d2(x: xr.DataArray, dim: str) -> xr.DataArray:
        step = spherical._radian_step(da[dim], rtol=uniform_rtol)
        return x.copy(data=second(x.data, dim, x.get_axis_num(dim), step))

    f = da.astype(np.float64)
    cos = _cos_lat(da, lat)
    # cos φ where f is valid, so the three differences take one stencil
    weight = xr.where(np.isfinite(f), cos, np.nan).transpose(*f.dims)
    # ∂(c ∂f)[j] = (c[j+½] (f[j+1] - f[j]) - c[j-½] (f[j] - f[j-1])) / Δφ²
    #            = ½ (δ²(c f) + c δ²f - f δ²c)[j],  c[j+½] = ½ (c[j] + c[j+1])
    flux = 0.5 * (d2(weight * f, lat) + cos * d2(f, lat) - f * d2(weight, lat))
    zonal = _over_cos(_over_cos(d2(f, lon), cos), cos)
    out = (zonal + _over_cos(flux, cos)) / radius**2
    return _plain(out.transpose(*da.dims), da)
