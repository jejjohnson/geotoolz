"""Finite-difference operators on rectilinear (non-uniform 1-D) coords.

Each differentiation dimension carries its own 1-D coordinate; spacing
along that coordinate may vary point-to-point. The stencil of each point
is solved for its actual distances (:func:`geoops.geom.difference` with
``coords=``), so it is exact for polynomials of the stencil's degree
however uneven the spacing: 2 for the default centred stencil.

If the coordinate happens to be uniformly spaced we delegate to the
cartesian fast path.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any, Literal, cast

import numpy as np
import xarray as xr
from geoops.geom import difference
from jaxtyping import Float

from xrops.grad._src import cartesian


def _is_uniform(values: np.ndarray, *, rtol: float) -> bool:
    if values.size < 2:
        return False
    diffs = np.diff(values)
    return bool(np.allclose(diffs, diffs[0], rtol=rtol, atol=0.0))


def _difference(
    data: Any,
    coord_values: Float[np.ndarray, " n"],
    *,
    axis: int,
    accuracy: int,
    method: str,
    nan_policy: str,
) -> Any:
    """``df/dx`` against the coordinate, per chunk with its coordinate on dask."""
    dtype = np.result_type(data.dtype, coord_values.dtype, np.float32)

    def on_array(values: Any, coords: Any) -> Any:
        def candidate(method: str, accuracy: int) -> Any:
            return difference(
                values,
                axis=axis,
                coords=coords,
                accuracy=accuracy,
                method=cast("Literal['central', 'forward', 'backward']", method),
            )

        if nan_policy == "adaptive":
            out = cartesian._select_by_finiteness(candidate, values, accuracy=accuracy)
        else:
            out = candidate(method, accuracy)
        return np.asarray(out, dtype=dtype)

    if not cartesian._is_dask(data):
        return on_array(np.asarray(data), coord_values)
    import dask.array as dsa

    shape = [1] * data.ndim
    shape[axis] = coord_values.size
    chunks = tuple(data.chunks[i] if i == axis else (1,) for i in range(data.ndim))
    coord = dsa.broadcast_to(
        dsa.from_array(coord_values.reshape(shape), chunks=chunks),
        data.shape,
        chunks=data.chunks,
    )

    def on_block(block: Any, coord_block: Any) -> Any:
        index: list[Any] = [0] * coord_block.ndim
        index[axis] = slice(None)
        return on_array(block, coord_block[tuple(index)])

    return cartesian._blockwise(
        on_block,
        data,
        coord,
        axis=axis,
        depth=cartesian._reach(derivative=1, accuracy=accuracy),
        dtype=dtype,
    )


def rectilinear_partial(
    da: xr.DataArray,
    dim: str,
    *,
    order: int = 1,
    accuracy: int = 1,
    method: str = "central",
    periodic: bool = False,
    nan_policy: str = "propagate",
    uniform_rtol: float = 1e-6,
) -> xr.DataArray:
    """Partial derivative ``∂da/∂<dim>`` on a non-uniform 1-D coord.

    Args:
        da: Input field with a 1-D coordinate for ``dim``.
        dim: Dimension along which to differentiate.
        order: Derivative order. Only ``1`` is supported on a genuinely
            non-uniform coordinate; a uniform coordinate delegates to
            the cartesian backend, which supports any order.
        accuracy: Stencil accuracy order.
        method: ``"central"`` | ``"forward"`` | ``"backward"``.
        periodic: Treat ``dim`` as wrapping. Only supported when the
            coordinate turns out to be uniform (and therefore delegates
            to the cartesian backend) — see Raises.
        nan_policy: ``"propagate"`` or ``"adaptive"``; see
            :func:`xrops.grad._src.cartesian.cartesian_partial`.
        uniform_rtol: If the coord is uniform within this tolerance, we
            delegate to the cartesian implementation (cheaper and avoids
            solving a stencil per point).

    Returns:
        DataArray with the same dims/coords as ``da``.

    Raises:
        ValueError: if ``dim`` is absent from ``da.dims``, carries no
            coordinate, has fewer than two samples, or is not strictly
            monotonic.
        NotImplementedError: if ``order > 1`` on a non-uniform
            coordinate, or if ``periodic`` is requested for one.
    """
    cartesian._validate_order(order)
    cartesian._validate_nan_policy(nan_policy, method)
    if dim not in da.dims:
        raise ValueError(
            f"Dimension {dim!r} not present on DataArray with dims={da.dims}."
        )
    cartesian._require_coord(da, dim)
    cartesian._require_1d_coord(da[dim])
    coord_values = cartesian._coord_to_float(da[dim].values, name=dim)
    if coord_values.size < 2:
        raise ValueError(
            f"Coordinate {dim!r} has {coord_values.size} sample(s); "
            "need at least 2 to compute a finite-difference step."
        )
    diffs = np.diff(coord_values)
    if not (np.all(diffs > 0) or np.all(diffs < 0)):
        raise ValueError(
            f"Coordinate {dim!r} must be strictly monotonic for "
            "geometry='rectilinear'; found repeated or reversing values "
            f"(min step {float(diffs.min())}, max step {float(diffs.max())}). "
            "Sort or deduplicate the coordinate first."
        )
    if _is_uniform(coord_values, rtol=uniform_rtol):
        return cartesian.cartesian_partial(
            da,
            dim,
            order=order,
            accuracy=accuracy,
            method=method,
            periodic=periodic,
            nan_policy=nan_policy,
            uniform_rtol=uniform_rtol,
        )
    if order > 1:
        raise NotImplementedError(
            f"order={order} is not supported on the non-uniform coordinate "
            f"{dim!r}: only first derivatives are. Use a uniform coordinate "
            "(which delegates to the cartesian backend), or compose "
            "xrops.grad.laplacian for a second derivative."
        )
    if periodic:
        raise NotImplementedError(
            f"periodic=True is not supported on the non-uniform coordinate "
            f"{dim!r}: wrapping the index grid would also have to wrap the "
            "coordinate spacing, which has no single well-defined period "
            "here. Use a uniform coordinate for periodic differentiation."
        )

    axis = da.get_axis_num(dim)
    out = _difference(
        da.data,
        coord_values,
        axis=axis,
        accuracy=accuracy,
        method=method,
        nan_policy=nan_policy,
    )

    return xr.DataArray(
        out,
        dims=da.dims,
        coords={k: da.coords[k] for k in da.coords},
        name=cartesian._output_name(da, dim),
        attrs=dict(da.attrs),
    )


def rectilinear_gradient(
    da: xr.DataArray,
    *,
    dims: tuple[str, ...] | None = None,
    accuracy: int | tuple[int, ...] = 1,
    method: str = "central",
    periodic: frozenset[Hashable] = frozenset(),
    nan_policy: str = "propagate",
    uniform_rtol: float = 1e-6,
) -> xr.Dataset:
    """Gradient ``∇da`` on rectilinear (per-axis) coordinates."""
    target_dims = tuple(da.dims) if dims is None else tuple(dims)
    per_dim = cartesian._per_dim_accuracy(accuracy, target_dims)
    base = da.name or "f"
    out: dict[str, xr.DataArray] = {}
    for dim, acc in zip(target_dims, per_dim, strict=True):
        out[f"d{base}_d{dim}"] = rectilinear_partial(
            da,
            dim,
            accuracy=acc,
            method=method,
            periodic=dim in periodic,
            nan_policy=nan_policy,
            uniform_rtol=uniform_rtol,
        )
    return xr.Dataset(out)
