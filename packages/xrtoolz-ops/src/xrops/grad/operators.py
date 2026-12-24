"""The xrops.grad functions as operators (OP-O7).

`Difference` and `Gradient` differentiate every variable they are given;
`Laplacian` does too. `Divergence` and `Curl` read a vector field from named
variables of a Dataset and add the result to it.

Dims are named, steps come from the coordinates, and the stencils are
gridax's (:func:`gridax.analysis.difference`), as geoops's are, so
``xrops.Gradient`` and ``geoops.geom.Gradient2D`` give one set of numbers for
one field (with ``ellipsoid=`` matching geoops's geographic metric).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import xarray as xr

from xrops._src.operator import Operator
from xrops.grad._src.constants import EARTH_RADIUS
from xrops.grad._src.operators import (
    Geometry,
    NanPolicy,
    curl,
    divergence,
    laplacian,
    partial,
)


def _geom_kw(
    geometry: Geometry, lon: str, lat: str, radius: float, ellipsoid: str | None
) -> dict[str, Any]:
    if geometry != "spherical":
        if ellipsoid is not None:
            raise ValueError("ellipsoid= needs geometry='spherical'.")
        return {}
    return {"lon": lon, "lat": lat, "radius": radius, "ellipsoid": ellipsoid}


def _names(value: str | Sequence[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    return (value,) if isinstance(value, str) else tuple(value)


def _per_dim(value: Any) -> Any:
    """A per-dim sequence as a tuple; one value for every dim as it is."""
    return value if isinstance(value, str | int) else tuple(value)


def _sphere_kw(
    geometry: Geometry | Sequence[Geometry], lon: str, lat: str, radius: float
) -> dict[str, Any]:
    if "spherical" not in _names(geometry):
        return {}
    return {"lon": lon, "lat": lat, "radius": radius}


def _each(x: xr.DataArray | xr.Dataset, fn: Any) -> xr.DataArray | xr.Dataset:
    if isinstance(x, xr.Dataset):
        return x.map(fn, keep_attrs=True)
    return fn(x)


class Difference(Operator):
    """The ``derivative``-th partial derivative along one dim.

    Args:
        dim: The dim to differentiate along.
        derivative: The derivative order.
        geometry: ``"cartesian"`` (uniform spacing), ``"rectilinear"``
            (non-uniform 1-D coordinate) or ``"spherical"`` (lon/lat in
            degrees, derivatives per metre).
        accuracy: The accuracy order of the one-sided stencils.
        method: ``"central"``, ``"forward"`` or ``"backward"``.
        periodic: The dim wraps (a global longitude).
        nan_policy: ``"propagate"`` (a NaN costs a halo) or ``"adaptive"``
            (per point, the widest stencil on finite data).
        lon: Longitude coordinate name (spherical).
        lat: Latitude coordinate name (spherical).
        radius: Sphere radius in metres (spherical, the default metric).
        ellipsoid: An ellipsoid name (WGS84, GRS80) for an ellipsoidal metric
            (spherical), as geoops's on a geographic CRS.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> x = np.linspace(0.0, 3.0, 4)
        >>> da = xr.DataArray(x**2, dims="x", coords={"x": x})
        >>> Difference("x")(da).values
        array([1., 2., 4., 5.])
    """

    def __init__(
        self,
        dim: str,
        *,
        derivative: int = 1,
        geometry: Geometry = "cartesian",
        accuracy: int = 1,
        method: str = "central",
        periodic: bool = False,
        nan_policy: NanPolicy = "propagate",
        lon: str = "lon",
        lat: str = "lat",
        radius: float = EARTH_RADIUS,
        ellipsoid: str | None = None,
    ) -> None:
        self.dim = dim
        self.derivative = derivative
        self.geometry = geometry
        self.accuracy = accuracy
        self.method = method
        self.periodic = periodic
        self.nan_policy = nan_policy
        self.lon = lon
        self.lat = lat
        self.radius = radius
        self.ellipsoid = ellipsoid
        _geom_kw(geometry, lon, lat, radius, ellipsoid)

    def _apply(self, x: xr.DataArray | xr.Dataset) -> xr.DataArray | xr.Dataset:
        kw = _geom_kw(self.geometry, self.lon, self.lat, self.radius, self.ellipsoid)

        def one(da: xr.DataArray) -> xr.DataArray:
            return partial(
                da,
                self.dim,
                order=self.derivative,
                geometry=self.geometry,
                accuracy=self.accuracy,
                method=self.method,
                periodic=self.periodic,
                nan_policy=self.nan_policy,
                **kw,
            )

        return _each(x, one)


class Gradient(Operator):
    """The first partial derivatives along ``dims``, stacked on a ``component`` dim.

    The result has a new leading ``component`` dim labelled ``"d/d<dim>"``
    in ``dims`` order; a Dataset gets one per variable.

    Args:
        dims: The dims to differentiate along.
        geometry: As for `Difference`.
        accuracy: The accuracy order of the one-sided stencils.
        method: ``"central"``, ``"forward"`` or ``"backward"``.
        periodic: The dim, or dims, that wrap (a global longitude).
        nan_policy: ``"propagate"`` or ``"adaptive"``.
        lon: Longitude coordinate name (spherical).
        lat: Latitude coordinate name (spherical).
        radius: Sphere radius in metres (spherical).
        ellipsoid: An ellipsoid name (WGS84, GRS80) for an ellipsoidal metric.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> y, x = np.arange(3.0), np.arange(4.0)
        >>> da = xr.DataArray(3.0 * x + 2.0 * y[:, None], dims=("y", "x"),
        ...                   coords={"y": y, "x": x})
        >>> g = Gradient(dims=("y", "x"))(da)
        >>> g.dims, g["component"].values.tolist()
        (('component', 'y', 'x'), ['d/dy', 'd/dx'])
        >>> float(g.sel(component="d/dx").mean()), float(g.sel(component="d/dy").mean())
        (3.0, 2.0)
    """

    def __init__(
        self,
        dims: Sequence[str],
        *,
        geometry: Geometry = "cartesian",
        accuracy: int = 1,
        method: str = "central",
        periodic: str | Sequence[str] = (),
        nan_policy: NanPolicy = "propagate",
        lon: str = "lon",
        lat: str = "lat",
        radius: float = EARTH_RADIUS,
        ellipsoid: str | None = None,
    ) -> None:
        if isinstance(dims, str) or not dims:
            raise ValueError("Gradient needs a sequence of one or more dims.")
        self.dims = tuple(dims)
        self.geometry = geometry
        self.accuracy = accuracy
        self.method = method
        self.periodic = (periodic,) if isinstance(periodic, str) else tuple(periodic)
        self.nan_policy = nan_policy
        self.lon = lon
        self.lat = lat
        self.radius = radius
        self.ellipsoid = ellipsoid
        _geom_kw(geometry, lon, lat, radius, ellipsoid)

    def _apply(self, x: xr.DataArray | xr.Dataset) -> xr.DataArray | xr.Dataset:
        kw = _geom_kw(self.geometry, self.lon, self.lat, self.radius, self.ellipsoid)

        def one(da: xr.DataArray) -> xr.DataArray:
            parts = [
                partial(
                    da,
                    dim,
                    geometry=self.geometry,
                    accuracy=self.accuracy,
                    method=self.method,
                    periodic=dim in self.periodic,
                    nan_policy=self.nan_policy,
                    **kw,
                ).rename(da.name)
                for dim in self.dims
            ]
            labels = [f"d/d{dim}" for dim in self.dims]
            out = xr.concat(parts, dim="component", coords="minimal", join="exact")
            return out.assign_coords(component=labels).assign_attrs(da.attrs)

        return _each(x, one)


class Laplacian(Operator):
    """The Laplacian ``Δf = Σ ∂²f/∂dim²`` over ``dims``.

    A Dataset gets one per variable. The result keeps the name of its input
    and drops its attributes, because the units change.

    Args:
        dims: The dims to sum over; every dim of the field by default, or
            ``(lon, lat)`` for ``geometry="spherical"``.
        geometry: As for `Difference`; the spherical one is a sphere's.
        accuracy: The accuracy order of the stencils, one or one per dim.
        method: ``"central"``, ``"forward"`` or ``"backward"``.
        periodic: The dim, or dims, that wrap (a global longitude).
        nan_policy: ``"propagate"`` or ``"adaptive"``.
        lon: Longitude coordinate name (spherical).
        lat: Latitude coordinate name (spherical).
        radius: Sphere radius in metres (spherical).

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> x = np.linspace(0.0, 3.0, 4)
        >>> da = xr.DataArray(x**2, dims="x", coords={"x": x})
        >>> Laplacian()(da).values
        array([2., 2., 2., 2.])
    """

    def __init__(
        self,
        dims: Sequence[str] | None = None,
        *,
        geometry: Geometry = "cartesian",
        accuracy: int | Sequence[int] = 1,
        method: str = "central",
        periodic: str | Sequence[str] = (),
        nan_policy: NanPolicy = "propagate",
        lon: str = "lon",
        lat: str = "lat",
        radius: float = EARTH_RADIUS,
    ) -> None:
        if isinstance(dims, str) or (dims is not None and not dims):
            raise ValueError("Laplacian needs a sequence of one or more dims, or None.")
        self.dims = None if dims is None else tuple(dims)
        self.geometry = geometry
        self.accuracy = _per_dim(accuracy)
        self.method = method
        self.periodic = _names(periodic)
        self.nan_policy = nan_policy
        self.lon = lon
        self.lat = lat
        self.radius = radius

    def _apply(self, x: xr.DataArray | xr.Dataset) -> xr.DataArray | xr.Dataset:
        def one(da: xr.DataArray) -> xr.DataArray:
            out = laplacian(
                da,
                dims=self.dims,
                geometry=self.geometry,
                accuracy=self.accuracy,
                method=self.method,
                periodic=self.periodic,
                nan_policy=self.nan_policy,
                **_sphere_kw(self.geometry, self.lon, self.lat, self.radius),
            )
            return out.rename(da.name).drop_attrs(deep=False)

        if isinstance(x, xr.Dataset):
            return x.assign({name: one(da) for name, da in x.data_vars.items()})
        return one(x)


class Divergence(Operator):
    """The divergence ``∇·F`` of a vector field held in a Dataset.

    The general form, for any components and dims. `xrops.ocn.Divergence` is
    the one of a horizontal velocity: ``u`` and ``v`` on longitude and
    latitude by default, on gridax's grid.

    Args:
        variables: The components' variable names, paired with ``dims``.
        dims: The dim each component points along.
        geometry: As for `Difference`, one for every dim or one per dim
            (spherical longitude and latitude with a rectilinear depth).
        accuracy: The accuracy order of the stencils, one or one per dim.
        method: ``"central"``, ``"forward"`` or ``"backward"``.
        periodic: The dim, or dims, that wrap (a global longitude).
        nan_policy: ``"propagate"`` or ``"adaptive"``.
        lon: Longitude coordinate name (spherical).
        lat: Latitude coordinate name (spherical).
        radius: Sphere radius in metres (spherical).
        name: Name of the output variable.

    Returns:
        The input Dataset with ``name`` added, without the components'
        attributes, because the units change.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> x = np.arange(3.0)
        >>> ds = xr.Dataset({"fx": ("x", 2.0 * x)}, coords={"x": x})
        >>> Divergence(("fx",), dims=("x",))(ds)["divergence"].values
        array([2., 2., 2.])
    """

    def __init__(
        self,
        variables: Sequence[str],
        *,
        dims: Sequence[str],
        geometry: Geometry | Sequence[Geometry] = "cartesian",
        accuracy: int | Sequence[int] = 1,
        method: str = "central",
        periodic: str | Sequence[str] = (),
        nan_policy: NanPolicy = "propagate",
        lon: str = "lon",
        lat: str = "lat",
        radius: float = EARTH_RADIUS,
        name: str = "divergence",
    ) -> None:
        if isinstance(variables, str) or isinstance(dims, str):
            raise ValueError("Divergence needs a sequence of variables and of dims.")
        if not variables or len(variables) != len(dims):
            raise ValueError(
                f"Divergence needs one dim per variable; got {len(variables)} "
                f"variables and {len(dims)} dims."
            )
        self.variables = tuple(variables)
        self.dims = tuple(dims)
        self.geometry = _per_dim(geometry)
        self.accuracy = _per_dim(accuracy)
        self.method = method
        self.periodic = _names(periodic)
        self.nan_policy = nan_policy
        self.lon = lon
        self.lat = lat
        self.radius = radius
        self.name = name

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        out = divergence(
            ds,
            cast("tuple[str, str]", self.variables),  # it takes any number
            dims=self.dims,
            geometry=self.geometry,
            accuracy=self.accuracy,
            method=self.method,
            periodic=self.periodic,
            nan_policy=self.nan_policy,
            **_sphere_kw(self.geometry, self.lon, self.lat, self.radius),
        )
        return ds.assign({self.name: out.drop_attrs(deep=False)})


class Curl(Operator):
    """The vertical curl ``∂F_y/∂x − ∂F_x/∂y`` of a vector field in a Dataset.

    Of a velocity it is the relative vorticity, which
    `xrops.ocn.RelativeVorticity` computes on gridax's grid with the ocean's
    names and defaults; this is the general form (a wind stress, a flux).

    Args:
        variables: The ``(F_x, F_y)`` variable names.
        dims: The ``(x, y)`` dims they point along.
        geometry: As for `Difference`; the spherical one is a sphere's.
        accuracy: The accuracy order of the stencils, one or one per dim.
        method: ``"central"``, ``"forward"`` or ``"backward"``.
        periodic: The dim, or dims, that wrap (a global longitude).
        nan_policy: ``"propagate"`` or ``"adaptive"``.
        lon: Longitude coordinate name (spherical).
        lat: Latitude coordinate name (spherical).
        radius: Sphere radius in metres (spherical).
        name: Name of the output variable.

    Returns:
        The input Dataset with ``name`` added, without the components'
        attributes, because the units change.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> y, x = np.meshgrid(np.arange(3.0), np.arange(4.0), indexing="ij")
        >>> ds = xr.Dataset({"u": (("y", "x"), -y), "v": (("y", "x"), x)},
        ...                 coords={"y": np.arange(3.0), "x": np.arange(4.0)})
        >>> float(Curl(("u", "v"), dims=("x", "y"))(ds)["curl"].mean())
        2.0
    """

    def __init__(
        self,
        variables: Sequence[str],
        *,
        dims: Sequence[str],
        geometry: Geometry = "cartesian",
        accuracy: int | Sequence[int] = 1,
        method: str = "central",
        periodic: str | Sequence[str] = (),
        nan_policy: NanPolicy = "propagate",
        lon: str = "lon",
        lat: str = "lat",
        radius: float = EARTH_RADIUS,
        name: str = "curl",
    ) -> None:
        if isinstance(variables, str) or isinstance(dims, str):
            raise ValueError("Curl needs a sequence of variables and of dims.")
        if len(variables) != 2 or len(dims) != 2:
            raise ValueError("Curl needs exactly two variables and two dims.")
        self.variables = (variables[0], variables[1])
        self.dims = (dims[0], dims[1])
        self.geometry = geometry
        self.accuracy = _per_dim(accuracy)
        self.method = method
        self.periodic = _names(periodic)
        self.nan_policy = nan_policy
        self.lon = lon
        self.lat = lat
        self.radius = radius
        self.name = name

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        out = curl(
            ds,
            self.variables,
            dims=self.dims,
            geometry=self.geometry,
            accuracy=self.accuracy,
            method=self.method,
            periodic=self.periodic,
            nan_policy=self.nan_policy,
            **_sphere_kw(self.geometry, self.lon, self.lat, self.radius),
        )
        return ds.assign({self.name: out.drop_attrs(deep=False)})


__all__ = ["Curl", "Difference", "Divergence", "Gradient", "Laplacian"]
