"""Layer-1 ``Operator`` wrappers around :mod:`xrops.ocn._src`.

Each operator is a thin, configurable adapter over a pure-function physics
primitive: ``__init__`` captures the variable / coordinate names, and
``_apply`` forwards the dataset to the primitive. Operators take an
:class:`xarray.Dataset` and return it augmented with the computed
diagnostic. See :mod:`xrops.ocn._src.kinematics` and
:mod:`xrops.ocn._src.ssh` for the underlying implementations.
"""

from __future__ import annotations

from typing import Any, Literal

import xarray as xr
from geocontracts import SSH, UO, VO, BBox, Variable, apply_cf_attrs
from geophysix.seawater import LINEAR_EOS

from xrops._src.operator import Operator
from xrops.geom import mercator_local_grid
from xrops.ocn._src import (
    basin as _basin,
    fluxes as _fluxes,
    kinematics as _kinematics,
    ssh as _ssh,
    weights as _weights,
)
from xrops.ocn._src.kinematics import Coriolis, Geometry


# ---------- validation -----------------------------------------------------


def _tag(ds: xr.Dataset, variables: dict[str, Variable]) -> xr.Dataset:
    """Put each registry entry's CF attributes on the variable it names."""
    return ds.assign(
        {
            name: apply_cf_attrs(ds[name], variable, overwrite=True)
            for name, variable in variables.items()
        }
    )


class ValidateSSH(Operator):
    """Attach canonical CF metadata to a sea-surface-height field.

    Assigns the attributes of ``geocontracts.SSH`` (``units``,
    ``standard_name``, ``long_name``) to ``variable``. No value checks
    (finiteness, range, shape) are performed.

    Args:
        variable: Name of the sea-surface-height variable to tag.

    Returns:
        The input dataset with ``variable`` CF-tagged.
    """

    def __init__(self, variable: str = "ssh"):
        self.variable = variable

    def _apply(self, ds):
        return _tag(ds, {self.variable: SSH})

    def get_config(self) -> dict[str, Any]:
        return {"variable": self.variable}


class ValidateVelocity(Operator):
    """Attach canonical CF metadata to a horizontal velocity pair ``(u, v)``.

    Assigns the attributes of ``geocontracts.UO`` and ``geocontracts.VO``
    (``units``, ``standard_name``, ``long_name``) to the two components. No
    value checks (finiteness, shape consistency) are performed.

    Args:
        u: Name of the eastward (zonal) velocity variable.
        v: Name of the northward (meridional) velocity variable.

    Returns:
        The input dataset with ``u`` and ``v`` CF-tagged.
    """

    def __init__(self, u: str = "u", v: str = "v"):
        self.u = u
        self.v = v

    def _apply(self, ds):
        return _tag(ds, {self.u: UO, self.v: VO})

    def get_config(self) -> dict[str, Any]:
        return {"u": self.u, "v": self.v}


# ---------- surface fluxes -------------------------------------------------


class NetHeatFlux(Operator):
    """Add the net heat flux into the ocean, the sum of its four parts.

    Wraps :func:`xrops.ocn.net_heat_flux`: in W m-2, positive downward.

    Args:
        variable: Name of the output.
        longwave: Name of the net downward longwave flux.
        shortwave: Name of the net downward shortwave flux.
        latent: Name of the downward latent heat flux.
        sensible: Name of the downward sensible heat flux.

    Returns:
        The input dataset with ``variable`` added.
    """

    def __init__(
        self,
        *,
        variable: str = "qnet",
        longwave: str = "msnlwrf",
        shortwave: str = "msnswrf",
        latent: str = "mslhf",
        sensible: str = "msshf",
    ):
        self.variable = variable
        self.longwave = longwave
        self.shortwave = shortwave
        self.latent = latent
        self.sensible = sensible

    def _apply(self, ds):
        return _fluxes.net_heat_flux(ds, **self.get_config())


# ---------- basin bundle ---------------------------------------------------


class BuildBasinBundle(Operator):
    """Put a sea floor and a forcing on the grid of a basin model.

    Wraps :func:`xrops.ocn.build_basin_bundle`, which describes the steps. The
    grid is made from the arguments, so the recipe of a basin can be kept as YAML.
    Call it with the bathymetry and the forcing.

    Args:
        name: Name of the basin.
        lon_bounds: Western and eastern edge, in degrees.
        lat_bounds: Southern and northern edge, in degrees.
        nx: Number of cells eastward.
        ny: Number of cells northward.
        ref_lat: Latitude of true scale of a Mercator grid in metres
            (`xrops.geom.mercator_local_grid`); ``None`` gives a band of the globe,
            uniform in degrees.
        min_depth: Smallest depth of an ocean cell (m).
        min_wet_fraction: Part of a cell that must be water for it to be ocean.
        min_area_cells: Islands and water bodies with fewer cells are removed.
        remove_spurs: Whether water one cell wide becomes land.
        largest_only: Whether only the largest water body stays.
        coast_fill: How forcing on land is filled, ``"nearest"`` or
            ``"laplacian"``.

    Example:
        >>> build = BuildBasinBundle(
        ...     "med_sea",
        ...     lon_bounds=(-6.0, 36.5),
        ...     lat_bounds=(30.0, 46.0),
        ...     nx=128,
        ...     ny=64,
        ...     ref_lat=38.0,
        ... )
        >>> bundle = build(gebco, era5)  # doctest: +SKIP
    """

    def __init__(
        self,
        name: str,
        *,
        lon_bounds: tuple[float, float],
        lat_bounds: tuple[float, float],
        nx: int,
        ny: int,
        ref_lat: float | None = None,
        min_depth: float = 20.0,
        min_wet_fraction: float = 0.5,
        min_area_cells: int = 4,
        remove_spurs: bool = True,
        largest_only: bool = True,
        coast_fill: _basin.CoastFill = "nearest",
    ):
        self.name = name
        self.lon_bounds = lon_bounds
        self.lat_bounds = lat_bounds
        self.nx = nx
        self.ny = ny
        self.ref_lat = ref_lat
        self.min_depth = min_depth
        self.min_wet_fraction = min_wet_fraction
        self.min_area_cells = min_area_cells
        self.remove_spurs = remove_spurs
        self.largest_only = largest_only
        self.coast_fill = coast_fill

    def _apply(self, bathymetry, forcing):
        options = self.get_config()
        grid = {key: options.pop(key) for key in ("nx", "ny", "ref_lat")}
        box = BBox(*options.pop("lon_bounds"), *options.pop("lat_bounds"))
        if self.ref_lat is None:
            target = _basin.lonlat_grid(box, nx=self.nx, ny=self.ny)
        else:
            target = mercator_local_grid(box, **grid)
        return _basin.build_basin_bundle(bathymetry, forcing, target, **options)


# ---------- relaxation weights ---------------------------------------------


class ComputeWeightMap(Operator):
    """A map of weights from 0 to 1, for nudging a model or damping its edges.

    Wraps :func:`xrops.ocn.compute_weight_map`, which describes the kinds. For
    ``"observation_density"``, call it with the observations and the model grid.

    Args:
        kind: ``"distance_to_coast"``, ``"open_boundary"`` or
            ``"observation_density"``.
        mask: Name of the ocean mask.
        width_km: Width of the ramp from the coast.
        width_cells: Width of the ramp from the open sides, in cells.
        sides: The open sides, among ``"south"``, ``"north"``, ``"west"`` and
            ``"east"``.
        radius_km: Smoothing radius of the observations.
        profile: Shape of the ramps, ``"linear"``, ``"cosine"`` or ``"tanh"``.
        dims: The (x, y) dims of ``mask``.
        geometry: ``"spherical"`` for degrees, ``"cartesian"`` for metres.
    """

    def __init__(
        self,
        kind: _weights.WeightKind,
        *,
        mask: str = "mask",
        width_km: float | None = None,
        width_cells: int | None = None,
        sides: tuple[_weights.Side, ...] = ("south", "north", "west", "east"),
        radius_km: float | None = None,
        profile: _weights.Profile = "cosine",
        dims: tuple[str, str] = ("lon", "lat"),
        geometry: Geometry = "spherical",
    ):
        self.kind = kind
        self.mask = mask
        self.width_km = width_km
        self.width_cells = width_cells
        self.sides = sides
        self.radius_km = radius_km
        self.profile = profile
        self.dims = dims
        self.geometry = geometry

    def _apply(self, ds, grid=None):
        return _weights.compute_weight_map(ds, grid=grid, **self.get_config())


# ---------- SSH composition ------------------------------------------------


class CalculateSSHAlongtrack(Operator):
    """Compose along-track SSH from its altimetry components.

    Reconstructs sea-surface height as ``ssh = sla + mdt − lwe``: filtered
    sea-level anomaly plus the mean dynamic topography, minus an optional
    long-wavelength-error correction.

    Args:
        variable: Name of the output SSH variable to create.
        sla: Name of the (filtered) sea-level-anomaly variable.
        mdt: Name of the mean-dynamic-topography variable.
        lwe: Name of the long-wavelength-error variable to subtract, or
            ``None`` to skip the correction.

    Returns:
        The input dataset with the composed ``variable`` (SSH) added.
    """

    def __init__(
        self,
        variable: str = "ssh",
        sla: str = "sla_filtered",
        mdt: str = "mdt",
        lwe: str | None = "lwe",
    ):
        self.variable = variable
        self.sla = sla
        self.mdt = mdt
        self.lwe = lwe

    def _apply(self, ds):
        return _ssh.calculate_ssh_alongtrack(
            ds,
            variable=self.variable,
            sla=self.sla,
            mdt=self.mdt,
            lwe=self.lwe,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "sla": self.sla,
            "mdt": self.mdt,
            "lwe": self.lwe,
        }


# ---------- kinematic physics ---------------------------------------------


class Streamfunction(Operator):
    """Geostrophic stream function ``ψ = (g / f₀) · η`` from SSH.

    Args:
        variable: Name of the sea-surface-height (η) variable.
        g: Gravitational acceleration (m s⁻²). ``None`` uses the package
            default.
        f0: Reference Coriolis parameter (s⁻¹). ``None`` derives ``f`` from
            latitude on the f-plane reference.

    Returns:
        The input dataset with a ``psi`` stream-function variable (m² s⁻¹).
    """

    def __init__(
        self,
        variable: str = "ssh",
        g: float | None = None,
        f0: float | None = None,
    ):
        self.variable = variable
        self.g = g
        self.f0 = f0

    def _apply(self, ds):
        return _kinematics.streamfunction(
            ds, variable=self.variable, g=self.g, f0=self.f0
        )

    def get_config(self) -> dict[str, Any]:
        return {"variable": self.variable, "g": self.g, "f0": self.f0}


class GeostrophicVelocities(Operator):
    """Geostrophic velocities ``(u_g, v_g)`` from a height field.

    Computes ``u_g = −(g/f) ∂η/∂y`` and ``v_g = (g/f) ∂η/∂x``, on the
    lon/lat sphere by default.

    Args:
        variable: Name of the sea-surface-height (η) variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.
        f: Coriolis parameter. ``None`` derives it from latitude
            (spherical only); otherwise a scalar ``f₀``, an ``(f₀, β)`` /
            ``(f₀, β, y₀)`` β-plane tuple, or a DataArray.

    Returns:
        The input dataset with the geostrophic ``u`` and ``v`` velocity
        variables (m s⁻¹).
    """

    def __init__(
        self,
        variable: str = "ssh",
        *,
        dims: tuple[str, str] = ("lon", "lat"),
        geometry: Geometry = "spherical",
        f: Coriolis = None,
    ):
        self.variable = variable
        self.dims = dims
        self.geometry = geometry
        self.f = f

    def _apply(self, ds):
        return _kinematics.geostrophic_velocities(
            ds,
            variable=self.variable,
            dims=self.dims,
            geometry=self.geometry,
            f=self.f,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "dims": self.dims,
            "geometry": self.geometry,
            "f": self.f,
        }


class CyclogeostrophicVelocities(Operator):
    """Velocities from a height field that also balance their own turning.

    As :class:`GeostrophicVelocities`, with a cyclone slower and an anticyclone
    faster: ``V + κ V² / f = V_g`` along the geostrophic streamlines, of curvature
    κ. See :func:`xrops.ocn.cyclogeostrophic_velocities` for its limits.

    Args:
        variable: Name of the sea-surface-height (η) variable, absolute.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.
        f: Coriolis parameter, as in :class:`GeostrophicVelocities`.
        method: ``"gradient_wind"`` (default), or ``"variational"`` with the
            ``[cyclogeostrophy]`` extra.
        no_solution: What a cell without a balance gets, ``"geostrophic"``
            (default) or ``"nan"``.

    Returns:
        A dataset with ``u`` and ``v`` (m s⁻¹), and ``balanced``.
    """

    def __init__(
        self,
        variable: str = "ssh",
        *,
        dims: tuple[str, str] = ("lon", "lat"),
        geometry: Geometry = "spherical",
        f: Coriolis = None,
        method: Literal["gradient_wind", "variational"] = "gradient_wind",
        no_solution: Literal["geostrophic", "nan"] = "geostrophic",
    ):
        self.variable = variable
        self.dims = dims
        self.geometry = geometry
        self.f = f
        self.method = method
        self.no_solution = no_solution

    def _apply(self, ds):
        return _kinematics.cyclogeostrophic_velocities(ds, **self._arguments())

    def _arguments(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "dims": self.dims,
            "geometry": self.geometry,
            "f": self.f,
            "method": self.method,
            "no_solution": self.no_solution,
        }

    def get_config(self) -> dict[str, Any]:
        return self._arguments()


class _UVOperator(Operator):
    """Shared ``__init__`` / ``get_config`` for ``(u, v)`` velocity operators.

    Args:
        u: Name of the eastward (zonal) velocity variable.
        v: Name of the northward (meridional) velocity variable.
    """

    def __init__(self, u: str = "u", v: str = "v"):
        self.u = u
        self.v = v

    def get_config(self) -> dict[str, Any]:
        return {"u": self.u, "v": self.v}


class _UVGradOperator(_UVOperator):
    """``(u, v)`` operator that differentiates over the horizontal ``dims``.

    Args:
        u: Name of the eastward (x) velocity variable.
        v: Name of the northward (y) velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.
    """

    def __init__(
        self,
        u: str = "u",
        v: str = "v",
        *,
        dims: tuple[str, str] = ("lon", "lat"),
        geometry: Geometry = "spherical",
    ):
        super().__init__(u=u, v=v)
        self.dims = dims
        self.geometry = geometry

    def _kw(self) -> dict[str, Any]:
        return {"u": self.u, "v": self.v, "dims": self.dims, "geometry": self.geometry}

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "dims": self.dims, "geometry": self.geometry}


class KineticEnergy(_UVOperator):
    """Kinetic energy ``KE = ½ (u² + v²)``.

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.

    Returns:
        The input dataset with a ``ke`` variable (m² s⁻²).
    """

    def _apply(self, ds):
        return _kinematics.kinetic_energy(ds, u=self.u, v=self.v)


class RelativeVorticity(_UVGradOperator):
    """Relative (vertical) vorticity ``ζ = ∂v/∂x − ∂u/∂y``.

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.

    Returns:
        The input dataset with a ``vort_r`` variable (s⁻¹).
    """

    def _apply(self, ds):
        return _kinematics.relative_vorticity(ds, **self._kw())


class AbsoluteVorticity(_UVGradOperator):
    """Absolute vorticity ``ζ_a = ζ + f`` (relative plus planetary).

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.
        f: Coriolis parameter. ``None`` derives it from latitude
            (spherical only); otherwise a scalar ``f₀``, an ``(f₀, β)`` /
            ``(f₀, β, y₀)`` β-plane tuple, or a DataArray.

    Returns:
        The input dataset with a ``vort_a`` variable (s⁻¹).
    """

    def __init__(
        self,
        u: str = "u",
        v: str = "v",
        *,
        dims: tuple[str, str] = ("lon", "lat"),
        geometry: Geometry = "spherical",
        f: Coriolis = None,
    ):
        super().__init__(u=u, v=v, dims=dims, geometry=geometry)
        self.f = f

    def _apply(self, ds):
        return _kinematics.absolute_vorticity(ds, **self._kw(), f=self.f)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "f": self.f}


class Divergence(_UVGradOperator):
    """Horizontal divergence ``∇·u = ∂u/∂x + ∂v/∂y``.

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.

    Returns:
        The input dataset with a ``div`` variable (s⁻¹).
    """

    def _apply(self, ds):
        return _kinematics.divergence(ds, **self._kw())


class ShearStrain(_UVGradOperator):
    """Shear strain rate ``S_s = ∂v/∂x + ∂u/∂y``.

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.

    Returns:
        The input dataset with a ``shear_strain`` variable (s⁻¹).
    """

    def _apply(self, ds):
        return _kinematics.shear_strain(ds, **self._kw())


class TensorStrain(_UVGradOperator):
    """Normal (tensor) strain rate ``S_n = ∂u/∂x − ∂v/∂y``.

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.

    Returns:
        The input dataset with a ``tensor_strain`` variable (s⁻¹).
    """

    def _apply(self, ds):
        return _kinematics.tensor_strain(ds, **self._kw())


class StrainMagnitude(_UVGradOperator):
    """Total strain-rate magnitude ``√(S_n² + S_s²)``.

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.

    Returns:
        The input dataset with a ``strain`` variable (s⁻¹).
    """

    def _apply(self, ds):
        return _kinematics.strain_magnitude(ds, **self._kw())


class OkuboWeiss(_UVGradOperator):
    """Okubo–Weiss parameter ``W = S_n² + S_s² − ζ²``.

    Negative ``W`` marks vorticity-dominated (eddy-core) regions; positive
    ``W`` marks strain-dominated regions.

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.

    Returns:
        The input dataset with an ``ow`` variable (s⁻²).
    """

    def _apply(self, ds):
        return _kinematics.okubo_weiss(ds, **self._kw())


class Enstrophy(Operator):
    """Enstrophy ``½ ζ²`` from a relative-vorticity field.

    Args:
        variable: Name of the (relative) vorticity variable to square.

    Returns:
        The input dataset with an ``ens`` variable (s⁻²).
    """

    def __init__(self, variable: str = "vort_r"):
        self.variable = variable

    def _apply(self, ds):
        return _kinematics.enstrophy(ds, variable=self.variable)

    def get_config(self) -> dict[str, Any]:
        return {"variable": self.variable}


class CoriolisNormalized(Operator):
    """Normalise a field by the Coriolis parameter ``f₀``.

    Divides ``variable`` by ``f`` (e.g. to form the Rossby number ``ζ/f``).

    Args:
        variable: Name of the variable to normalise.
        f0: Reference Coriolis parameter (s⁻¹). ``None`` derives ``f`` from
            latitude.

    Returns:
        The input dataset with ``variable`` replaced by ``variable / f``.
    """

    def __init__(self, variable: str, f0: float | None = None):
        self.variable = variable
        self.f0 = f0

    def _apply(self, ds):
        return _kinematics.coriolis_normalized(ds, variable=self.variable, f0=self.f0)

    def get_config(self) -> dict[str, Any]:
        return {"variable": self.variable, "f0": self.f0}


class AgeostrophicVelocities(Operator):
    """Ageostrophic velocities ``(u_a, v_a) = (u, v) − u_g(η)``.

    Subtracts the geostrophic velocities derived from ``variable`` (SSH)
    from the total velocities.

    Args:
        variable: Name of the sea-surface-height (η) variable.
        u: Name of the total eastward velocity variable.
        v: Name of the total northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.
        f: Coriolis parameter. ``None`` derives it from latitude
            (spherical only); otherwise a scalar ``f₀``, an ``(f₀, β)`` /
            ``(f₀, β, y₀)`` β-plane tuple, or a DataArray.

    Returns:
        The input dataset with ``u_a`` and ``v_a`` ageostrophic-velocity
        variables (m s⁻¹).
    """

    def __init__(
        self,
        variable: str = "ssh",
        u: str = "u",
        v: str = "v",
        *,
        dims: tuple[str, str] = ("lon", "lat"),
        geometry: Geometry = "spherical",
        f: Coriolis = None,
    ):
        self.variable = variable
        self.u = u
        self.v = v
        self.dims = dims
        self.geometry = geometry
        self.f = f

    def _apply(self, ds):
        return _kinematics.ageostrophic_velocities(
            ds,
            variable=self.variable,
            u=self.u,
            v=self.v,
            dims=self.dims,
            geometry=self.geometry,
            f=self.f,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "u": self.u,
            "v": self.v,
            "dims": self.dims,
            "geometry": self.geometry,
            "f": self.f,
        }


class Advection(Operator):
    """Tracer advection ``−u·∇c``, on the lon/lat sphere by default.

    Args:
        scalar: Name of the advected tracer variable ``c``.
        components: Names of the velocity components — ``(u, v)`` for the
            horizontal form, or ``(u, v, w)`` to include the vertical
            term ``−w ∂c/∂z``.
        dim: Spatial dimension names the gradient is taken over:
            ``(lon, lat)``, optionally plus a vertical dim such as
            ``"depth"``, which is differentiated as a rectilinear axis.
        geometry: Geometry of the horizontal pair — ``"spherical"``
            (default, requires ``lon``/``lat``), ``"cartesian"`` or
            ``"rectilinear"``.

    Returns:
        The input dataset with a ``<scalar>_advection`` tendency variable
        added.
    """

    def __init__(
        self,
        scalar: str,
        components: tuple[str, ...] = ("u", "v"),
        dim: tuple[str, ...] = ("lon", "lat"),
        *,
        geometry: Geometry = "spherical",
    ):
        self.scalar = scalar
        self.components = components
        self.dim = dim
        self.geometry = geometry

    def _apply(self, ds):
        return _kinematics.advection(
            ds,
            scalar=self.scalar,
            components=self.components,
            dims=self.dim,
            geometry=self.geometry,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "scalar": self.scalar,
            "components": self.components,
            "dim": self.dim,
            "geometry": self.geometry,
        }


class ShearVorticity(_UVGradOperator):
    """Along-flow shear component of the relative vorticity.

    The part of ``ζ`` due to cross-stream changes in flow speed (as opposed
    to streamline curvature).

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.

    Returns:
        The input dataset with a ``vort_shear`` variable (s⁻¹).
    """

    def _apply(self, ds):
        return _kinematics.shear_vorticity(ds, **self._kw())


class CurvatureVorticity(_UVGradOperator):
    """Cross-flow curvature component of the relative vorticity.

    The part of ``ζ`` due to streamline curvature; ``vort_shear`` and
    ``vort_curv`` sum to the relative vorticity ``vort_r``.

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.

    Returns:
        The input dataset with a ``vort_curv`` variable (s⁻¹).
    """

    def _apply(self, ds):
        return _kinematics.curvature_vorticity(ds, **self._kw())


class Frontogenesis(Operator):
    """Petterssen 2-D kinematic frontogenesis of a scalar.

    The rate of change of the horizontal gradient magnitude of ``scalar``
    following the flow; positive values indicate front sharpening.

    Args:
        scalar: Name of the tracer variable (e.g. temperature).
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.

    Returns:
        The input dataset with a ``<scalar>_frontogenesis`` variable.
    """

    def __init__(
        self,
        scalar: str,
        u: str = "u",
        v: str = "v",
        *,
        dims: tuple[str, str] = ("lon", "lat"),
        geometry: Geometry = "spherical",
    ):
        self.scalar = scalar
        self.u = u
        self.v = v
        self.dims = dims
        self.geometry = geometry

    def _apply(self, ds):
        return _kinematics.frontogenesis(
            ds,
            scalar=self.scalar,
            u=self.u,
            v=self.v,
            dims=self.dims,
            geometry=self.geometry,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "scalar": self.scalar,
            "u": self.u,
            "v": self.v,
            "dims": self.dims,
            "geometry": self.geometry,
        }


class PotentialVorticityBarotropic(Operator):
    """Single-layer barotropic potential vorticity ``(ζ + f) / h``.

    Args:
        height: Name of the layer-thickness (h) variable.
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        dims: ``(x_dim, y_dim)`` horizontal dims. Default ``("lon", "lat")``.
        geometry: ``"spherical"`` (default), ``"cartesian"`` or
            ``"rectilinear"``.
        f: Coriolis parameter. ``None`` derives it from latitude
            (spherical only); otherwise a scalar ``f₀``, an ``(f₀, β)`` /
            ``(f₀, β, y₀)`` β-plane tuple, or a DataArray.

    Returns:
        The input dataset with a ``pv_barotropic`` variable (m⁻¹ s⁻¹).
    """

    def __init__(
        self,
        height: str = "h",
        u: str = "u",
        v: str = "v",
        *,
        dims: tuple[str, str] = ("lon", "lat"),
        geometry: Geometry = "spherical",
        f: Coriolis = None,
    ):
        self.height = height
        self.u = u
        self.v = v
        self.dims = dims
        self.geometry = geometry
        self.f = f

    def _apply(self, ds):
        return _kinematics.potential_vorticity_barotropic(
            ds,
            height=self.height,
            u=self.u,
            v=self.v,
            dims=self.dims,
            geometry=self.geometry,
            f=self.f,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "height": self.height,
            "u": self.u,
            "v": self.v,
            "dims": self.dims,
            "geometry": self.geometry,
            "f": self.f,
        }


class VelocityMagnitude(Operator):
    """Velocity magnitude ``|U| = √(u² + v² [+ w²])``.

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.
        w: Name of the vertical velocity variable, or ``None`` for the
            horizontal-only magnitude.

    Returns:
        The input dataset with a ``speed`` variable (m s⁻¹).
    """

    def __init__(self, u: str = "u", v: str = "v", w: str | None = None):
        self.u = u
        self.v = v
        self.w = w

    def _apply(self, ds):
        return _kinematics.velocity_magnitude(ds, u=self.u, v=self.v, w=self.w)

    def get_config(self) -> dict[str, Any]:
        return {"u": self.u, "v": self.v, "w": self.w}


class HorizontalVelocityMagnitude(_UVOperator):
    """Horizontal current speed ``√(u² + v²)``.

    Args:
        u: Name of the eastward velocity variable.
        v: Name of the northward velocity variable.

    Returns:
        The input dataset with a ``speed`` variable (m s⁻¹).
    """

    def _apply(self, ds):
        return _kinematics.horizontal_velocity_magnitude(ds, u=self.u, v=self.v)


class EddyKineticEnergy(Operator):
    """Eddy kinetic energy ``EKE = ½ (u'² + v'²)`` from velocity anomalies.

    Args:
        u_anom: Name of the eastward velocity-anomaly variable ``u'``.
        v_anom: Name of the northward velocity-anomaly variable ``v'``.

    Returns:
        The input dataset with an ``eke`` variable (m² s⁻²).
    """

    def __init__(self, u_anom: str = "u_anom", v_anom: str = "v_anom"):
        self.u_anom = u_anom
        self.v_anom = v_anom

    def _apply(self, ds):
        return _kinematics.eddy_kinetic_energy(
            ds, u_anom=self.u_anom, v_anom=self.v_anom
        )

    def get_config(self) -> dict[str, Any]:
        return {"u_anom": self.u_anom, "v_anom": self.v_anom}


class BruntVaisalaFrequency(Operator):
    """Squared Brunt–Väisälä (buoyancy) frequency ``N² = −(g/ρ₀) ∂ρ/∂z``.

    Args:
        density: Name of the (potential) density variable ``ρ``.
        depth: Name of the vertical coordinate variable.
        rho0: Reference density ``ρ₀`` (kg m⁻³).
        g: Gravitational acceleration (m s⁻²). ``None`` uses the package
            default.
        positive: Orientation of ``depth`` — ``"down"`` (depth increases
            downward) or ``"up"``.

    Returns:
        The input dataset with an ``n_squared`` variable (s⁻²).
    """

    def __init__(
        self,
        density: str = "rho",
        depth: str = "depth",
        rho0: float = LINEAR_EOS.reference_density,
        g: float | None = None,
        positive: str = "down",
    ):
        self.density = density
        self.depth = depth
        self.rho0 = rho0
        self.g = g
        self.positive = positive

    def _apply(self, ds):
        return _kinematics.brunt_vaisala_frequency(
            ds,
            density=self.density,
            depth=self.depth,
            rho0=self.rho0,
            g=self.g,
            positive=self.positive,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "density": self.density,
            "depth": self.depth,
            "rho0": self.rho0,
            "g": self.g,
            "positive": self.positive,
        }


class LapseRate(Operator):
    """Vertical lapse rate ``Γ = −∂T/∂z`` (z positive upward).

    Args:
        temperature: Name of the temperature variable.
        depth: Name of the vertical coordinate variable.
        positive: Orientation of ``depth`` — ``"down"`` (depth increases
            downward) or ``"up"``.

    Returns:
        The input dataset with a ``lapse_rate`` variable (K m⁻¹).
    """

    def __init__(
        self,
        temperature: str = "T",
        depth: str = "depth",
        positive: str = "down",
    ):
        self.temperature = temperature
        self.depth = depth
        self.positive = positive

    def _apply(self, ds):
        return _kinematics.lapse_rate(
            ds,
            temperature=self.temperature,
            depth=self.depth,
            positive=self.positive,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "depth": self.depth,
            "positive": self.positive,
        }


class MixedLayerDepth(Operator):
    """Mixed-layer depth via the de Boyer Montégut density threshold.

    Finds the depth at which density first exceeds the ``reference_depth``
    value by ``threshold`` (kg m⁻³).

    Args:
        density: Name of the (potential) density variable.
        depth: Name of the vertical coordinate variable.
        reference_depth: Near-surface reference depth (m) the threshold is
            measured from.
        threshold: Density increase defining the mixed-layer base
            (kg m⁻³).

    Returns:
        The input dataset with an ``mld`` variable (m).
    """

    def __init__(
        self,
        density: str = "rho",
        depth: str = "depth",
        reference_depth: float = 10.0,
        threshold: float = 0.03,
    ):
        self.density = density
        self.depth = depth
        self.reference_depth = reference_depth
        self.threshold = threshold

    def _apply(self, ds):
        return _kinematics.mixed_layer_depth(
            ds,
            density=self.density,
            depth=self.depth,
            reference_depth=self.reference_depth,
            threshold=self.threshold,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "density": self.density,
            "depth": self.depth,
            "reference_depth": self.reference_depth,
            "threshold": self.threshold,
        }


__all__ = [
    "AbsoluteVorticity",
    "Advection",
    "AgeostrophicVelocities",
    "BruntVaisalaFrequency",
    "CalculateSSHAlongtrack",
    "CoriolisNormalized",
    "CurvatureVorticity",
    "Divergence",
    "EddyKineticEnergy",
    "Enstrophy",
    "Frontogenesis",
    "GeostrophicVelocities",
    "HorizontalVelocityMagnitude",
    "KineticEnergy",
    "LapseRate",
    "MixedLayerDepth",
    "NetHeatFlux",
    "OkuboWeiss",
    "PotentialVorticityBarotropic",
    "RelativeVorticity",
    "ShearStrain",
    "ShearVorticity",
    "StrainMagnitude",
    "Streamfunction",
    "TensorStrain",
    "ValidateSSH",
    "ValidateVelocity",
    "VelocityMagnitude",
]
