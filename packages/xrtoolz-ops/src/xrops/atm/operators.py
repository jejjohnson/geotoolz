"""Layer-1 ``Operator`` wrappers around :mod:`xrops.atm._src`.

Each operator is a thin, configurable adapter over a pure-function
primitive: ``__init__`` captures the variable / coordinate names, and
``_apply`` forwards the dataset to the primitive. Operators take an
:class:`xarray.Dataset` and return it augmented with the computed
diagnostic. See :mod:`xrops.atm._src.wind` and
:mod:`xrops.atm._src.vertical` for the underlying implementations.
"""

from __future__ import annotations

from typing import Any, Literal

import xarray as xr

from xrops._src.operator import Operator
from xrops.atm._src import (
    thermodynamics as _thermodynamics,
    vertical as _vertical,
    wind as _wind,
)


# ---------- wind -----------------------------------------------------------


class WindSpeed(Operator):
    """Horizontal wind speed ``sqrt(u² + v²)``.

    Args:
        u: Name of the eastward wind component.
        v: Name of the northward wind component.
        name: Name of the output variable.

    Returns:
        The input dataset with ``name`` added.
    """

    def __init__(self, u: str = "u", v: str = "v", name: str = "wind_speed"):
        self.u = u
        self.v = v
        self.name = name

    def _apply(self, ds):
        return _wind.wind_speed(ds, u=self.u, v=self.v, name=self.name)

    def get_config(self) -> dict[str, Any]:
        return {"u": self.u, "v": self.v, "name": self.name}


class WindDirection(Operator):
    """Wind direction in degrees clockwise from north.

    Meteorological ``"from"`` bearing by default,
    ``θ = (270° − atan2(v, u)) mod 360°``; ``convention="to"`` adds 180°.

    Args:
        u: Name of the eastward wind component.
        v: Name of the northward wind component.
        name: Name of the output variable.
        convention: ``"from"`` or ``"to"``.

    Returns:
        The input dataset with ``name`` added.
    """

    def __init__(
        self,
        u: str = "u",
        v: str = "v",
        name: str = "wind_direction",
        convention: Literal["from", "to"] = "from",
    ):
        self.u = u
        self.v = v
        self.name = name
        self.convention = convention

    def _apply(self, ds):
        return _wind.wind_direction(
            ds, u=self.u, v=self.v, name=self.name, convention=self.convention
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "u": self.u,
            "v": self.v,
            "name": self.name,
            "convention": self.convention,
        }


class WindComponents(Operator):
    """Eastward / northward components from speed and direction.

    Inverse of :class:`WindSpeed` + :class:`WindDirection`:
    ``u = −|V| sin θ``, ``v = −|V| cos θ`` for a ``"from"`` bearing.

    Args:
        speed: Name of the wind-speed variable.
        direction: Name of the direction variable (degrees from north).
        convention: Whether ``direction`` is a ``"from"`` or ``"to"`` bearing.
        u: Name of the eastward output component.
        v: Name of the northward output component.

    Returns:
        The input dataset with ``u`` and ``v`` added.
    """

    def __init__(
        self,
        speed: str = "wind_speed",
        direction: str = "wind_direction",
        convention: Literal["from", "to"] = "from",
        u: str = "u",
        v: str = "v",
    ):
        self.speed = speed
        self.direction = direction
        self.convention = convention
        self.u = u
        self.v = v

    def _apply(self, ds):
        return _wind.wind_components(
            ds,
            speed=self.speed,
            direction=self.direction,
            convention=self.convention,
            u=self.u,
            v=self.v,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "speed": self.speed,
            "direction": self.direction,
            "convention": self.convention,
            "u": self.u,
            "v": self.v,
        }


# ---------- vertical -------------------------------------------------------


class ColumnIntegral(Operator):
    """Integrate a variable along its vertical coordinate, by the trapezoid rule.

    See :func:`xrops.atm.column_integral`.

    Args:
        variable: Name of the variable to integrate.
        dim: Vertical dimension.
        coord: Name of the coordinate locating the levels, or ``None`` for
            the index coordinate on ``dim``.
        name: Name of the output variable; defaults to
            ``f"{variable}_column"``.

    Returns:
        The input dataset with ``name`` added (``dim`` reduced away).
    """

    def __init__(
        self,
        variable: str,
        *,
        dim: str = "z",
        coord: str | None = None,
        name: str | None = None,
    ):
        self.variable = variable
        self.dim = dim
        self.coord = coord
        # ``name`` is the output variable here, and pipekit's display name too;
        # pipekit types its setter ``str``, so ``None`` (the default name) needs this
        self.name = name  # ty: ignore[invalid-assignment]

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        name = self.name if self.name is not None else f"{self.variable}_column"
        out = ds.copy()
        out[name] = _vertical.column_integral(
            ds[self.variable], dim=self.dim, coord=self.coord
        )
        return out

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "dim": self.dim,
            "coord": self.coord,
            "name": self.name,
        }


class HypsometricHeight(Operator):
    """Geopotential height of pressure levels (hypsometric equation).

    ``z_{k+1} = z_k + (R_d T̄_v / g) ln(p_k / p_{k+1})`` integrated upward
    from the surface. See :func:`xrops.atm.hypsometric_height`.

    Args:
        pressure: Pressure per level.
        temperature: Air temperature per level [K].
        specific_humidity: Optional specific humidity for ``T_v``.
        surface_pressure: Surface pressure.
        surface_height: Optional terrain height added to every level.
        level: Vertical dimension.
        name: Name of the output variable.

    Returns:
        The input dataset with ``name`` added.
    """

    def __init__(
        self,
        pressure: str = "pressure",
        temperature: str = "temperature",
        specific_humidity: str | None = None,
        surface_pressure: str = "sp",
        surface_height: str | None = None,
        level: str = "level",
        name: str = "height",
    ):
        self.pressure = pressure
        self.temperature = temperature
        self.specific_humidity = specific_humidity
        self.surface_pressure = surface_pressure
        self.surface_height = surface_height
        self.level = level
        self.name = name

    def _apply(self, ds):
        return _vertical.hypsometric_height(
            ds,
            pressure=self.pressure,
            temperature=self.temperature,
            specific_humidity=self.specific_humidity,
            surface_pressure=self.surface_pressure,
            surface_height=self.surface_height,
            level=self.level,
            name=self.name,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "pressure": self.pressure,
            "temperature": self.temperature,
            "specific_humidity": self.specific_humidity,
            "surface_pressure": self.surface_pressure,
            "surface_height": self.surface_height,
            "level": self.level,
            "name": self.name,
        }


class PBLHeightBulkRichardson(Operator):
    """Boundary-layer height from the bulk Richardson number.

    First height where ``Ri_b = g (θ_v − θ_{v,s}) (z − z_s) / (θ_{v,s}
    (u² + v²))`` reaches ``ri_crit``, interpolated between levels; NaN
    when no level crosses. See
    :func:`xrops.atm.pbl_height_bulk_richardson`.

    Args:
        theta_v: Virtual potential temperature per level [K].
        u: Eastward wind per level.
        v: Northward wind per level.
        height: Height above ground per level [m].
        ri_crit: Critical bulk Richardson number.
        level: Vertical dimension.
        name: Name of the output variable.

    Returns:
        The input dataset with ``name`` added (``level`` reduced away).
    """

    def __init__(
        self,
        theta_v: str,
        u: str = "u",
        v: str = "v",
        height: str = "z_agl",
        ri_crit: float = 0.25,
        level: str = "level",
        name: str = "pbl_height",
    ):
        self.theta_v = theta_v
        self.u = u
        self.v = v
        self.height = height
        self.ri_crit = ri_crit
        self.level = level
        self.name = name

    def _apply(self, ds):
        return _vertical.pbl_height_bulk_richardson(
            ds,
            theta_v=self.theta_v,
            u=self.u,
            v=self.v,
            height=self.height,
            ri_crit=self.ri_crit,
            level=self.level,
            name=self.name,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "theta_v": self.theta_v,
            "u": self.u,
            "v": self.v,
            "height": self.height,
            "ri_crit": self.ri_crit,
            "level": self.level,
            "name": self.name,
        }


# ---------- thermodynamics -------------------------------------------------


class PotentialTemperature(Operator):
    """Potential temperature of dry air, ``θ = T (p₀ / p)^κ``.

    See :func:`xrops.atm.potential_temperature`.

    Args:
        temperature: Air temperature [K].
        pressure: Pressure, in Pa or in the unit its ``units`` names.
        name: Name of the output variable.

    Returns:
        The input dataset with ``name`` added.
    """

    def __init__(
        self,
        *,
        temperature: str = "temperature",
        pressure: str = "pressure",
        name: str = "potential_temperature",
    ) -> None:
        self.temperature = temperature
        self.pressure = pressure
        self.name = name

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return _thermodynamics.potential_temperature(
            ds,
            temperature=self.temperature,
            pressure=self.pressure,
            name=self.name,
        )


class EquivalentPotentialTemperature(Operator):
    """Equivalent potential temperature θ_e of moist air, by Bolton (1980).

    See :func:`xrops.atm.equivalent_potential_temperature`.

    Args:
        temperature: Air temperature [K].
        pressure: Pressure, in Pa or in the unit its ``units`` names.
        dew_point: Dew-point temperature [K].
        name: Name of the output variable.

    Returns:
        The input dataset with ``name`` added.
    """

    def __init__(
        self,
        *,
        temperature: str = "temperature",
        pressure: str = "pressure",
        dew_point: str = "dew_point",
        name: str = "equivalent_potential_temperature",
    ) -> None:
        self.temperature = temperature
        self.pressure = pressure
        self.dew_point = dew_point
        self.name = name

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return _thermodynamics.equivalent_potential_temperature(
            ds,
            temperature=self.temperature,
            pressure=self.pressure,
            dew_point=self.dew_point,
            name=self.name,
        )


class SaturationVapourPressure(Operator):
    """Saturation vapour pressure over liquid water [Pa], by Bolton (1980).

    See :func:`xrops.atm.saturation_vapour_pressure`.

    Args:
        temperature: Air temperature [K], or the dew point.
        name: Name of the output variable.

    Returns:
        The input dataset with ``name`` added.
    """

    def __init__(
        self,
        *,
        temperature: str = "temperature",
        name: str = "saturation_vapour_pressure",
    ) -> None:
        self.temperature = temperature
        self.name = name

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return _thermodynamics.saturation_vapour_pressure(
            ds, temperature=self.temperature, name=self.name
        )


class RelativeHumidity(Operator):
    """Relative humidity over liquid water, ``RH = e(q, p) / e_s(T)``.

    See :func:`xrops.atm.relative_humidity`.

    Args:
        specific_humidity: Specific humidity [kg kg⁻¹].
        pressure: Pressure, in Pa or in the unit its ``units`` names.
        temperature: Air temperature [K].
        name: Name of the output variable.

    Returns:
        The input dataset with ``name`` added, a fraction.
    """

    def __init__(
        self,
        *,
        specific_humidity: str = "specific_humidity",
        pressure: str = "pressure",
        temperature: str = "temperature",
        name: str = "relative_humidity",
    ) -> None:
        self.specific_humidity = specific_humidity
        self.pressure = pressure
        self.temperature = temperature
        self.name = name

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return _thermodynamics.relative_humidity(
            ds,
            specific_humidity=self.specific_humidity,
            pressure=self.pressure,
            temperature=self.temperature,
            name=self.name,
        )


class VirtualTemperature(Operator):
    """Virtual temperature of moist air, ``T_v = T (1 + (1/ε − 1) q)``.

    See :func:`xrops.atm.virtual_temperature`.

    Args:
        temperature: Air temperature [K].
        specific_humidity: Specific humidity [kg kg⁻¹].
        name: Name of the output variable.

    Returns:
        The input dataset with ``name`` added.
    """

    def __init__(
        self,
        *,
        temperature: str = "temperature",
        specific_humidity: str = "specific_humidity",
        name: str = "virtual_temperature",
    ) -> None:
        self.temperature = temperature
        self.specific_humidity = specific_humidity
        self.name = name

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return _thermodynamics.virtual_temperature(
            ds,
            temperature=self.temperature,
            specific_humidity=self.specific_humidity,
            name=self.name,
        )


class VerticalVelocityHydrostatic(Operator):
    """Vertical velocity from pressure velocity, ``w = −ω / (ρ g)``.

    See :func:`xrops.atm.vertical_velocity_hydrostatic`.

    Args:
        omega: Pressure velocity [Pa s⁻¹].
        pressure: Pressure, in Pa or in the unit its ``units`` names.
        temperature: Air temperature [K].
        name: Name of the output variable.

    Returns:
        The input dataset with ``name`` added.
    """

    def __init__(
        self,
        *,
        omega: str = "omega",
        pressure: str = "pressure",
        temperature: str = "temperature",
        name: str = "w",
    ) -> None:
        self.omega = omega
        self.pressure = pressure
        self.temperature = temperature
        self.name = name

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return _thermodynamics.vertical_velocity_hydrostatic(
            ds,
            omega=self.omega,
            pressure=self.pressure,
            temperature=self.temperature,
            name=self.name,
        )


class TotalColumnWater(Operator):
    """Water vapour in the column, ``∫ q dp / g`` [kg m⁻²].

    See :func:`xrops.atm.total_column_water`.

    Args:
        specific_humidity: Specific humidity [kg kg⁻¹].
        pressure: Pressure, in Pa or in the unit its ``units`` names.
        level: Vertical dimension.
        name: Name of the output variable.

    Returns:
        The input dataset with ``name`` added (``level`` reduced away).
    """

    def __init__(
        self,
        *,
        specific_humidity: str = "specific_humidity",
        pressure: str = "pressure",
        level: str = "level",
        name: str = "total_column_water",
    ) -> None:
        self.specific_humidity = specific_humidity
        self.pressure = pressure
        self.level = level
        self.name = name

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return _thermodynamics.total_column_water(
            ds,
            specific_humidity=self.specific_humidity,
            pressure=self.pressure,
            level=self.level,
            name=self.name,
        )


class IntegratedWaterTransport(Operator):
    """Integrated water vapour transport, ``∫ (q u, q v) dp / g``.

    See :func:`xrops.atm.integrated_water_transport`.

    Args:
        u: Eastward wind [m s⁻¹].
        v: Northward wind [m s⁻¹].
        specific_humidity: Specific humidity [kg kg⁻¹].
        pressure: Pressure, in Pa or in the unit its ``units`` names.
        level: Vertical dimension.
        names: Names of the eastward and the northward output variables.

    Returns:
        The input dataset with both ``names`` added (``level`` reduced away).
    """

    def __init__(
        self,
        *,
        u: str = "u",
        v: str = "v",
        specific_humidity: str = "specific_humidity",
        pressure: str = "pressure",
        level: str = "level",
        names: tuple[str, str] = ("ivt_u", "ivt_v"),
    ) -> None:
        self.u = u
        self.v = v
        self.specific_humidity = specific_humidity
        self.pressure = pressure
        self.level = level
        self.names = (names[0], names[1])

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return _thermodynamics.integrated_water_transport(
            ds,
            u=self.u,
            v=self.v,
            specific_humidity=self.specific_humidity,
            pressure=self.pressure,
            level=self.level,
            names=self.names,
        )
