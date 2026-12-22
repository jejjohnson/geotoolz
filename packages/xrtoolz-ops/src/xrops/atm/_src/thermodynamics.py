"""Thermodynamics of air on pressure levels: potential and virtual temperature,
vertical velocity from ω, and the column water vapour and its transport.

The formulas are geophysix's and the vertical integral diagnostix's; this module
reads the variables by name, turns pressure into Pa and writes the CF attributes.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from geophysix import thermo
from geophysix.constants import STANDARD
from xrproducts.types import Variable, apply_cf_attrs

from xrops.atm._src.vertical import column_integral


_POTENTIAL_TEMPERATURE = Variable(
    name="potential_temperature",
    standard_name="air_potential_temperature",
    long_name="Potential temperature",
    units="K",
)
_VIRTUAL_TEMPERATURE = Variable(
    name="virtual_temperature",
    standard_name="virtual_temperature",
    long_name="Virtual temperature",
    units="K",
)
_VERTICAL_VELOCITY = Variable(
    name="w",
    standard_name="upward_air_velocity",
    long_name="Vertical velocity",
    units="m s-1",
)
_COLUMN_WATER = Variable(
    name="total_column_water",
    standard_name="atmosphere_mass_content_of_water_vapor",
    long_name="Total column water vapour",
    units="kg m-2",
)
_TRANSPORT = {
    axis: Variable(
        name=f"ivt_{axis}",
        standard_name=(
            f"{direction}_atmosphere_water_vapor_transport_across_unit_distance"
        ),
        long_name=f"Vertically integrated {direction} water vapour transport",
        units="kg m-1 s-1",
    )
    for axis, direction in (("u", "eastward"), ("v", "northward"))
}

_IN_PASCALS = {
    "Pa": 1.0,
    "hPa": 100.0,
    "mb": 100.0,
    "mbar": 100.0,
    "millibar": 100.0,
    "millibars": 100.0,
}


def _pascals(pressure: xr.DataArray) -> xr.DataArray:
    """Pressure in Pa, from its ``units``; without any it is in Pa already."""
    units = pressure.attrs.get("units", "Pa")
    if units not in _IN_PASCALS:
        raise ValueError(
            f"Pressure {pressure.name!r} has units {units!r}; expected one of "
            f"{sorted(_IN_PASCALS)}."
        )
    # a level coordinate may be of integers, in hPa
    return (
        pressure.astype(np.result_type(pressure.dtype, np.float32))
        * (_IN_PASCALS[units])
    )


def _add(
    ds: xr.Dataset, like: xr.DataArray, da: xr.DataArray, name: str, cf: Variable
) -> xr.Dataset:
    """``ds`` with ``da`` as ``name``, in the dim order of ``like``."""
    da = da.transpose(*(d for d in like.dims if d in da.dims), ...)
    return ds.assign(
        {name: apply_cf_attrs(da.drop_attrs(deep=False), cf, overwrite=True)}
    )


def potential_temperature(
    ds: xr.Dataset,
    *,
    temperature: str = "temperature",
    pressure: str = "pressure",
    name: str = "potential_temperature",
) -> xr.Dataset:
    """Potential temperature of dry air, ``θ = T (p₀ / p)^κ``, p₀ = 1000 hPa.

    (`geophysix.thermo.potential_temperature`)

    Args:
        ds: Dataset with the temperature and the pressure (which may be the
            level coordinate).
        temperature: Air temperature [K].
        pressure: Pressure, in Pa or in the unit its ``units`` names (hPa,
            mbar).
        name: Name of the output variable.

    Returns:
        ``ds`` with ``name`` added (CF ``air_potential_temperature``, K).

    Raises:
        ValueError: If ``units`` of the pressure is not a known one.
    """
    t = ds[temperature]
    theta = thermo.potential_temperature(t, _pascals(ds[pressure]))
    return _add(ds, t, theta, name, _POTENTIAL_TEMPERATURE)


def virtual_temperature(
    ds: xr.Dataset,
    *,
    temperature: str = "temperature",
    specific_humidity: str = "specific_humidity",
    name: str = "virtual_temperature",
) -> xr.Dataset:
    """Virtual temperature of moist air, ``T_v = T (1 + (1/ε − 1) q)``.

    (`geophysix.thermo.virtual_temperature`; ``1/ε − 1 ≈ 0.608``)

    Args:
        ds: Dataset with the temperature and the humidity.
        temperature: Air temperature [K], or potential temperature for the
            virtual potential temperature.
        specific_humidity: Specific humidity [kg kg⁻¹].
        name: Name of the output variable.

    Returns:
        ``ds`` with ``name`` added (CF ``virtual_temperature``, K).
    """
    t = ds[temperature]
    tv = thermo.virtual_temperature(t, ds[specific_humidity])
    return _add(ds, t, tv, name, _VIRTUAL_TEMPERATURE)


def vertical_velocity_hydrostatic(
    ds: xr.Dataset,
    *,
    omega: str = "omega",
    pressure: str = "pressure",
    temperature: str = "temperature",
    name: str = "w",
) -> xr.Dataset:
    """Vertical velocity from pressure velocity, ``w = −ω / (ρ g)``.

    With ``ρ = p / (R_d T)``, in hydrostatic balance
    (`geophysix.thermo.vertical_velocity`). Rising air has ω < 0 and w > 0.

    Args:
        ds: Dataset with ω, the pressure and the temperature.
        omega: Pressure velocity ω = Dp/Dt [Pa s⁻¹].
        pressure: Pressure, in Pa or in the unit its ``units`` names.
        temperature: Air temperature [K]; the virtual temperature for moist
            air.
        name: Name of the output variable.

    Returns:
        ``ds`` with ``name`` added (CF ``upward_air_velocity``, m s⁻¹).

    Raises:
        ValueError: If ``units`` of the pressure is not a known one.
    """
    om = ds[omega]
    w = thermo.vertical_velocity(om, _pascals(ds[pressure]), ds[temperature])
    return _add(ds, om, w, name, _VERTICAL_VELOCITY)


def _over_mass(da: xr.DataArray, pressure: xr.DataArray, level: str) -> xr.DataArray:
    """``∫ f dp / g`` over the levels, positive for f > 0 in either order."""
    if level not in pressure.dims:
        raise ValueError(f"{pressure.name!r} does not carry the level dim {level!r}")
    # the mass of air above a level, per unit area: m = p / g [kg m⁻²]
    mass = _pascals(pressure) / STANDARD.standard_gravity
    downward = np.sign(
        mass.isel({level: -1}, drop=True) - mass.isel({level: 0}, drop=True)
    )
    return column_integral(da, dim=level, coord=mass) * downward


def total_column_water(
    ds: xr.Dataset,
    *,
    specific_humidity: str = "specific_humidity",
    pressure: str = "pressure",
    level: str = "level",
    name: str = "total_column_water",
) -> xr.Dataset:
    """Water vapour in the column, ``∫ q dp / g``.

    By the trapezoid rule over the levels given
    (`xrops.atm.column_integral`), in either order: nothing is added below
    the lowest or above the highest, and levels under the ground count
    unless their humidity is NaN, which makes the column NaN.

    Args:
        ds: Dataset with the humidity and the pressure (which may be the
            level coordinate).
        specific_humidity: Specific humidity [kg kg⁻¹].
        pressure: Pressure, in Pa or in the unit its ``units`` names.
        level: Vertical dimension.
        name: Name of the output variable.

    Returns:
        ``ds`` with ``name`` added (kg m⁻²: millimetres of water), without
        ``level``.

    Raises:
        ValueError: If the humidity or the pressure lacks ``level``, or if
            ``units`` of the pressure is not a known one.
    """
    q = ds[specific_humidity]
    return _add(ds, q, _over_mass(q, ds[pressure], level), name, _COLUMN_WATER)


def integrated_water_transport(
    ds: xr.Dataset,
    *,
    u: str = "u",
    v: str = "v",
    specific_humidity: str = "specific_humidity",
    pressure: str = "pressure",
    level: str = "level",
    names: tuple[str, str] = ("ivt_u", "ivt_v"),
) -> xr.Dataset:
    """Vertically integrated water vapour transport, ``∫ (q u, q v) dp / g``.

    The vector that marks an atmospheric river; `xrops.atm.wind_speed` gives
    its magnitude. The integral is that of `total_column_water`.

    Args:
        ds: Dataset with the wind, the humidity and the pressure.
        u: Eastward wind [m s⁻¹].
        v: Northward wind [m s⁻¹].
        specific_humidity: Specific humidity [kg kg⁻¹].
        pressure: Pressure, in Pa or in the unit its ``units`` names.
        level: Vertical dimension.
        names: Names of the eastward and the northward output variables.

    Returns:
        ``ds`` with both ``names`` added (kg m⁻¹ s⁻¹), without ``level``.

    Raises:
        ValueError: As `total_column_water`.
    """
    q = ds[specific_humidity]
    out = ds
    for wind, name, cf in zip((u, v), names, _TRANSPORT.values(), strict=True):
        flux = _over_mass(q * ds[wind], ds[pressure], level)
        out = _add(out, q, flux, name, cf)
    return out
