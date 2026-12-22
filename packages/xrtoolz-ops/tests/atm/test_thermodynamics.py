"""Thermodynamics on pressure levels (#692)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from geophysix.constants import H2O, STANDARD

from xrops import atm


G = STANDARD.standard_gravity
R_D = STANDARD.dry_air_gas_constant
LEVELS = np.array([1000, 925, 850, 700, 500, 300, 200])  # hPa


@pytest.fixture
def era5() -> xr.Dataset:
    """Reanalysis-like fields on (time, level, lon), with integer levels in hPa."""
    rng = np.random.default_rng(0)
    shape = (2, LEVELS.size, 3)
    dims = ("time", "level", "lon")
    return xr.Dataset(
        {
            "temperature": (dims, rng.uniform(220, 300, shape), {"units": "K"}),
            "specific_humidity": (dims, rng.uniform(0, 0.015, shape)),
            "omega": (dims, rng.normal(size=shape), {"units": "Pa s**-1"}),
            "u": (dims, rng.normal(size=shape)),
            "v": (dims, rng.normal(size=shape)),
        },
        coords={"level": ("level", LEVELS, {"units": "hPa"}), "lon": [0, 1, 2]},
    )


def _column(ds: xr.Dataset) -> xr.DataArray:
    return xr.DataArray(ds["level"].values * 100.0, dims="level")


def test_potential_temperature(era5) -> None:
    out = atm.potential_temperature(era5, pressure="level")
    theta = out["potential_temperature"]
    want = era5["temperature"] * (1e5 / _column(era5)) ** STANDARD.kappa
    np.testing.assert_allclose(theta, want, rtol=1e-13)
    assert theta.dims == era5["temperature"].dims
    assert theta.attrs["standard_name"] == "air_potential_temperature"
    assert theta.attrs["units"] == "K"
    # at 1000 hPa it is T itself, and the input is as it was
    np.testing.assert_allclose(
        theta.sel(level=1000), era5["temperature"].sel(level=1000)
    )
    assert "potential_temperature" not in era5


def test_virtual_temperature(era5) -> None:
    out = atm.virtual_temperature(era5)["virtual_temperature"]
    excess = STANDARD.dry_air_molar_mass / H2O.molar_mass - 1.0
    want = era5["temperature"] * (1.0 + excess * era5["specific_humidity"])
    np.testing.assert_allclose(out, want, rtol=1e-13)


def test_saturation_vapour_pressure(era5) -> None:
    out = atm.saturation_vapour_pressure(era5)["saturation_vapour_pressure"]
    celsius = era5["temperature"] - 273.15
    want = 611.2 * np.exp(17.67 * celsius / (celsius + 243.5))
    np.testing.assert_allclose(out, want, rtol=1e-13)
    assert out.attrs["units"] == "Pa"


def test_relative_humidity(era5) -> None:
    out = atm.relative_humidity(era5, pressure="level")["relative_humidity"]
    q, eps = era5["specific_humidity"], H2O.molar_mass / STANDARD.dry_air_molar_mass
    vapour = q * _column(era5) / (eps + (1.0 - eps) * q)
    e_s = atm.saturation_vapour_pressure(era5)["saturation_vapour_pressure"]
    np.testing.assert_allclose(out, vapour / e_s, rtol=1e-13)
    assert out.attrs["units"] == "1" and out.dims == q.dims


def test_equivalent_potential_temperature() -> None:
    ds = xr.Dataset(
        {
            "temperature": ("level", [293.15, 293.15]),
            "dew_point": ("level", [291.15, 100.0]),
        },
        coords={"level": ("level", [850, 850], {"units": "hPa"})},
    )
    out = atm.equivalent_potential_temperature(ds, pressure="level")
    theta_e = out["equivalent_potential_temperature"]
    # MetPy's example, 353.9 K; and air without vapour, where θ_e is θ
    dry = atm.potential_temperature(ds, pressure="level")["potential_temperature"]
    np.testing.assert_allclose(theta_e[0], 353.9, atol=0.05)
    np.testing.assert_allclose(theta_e[1], dry[1], rtol=1e-9)
    assert theta_e.attrs["standard_name"] == "air_equivalent_potential_temperature"


def test_vertical_velocity_hydrostatic(era5) -> None:
    out = atm.vertical_velocity_hydrostatic(era5, pressure="level")["w"]
    density = _column(era5) / (R_D * era5["temperature"])
    np.testing.assert_allclose(out, -era5["omega"] / (density * G), rtol=1e-13)
    assert out.attrs["units"] == "m s-1"
    assert out.dims == era5["omega"].dims


@pytest.mark.parametrize("flip", [False, True])
def test_column_water_of_a_uniform_and_a_linear_profile(flip: bool) -> None:
    p = np.array([1e5, 9e4, 5e4, 2e4])
    q = np.stack([np.full(4, 0.01), 1e-7 * p], axis=1)
    ds = xr.Dataset({"specific_humidity": (("level", "x"), q), "p": ("level", p)})
    ds = ds.isel(level=slice(None, None, -1)) if flip else ds
    out = atm.total_column_water(ds, pressure="p")["total_column_water"]
    # ∫ q dp / g: 0.01 Δp / g, and 1e-7 (p₁² − p₂²) / 2g, exact by trapezoids
    want = [0.01 * 8e4 / G, 1e-7 * (1e10 - 4e8) / (2 * G)]
    np.testing.assert_allclose(out, want, rtol=1e-13)
    assert out.dims == ("x",) and out.attrs["units"] == "kg m-2"


def test_transport_is_the_wind_times_the_water_of_a_uniform_wind(era5) -> None:
    ds = era5.assign(u=era5["u"] * 0 + 10.0, v=era5["v"] * 0 - 4.0)
    water = atm.total_column_water(ds, pressure="level")["total_column_water"]
    out = atm.integrated_water_transport(ds, pressure="level", names=("qu", "qv"))
    np.testing.assert_allclose(out["qu"], 10.0 * water, rtol=1e-13)
    np.testing.assert_allclose(out["qv"], -4.0 * water, rtol=1e-13)
    assert out["qu"].dims == ("time", "lon")
    assert out["qv"].attrs["standard_name"].startswith("northward")


def test_pressure_per_column_and_dask(era5) -> None:
    p = (_column(era5) * xr.DataArray([1.0, 0.98, 0.9], dims="lon")).transpose()
    ds = era5.assign(pressure=p)
    out = atm.integrated_water_transport(ds)
    lazy = atm.integrated_water_transport(ds.chunk({"level": 3, "lon": 1}))
    assert lazy["ivt_u"].chunks is not None
    xr.testing.assert_allclose(lazy.compute(), out)
    one = atm.integrated_water_transport(
        era5.isel(lon=2).assign(pressure=p.isel(lon=2))
    )
    np.testing.assert_allclose(out["ivt_v"].isel(lon=2), one["ivt_v"], rtol=1e-13)


def test_units_of_the_pressure(era5) -> None:
    pascals = era5.assign(p=("level", LEVELS * 100.0))
    xr.testing.assert_allclose(
        atm.potential_temperature(pascals, pressure="p")["potential_temperature"],
        atm.potential_temperature(era5, pressure="level")["potential_temperature"],
    )
    pascals["p"].attrs["units"] = "bar"
    with pytest.raises(ValueError, match="'bar'"):
        atm.potential_temperature(pascals, pressure="p")


def test_pressure_without_levels_is_refused(era5) -> None:
    ds = era5.assign(sp=("lon", [1e5, 1e5, 1e5]))
    with pytest.raises(ValueError, match="does not carry the level"):
        atm.total_column_water(ds, pressure="sp")


@pytest.mark.parametrize(
    ("op", "function"),
    [
        (atm.PotentialTemperature(pressure="level"), atm.potential_temperature),
        (
            atm.EquivalentPotentialTemperature(
                pressure="level", dew_point="temperature"
            ),
            atm.equivalent_potential_temperature,
        ),
        (atm.VirtualTemperature(name="tv"), atm.virtual_temperature),
        (atm.SaturationVapourPressure(name="es"), atm.saturation_vapour_pressure),
        (atm.RelativeHumidity(pressure="level"), atm.relative_humidity),
        (
            atm.VerticalVelocityHydrostatic(pressure="level"),
            atm.vertical_velocity_hydrostatic,
        ),
        (atm.TotalColumnWater(pressure="level"), atm.total_column_water),
        (
            atm.IntegratedWaterTransport(pressure="level", names=["a", "b"]),
            atm.integrated_water_transport,
        ),
    ],
)
def test_operators_are_the_functions(era5, op, function) -> None:
    again = type(op).from_state(op.state)
    assert again.get_config() == op.get_config()
    xr.testing.assert_identical(again(era5), function(era5, **op.get_config()))
