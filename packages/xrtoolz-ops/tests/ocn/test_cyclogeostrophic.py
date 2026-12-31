"""Cyclogeostrophic currents against round eddies, whose balance is known."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from xrops.grad import GRAVITY
from xrops.ocn import (
    CyclogeostrophicVelocities,
    cyclogeostrophic_velocities,
    geostrophic_velocities,
)


RADIUS = 60e3
PLANE = {"dims": ("x", "y"), "geometry": "cartesian"}


def eddy(height: float, n: int = 101) -> xr.Dataset:
    """η = A exp(−r² / 2R²) on a plane [m]."""
    x = np.linspace(-240e3, 240e3, n)
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    ssh = height * np.exp(-r2 / (2 * RADIUS**2))
    return xr.Dataset({"ssh": (("y", "x"), ssh)}, coords={"x": x, "y": x})


def exact_speed(ds: xr.Dataset, height: float, f: float) -> xr.DataArray:
    """The swirl V of V² / r + f V = g ∂η/∂r that tends to the geostrophic one."""
    r = np.hypot(ds.x, ds.y)
    slope = -GRAVITY * height * r / RADIUS**2 * np.exp(-(r**2) / (2 * RADIUS**2))
    swirl = 2 * slope / (f * (1 + np.sqrt(1 + 4 * slope / (f**2 * r.where(r > 0)))))
    return abs(swirl).transpose("y", "x")


def speed(ds: xr.Dataset) -> xr.DataArray:
    return np.hypot(ds["u"], ds["v"])


@pytest.mark.parametrize("f", [9e-5, -9e-5])
@pytest.mark.parametrize("height", [0.3, -0.6])
def test_round_eddy_converges_to_its_balance(height, f):
    errors = []
    for n in (51, 101):
        ds = eddy(height, n)
        inside = {"x": slice(2, -2), "y": slice(2, -2)}
        found = speed(cyclogeostrophic_velocities(ds, f=f, **PLANE)).isel(inside)
        exact = exact_speed(ds, height, f).isel(inside)
        errors.append(float(abs(found - exact).max() / exact.max()))
    # second order: half the step, a quarter of the error
    assert errors[1] < errors[0] / 3.5
    assert errors[1] < 0.01


@pytest.mark.parametrize("f", [9e-5, -9e-5])
def test_a_cold_eddy_is_slower_and_a_warm_one_faster(f):
    def ratio(height):
        ds = eddy(height)
        at = {"x": [RADIUS], "y": [0.0]}
        cyclo = speed(cyclogeostrophic_velocities(ds, f=f, **PLANE))
        geostrophic = speed(geostrophic_velocities(ds, f=f, **PLANE))
        return float((cyclo / geostrophic).sel(at, method="nearest").squeeze())

    assert ratio(-0.3) < 0.97
    assert ratio(0.3) > 1.03


def test_a_straight_jet_stays_geostrophic():
    ds = eddy(0.0)
    ds["ssh"] = ds["ssh"] - np.tanh(ds["y"] / 50e3)
    geostrophic = geostrophic_velocities(ds, f=9e-5, **PLANE)
    cyclo = cyclogeostrophic_velocities(ds, f=9e-5, **PLANE)
    xr.testing.assert_allclose(cyclo[["u", "v"]], geostrophic)
    assert bool(cyclo["balanced"].all())


def test_a_warm_eddy_past_the_limit_is_marked():
    """The limit at the centre is A < f² R² / 4g, 0.74 m here."""
    ds = eddy(1.5)
    kept = cyclogeostrophic_velocities(ds, f=9e-5, **PLANE)
    blank = cyclogeostrophic_velocities(ds, f=9e-5, no_solution="nan", **PLANE)
    geostrophic = geostrophic_velocities(ds, f=9e-5, **PLANE)
    lost = ~kept["balanced"]
    assert 0 < int(lost.sum()) < lost.size
    assert not bool(lost.isel(x=0).any())
    xr.testing.assert_allclose(kept["u"].where(lost), geostrophic["u"].where(lost))
    assert bool((blank["u"].isnull() == lost).all())
    assert bool(cyclogeostrophic_velocities(eddy(0.6), f=9e-5, **PLANE).balanced.all())


def test_a_gap_stays_a_gap():
    ds = eddy(0.3)
    ds["ssh"][50, 50] = np.nan
    cyclo = cyclogeostrophic_velocities(ds, f=9e-5, **PLANE)
    missing = geostrophic_velocities(ds, f=9e-5, **PLANE)["u"].isnull()
    assert bool(missing.any())
    assert bool(cyclo["u"].isnull().where(missing, True).all())
    assert not bool(cyclo["balanced"].where(missing, False).any())


def on_the_sphere(height: float) -> xr.Dataset:
    lon, lat = np.arange(295.0, 303.1, 0.2), np.arange(34.0, 42.1, 0.2)
    x = np.radians(lon - 299) * 6.371e6 * np.cos(np.radians(38))
    y = np.radians(lat - 38) * 6.371e6
    ssh = height * np.exp(-(x[None, :] ** 2 + y[:, None] ** 2) / (2 * 80e3**2))
    return xr.Dataset(
        {"ssh": (("time", "lat", "lon"), np.stack([ssh, -ssh]))},
        coords={"time": [0, 1], "lat": lat, "lon": lon},
    )


def test_the_two_methods_agree_on_a_weak_eddy():
    pytest.importorskip("jaxparrow")
    ds = on_the_sphere(0.15)
    geostrophic = geostrophic_velocities(ds)
    closed = cyclogeostrophic_velocities(ds) - geostrophic
    least = cyclogeostrophic_velocities(ds, method="variational") - geostrophic
    inside = {"lat": slice(3, -3), "lon": slice(3, -3)}
    size = float(np.sqrt((speed(closed).isel(inside) ** 2).mean()))
    apart = float(np.sqrt((speed(least - closed).isel(inside) ** 2).mean()))
    assert least["u"].dims == ds["ssh"].dims
    assert apart < 0.25 * size


def test_what_is_refused():
    ds = eddy(0.3)
    with pytest.raises(ValueError, match="unknown method"):
        cyclogeostrophic_velocities(ds, method="iterative", f=9e-5, **PLANE)
    with pytest.raises(ValueError, match="unknown no_solution"):
        cyclogeostrophic_velocities(ds, no_solution="zero", f=9e-5, **PLANE)
    with pytest.raises(ValueError, match="for the sphere"):
        cyclogeostrophic_velocities(ds, method="variational", f=9e-5, **PLANE)


def test_the_operator_is_the_function():
    ds = on_the_sphere(0.3)
    operator = CyclogeostrophicVelocities(no_solution="nan")
    xr.testing.assert_identical(
        operator(ds), cyclogeostrophic_velocities(ds, no_solution="nan")
    )
    again = CyclogeostrophicVelocities(**operator.get_config())
    assert again.get_config() == operator.get_config()
