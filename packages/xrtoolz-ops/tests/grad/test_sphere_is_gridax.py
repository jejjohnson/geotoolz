"""On a sphere, xrops.grad has the forms of gridax's collocated operators (#748)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gridax
import numpy as np
import pytest
import xarray as xr

from xrops import grad, ocn
from xrops._src.collocated import on_grid


XY = ("lon", "lat")
SPHERE: dict[str, Any] = {"dims": XY, "geometry": "spherical"}


def _flow(*, step: float = 2.0, dtype: str = "float64") -> xr.Dataset:
    """A smooth flow and height on the whole circle, 70°S to 70°N."""
    lat, lon = np.arange(-70.0, 70.1, step), np.arange(0.0, 360.0, step)
    lam, phi = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    fields = {
        "u": np.cos(phi) + 0.3 * np.sin(4 * lam) * np.cos(3 * phi),
        "v": 0.3 * np.cos(3 * lam) * np.sin(4 * phi),
        "h": np.sin(3 * lam) * np.cos(phi) ** 3,  # degree 3: ∇²h = -12 h / R²
    }
    return xr.Dataset(
        {name: (("lat", "lon"), f.astype(dtype)) for name, f in fields.items()},
        coords={"lat": lat, "lon": lon},
    )


CALLS: dict[str, Callable[..., xr.DataArray]] = {
    "divergence": lambda ds, **kw: grad.divergence(ds, ("u", "v"), **SPHERE, **kw),
    "curl": lambda ds, **kw: grad.curl(ds, ("u", "v"), **SPHERE, **kw),
    "laplacian": lambda ds, **kw: grad.laplacian(ds["h"], **SPHERE, **kw),
}
KERNELS = {
    "divergence": (gridax.divergence, ("u", "v")),
    "curl": (gridax.curl, ("u", "v")),
    "laplacian": (gridax.laplacian, ("h",)),
}


@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("name", CALLS)
def test_the_defaults_equal_gridax(name: str, wrap: bool) -> None:
    ds = _flow()
    kernel, fields = KERNELS[name]
    want = on_grid(kernel, *(ds[f] for f in fields), **SPHERE, wrap=wrap)
    got = CALLS[name](ds, periodic="lon" if wrap else None)
    np.testing.assert_allclose(
        got, want, rtol=0, atol=1e-12 * float(np.abs(want).max())
    )


def test_curl_is_the_vorticity_of_ocn() -> None:
    ds = _flow()
    want = ocn.relative_vorticity(ds)["vort_r"]
    got = CALLS["curl"](ds, periodic="lon")
    np.testing.assert_allclose(got[:, 1:-1], want[:, 1:-1], rtol=0, atol=1e-18)


def test_laplacian_of_a_spherical_harmonic() -> None:
    """``∇²Y = -l(l + 1) Y / R²`` for degree l, with a second-order error."""
    errors = []
    for step in (2.0, 1.0):
        h = _flow(step=step)["h"]
        exact = -12.0 * h / grad.EARTH_RADIUS**2
        got = grad.laplacian(h, geometry="spherical", periodic="lon")
        errors.append(float(np.abs(got - exact)[1:-1].max() / np.abs(exact).max()))
    assert errors[0] < 2e-2
    assert 3.5 < errors[0] / errors[1] < 4.5


@pytest.mark.parametrize("name", CALLS)
def test_float32_stays_float32(name: str) -> None:
    single, double = _flow(dtype="float32"), _flow()
    got, want = CALLS[name](single), CALLS[name](double)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-3 * float(np.abs(want).max()))


def test_gradient_keeps_float32() -> None:
    out = grad.gradient(_flow(dtype="float32")["h"], geometry="spherical")
    assert {v.dtype for v in out.values()} == {np.dtype("float32")}


@pytest.mark.parametrize("name", CALLS)
def test_a_pole_is_nan_and_its_neighbours_are_not(name: str) -> None:
    ds = _flow(step=10.0)
    ds = ds.assign_coords(lat=np.linspace(-90.0, 90.0, ds.sizes["lat"]))
    got = CALLS[name](ds, periodic="lon")
    assert got[[0, -1]].isnull().all()
    assert got[1:-1].notnull().all()


@pytest.mark.parametrize("policy", ["propagate", "adaptive"])
def test_laplacian_beside_land(policy: Any) -> None:
    ds = _flow()
    whole = CALLS["laplacian"](ds)
    ds["h"][20:30, 40:60] = np.nan
    got = CALLS["laplacian"](ds, nan_policy=policy)
    land = ds["h"].isnull().values
    halo = np.zeros_like(land)
    halo[19:31, 40:60] = halo[20:30, 39:61] = True
    np.testing.assert_array_equal(got.isnull(), land if policy == "adaptive" else halo)
    np.testing.assert_allclose(got.values[~halo], whole.values[~halo], rtol=1e-12)


def test_laplacian_on_a_short_axis_composes() -> None:
    """Two latitudes host no second derivative, so the gradient is diverged."""
    h = _flow()["h"][30:32]
    grads = grad.gradient(h, geometry="spherical")
    want = grad.divergence(grads, tuple(grads.data_vars), **SPHERE)
    xr.testing.assert_identical(grad.laplacian(h, geometry="spherical"), want)
