"""The grad functions as operators (#364, #724)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from pipekit_ops import Sequential

import xrops
import xrops.geom
from xrops import grad


def _ssh() -> xr.DataArray:
    lon = np.arange(0.0, 40.0, 2.0)
    lat = np.linspace(-20.0, 20.0, 11)
    rng = np.random.default_rng(0)
    return xr.DataArray(
        rng.normal(size=(3, 11, 20)),
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1, 2], "lat": lat, "lon": lon},
        name="ssh",
        attrs={"units": "m"},
    )


@pytest.mark.parametrize("nan_policy", ["propagate", "adaptive"])
def test_gradient_stacks_the_partials_on_component(nan_policy) -> None:
    ssh = _ssh()
    op = xrops.Gradient(
        dims=("lat", "lon"), geometry="spherical", nan_policy=nan_policy
    )
    g = op(ssh)
    assert g.dims == ("component", "time", "lat", "lon")
    assert list(g["component"].values) == ["d/dlat", "d/dlon"]
    kw = dict(geometry="spherical", nan_policy=nan_policy)
    xr.testing.assert_allclose(
        g.sel(component="d/dlon", drop=True),
        grad.partial(ssh, "lon", **kw).rename("ssh"),
    )
    assert g.attrs == {"units": "m"} and g.name == "ssh"


def test_difference_is_partial_and_takes_datasets() -> None:
    ssh = _ssh()
    ds = xr.Dataset({"ssh": ssh, "sst": ssh * 2.0})
    out = xrops.Difference("lat", geometry="spherical", accuracy=2)(ds)
    want = grad.partial(ds["sst"], "lat", geometry="spherical", accuracy=2)
    xr.testing.assert_allclose(out["sst"], want.rename("sst"))


def test_config_round_trip_and_bad_arguments() -> None:
    op = xrops.Gradient(dims=("lat", "lon"), geometry="spherical", ellipsoid="WGS84")
    assert type(op)(**op.get_config()).get_config() == op.get_config()
    with pytest.raises(ValueError, match="sequence"):
        xrops.Gradient(dims="lat")
    with pytest.raises(ValueError, match="geometry='spherical'"):
        xrops.Difference("x", ellipsoid="WGS84")


def test_one_periodic_dim_may_be_a_string() -> None:
    ssh = _ssh().assign_coords(lon=np.arange(0.0, 360.0, 18.0))
    one = xrops.Gradient(dims=("lat", "lon"), geometry="spherical", periodic="lon")
    many = xrops.Gradient(dims=("lat", "lon"), geometry="spherical", periodic=["lon"])
    assert one.periodic == ("lon",)
    xr.testing.assert_identical(one(ssh), many(ssh))
    wrapped = grad.partial(ssh, "lon", geometry="spherical", periodic=True).rename(
        "ssh"
    )
    xr.testing.assert_allclose(one(ssh).sel(component="d/dlon", drop=True), wrapped)


def _flow() -> xr.Dataset:
    ssh = _ssh()
    return xr.Dataset({"u": ssh, "v": ssh[::-1] * 2.0, "sst": ssh + 1.0})


SPHERE = dict(geometry="spherical", accuracy=2, nan_policy="adaptive")


def test_divergence_and_curl_add_the_functions_result() -> None:
    ds = _flow()
    before = ds.copy(deep=True)
    pair = dict(dims=("lon", "lat"), **SPHERE)
    out = grad.Curl(("u", "v"), **pair)(grad.Divergence(("u", "v"), **pair)(ds))
    assert set(out.data_vars) == {"u", "v", "sst", "divergence", "curl"}
    assert out["curl"].attrs == {} and out["divergence"].attrs == {}
    xr.testing.assert_equal(out["divergence"], grad.divergence(ds, ("u", "v"), **pair))
    xr.testing.assert_equal(out["curl"], grad.curl(ds, ("u", "v"), **pair))
    xr.testing.assert_identical(ds, before)
    renamed = grad.Curl(("u", "v"), name="wind_stress_curl", **pair)(ds)
    xr.testing.assert_equal(renamed["wind_stress_curl"], out["curl"])


def test_divergence_takes_one_geometry_per_dim() -> None:
    ds = _flow().assign_coords(time=[0.0, 1.0, 5.0])
    kw = dict(
        dims=("lon", "lat", "time"),
        geometry=["spherical", "spherical", "rectilinear"],
        accuracy=[2, 2, 1],
        radius=1.0,
    )
    names = ("u", "v", "sst")
    out = grad.Divergence(names, **kw)(ds)["divergence"]
    xr.testing.assert_equal(out, grad.divergence(ds, names, **kw))


def test_laplacian_of_an_array_and_of_each_variable() -> None:
    ds = _flow()
    out = grad.Laplacian(**SPHERE)(ds)
    want = grad.laplacian(ds["v"], **SPHERE)
    xr.testing.assert_equal(out["v"], want)
    one = grad.Laplacian(**SPHERE)(ds["v"])
    xr.testing.assert_equal(one, want)
    # m has become m⁻¹, so the input's units do not stay
    assert one.name == "v" and one.attrs == {} and out["v"].attrs == {}
    flat = grad.Laplacian(dims=("time",))(ds["u"])
    xr.testing.assert_equal(flat, grad.laplacian(ds["u"], dims=("time",)))


@pytest.mark.parametrize(
    "op",
    [
        grad.Laplacian(dims=["lon", "lat"], periodic="lon", geometry="spherical"),
        grad.Divergence(["u", "v"], dims=["lon", "lat"], geometry="spherical"),
        grad.Divergence(
            ["u", "v"], dims=["lon", "time"], geometry=["cartesian", "rectilinear"]
        ),
        grad.Curl(["u", "v"], dims=["lon", "lat"], accuracy=[1, 2], name="zeta"),
    ],
)
def test_vector_operators_round_trip_and_chain(op) -> None:
    ds = _flow().assign_coords(lon=np.arange(0.0, 360.0, 18.0))
    again = type(op).from_state(op.state)
    assert repr(again) == repr(op) and again.get_config() == op.get_config()
    chain = Sequential([xrops.geom.SelectVariables(["u", "v"]), op])
    xr.testing.assert_identical(chain(ds), again(ds[["u", "v"]]))


def test_vector_operators_reject_bad_arguments() -> None:
    with pytest.raises(ValueError, match="one dim per variable"):
        grad.Divergence(("u", "v"), dims=("lon",))
    with pytest.raises(ValueError, match="sequence"):
        grad.Divergence("u", dims=("lon",))
    with pytest.raises(ValueError, match="sequence"):
        grad.Curl(("u", "v"), dims="xy")
    with pytest.raises(ValueError, match="exactly two"):
        grad.Curl(("u",), dims=("x",))
    with pytest.raises(ValueError, match="sequence"):
        grad.Laplacian(dims="lon")
    with pytest.raises(ValueError, match="sequence"):
        grad.Laplacian(dims=())
