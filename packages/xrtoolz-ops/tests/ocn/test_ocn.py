"""Tests for :mod:`xrops.ocn` — Layer-0 and Layer-1."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from geocontracts import SSH, UO, VO
from pipekit_ops import Sequential

from xrops.ocn import (
    absolute_vorticity,
    advection,
    ageostrophic_velocities,
    brunt_vaisala_frequency,
    calculate_ssh_alongtrack,
    coriolis_parameter,
    curvature_vorticity,
    divergence,
    eddy_kinetic_energy,
    enstrophy,
    frontogenesis,
    geostrophic_velocities,
    horizontal_velocity_magnitude,
    kinetic_energy,
    lapse_rate,
    mixed_layer_depth,
    okubo_weiss,
    potential_vorticity_barotropic,
    relative_vorticity,
    shear_strain,
    shear_vorticity,
    strain_magnitude,
    streamfunction,
    tensor_strain,
    velocity_magnitude,
)
from xrops.ocn.operators import (
    Advection,
    AgeostrophicVelocities,
    BruntVaisalaFrequency,
    CalculateSSHAlongtrack,
    CurvatureVorticity,
    Divergence,
    EddyKineticEnergy,
    Frontogenesis,
    GeostrophicVelocities,
    HorizontalVelocityMagnitude,
    KineticEnergy,
    LapseRate,
    MixedLayerDepth,
    OkuboWeiss,
    PotentialVorticityBarotropic,
    RelativeVorticity,
    ShearVorticity,
    Streamfunction,
    ValidateSSH,
    ValidateVelocity,
    VelocityMagnitude,
)


@pytest.fixture
def ds_ssh_grid() -> xr.Dataset:
    """Smooth 2-D SSH field on a small lon/lat grid."""
    lon = np.linspace(-10.0, 10.0, 11)
    lat = np.linspace(20.0, 40.0, 9)
    lon2, lat2 = np.meshgrid(lon, lat, indexing="xy")
    ssh = 0.1 * np.sin(np.deg2rad(lon2)) * np.cos(np.deg2rad(lat2))
    return xr.Dataset(
        {"ssh": (("lat", "lon"), ssh)},
        coords={"lon": lon, "lat": lat},
    )


@pytest.fixture
def ds_uv_grid() -> xr.Dataset:
    lon = np.linspace(-10.0, 10.0, 11)
    lat = np.linspace(20.0, 40.0, 9)
    lon2, lat2 = np.meshgrid(lon, lat, indexing="xy")
    u = 0.5 * np.cos(np.deg2rad(lat2))
    v = 0.1 * np.sin(np.deg2rad(lon2))
    return xr.Dataset(
        {"u": (("lat", "lon"), u), "v": (("lat", "lon"), v)},
        coords={"lon": lon, "lat": lat},
    )


# ---------- L0 primitives --------------------------------------------------


def test_coriolis_parameter_sign_changes_across_equator():
    lats = xr.DataArray(np.array([-45.0, 0.0, 45.0]), dims="lat")
    f = coriolis_parameter(lats)
    values = f.metpy.dequantify().values if hasattr(f, "metpy") else np.asarray(f)
    assert float(values[0]) < 0.0
    assert float(values[1]) == pytest.approx(0.0, abs=1e-10)
    assert float(values[2]) > 0.0


def test_coriolis_parameter_numerical_value_locks_in_radian_input():
    """Guard against unit-convention regressions.

    ``metpy.calc.coriolis_parameter`` expects the latitude input in
    radians (or a pint-Quantity with angle units). Our API converts
    degrees with ``np.deg2rad`` before calling metpy. At 45° latitude
    the Coriolis parameter is ``2 * Ω * sin(45°) ≈ 1.031e-4 s⁻¹``.
    """
    expected = 2.0 * 7.2921159e-5 * np.sin(np.pi / 4.0)  # ~1.0313e-4
    f = coriolis_parameter(xr.DataArray(np.array([45.0]), dims="lat"))
    values = f.metpy.dequantify().values if hasattr(f, "metpy") else np.asarray(f)
    assert float(values[0]) == pytest.approx(expected, rel=1e-4)


def test_streamfunction_produces_psi(ds_ssh_grid):
    out = streamfunction(ds_ssh_grid)
    assert "psi" in out.data_vars
    # psi = (g / f0) * ssh; for f0 ~ 7e-5 and g ~ 9.81, scale ~ 1.4e5
    assert float(np.abs(out["psi"]).max()) > float(np.abs(ds_ssh_grid["ssh"]).max())


def test_geostrophic_velocities_produces_u_and_v(ds_ssh_grid):
    # geostrophic_velocities takes SSH directly (metpy.geostrophic_wind
    # applies the g/f scaling internally). Passing the stream function
    # would double-apply the scaling.
    uv = geostrophic_velocities(ds_ssh_grid, variable="ssh")
    assert set(uv.data_vars) == {"u", "v"}


def test_geostrophic_velocities_magnitude_bounded_by_gravity_scaling(ds_ssh_grid):
    """Sanity check: with SSH of O(0.1 m) over O(1000 km) scales at
    mid-latitudes, geostrophic speeds are O(0.01–0.1 m/s)."""
    uv = geostrophic_velocities(ds_ssh_grid, variable="ssh")
    speed = np.sqrt(uv["u"] ** 2 + uv["v"] ** 2)
    assert float(speed.max()) < 10.0  # m/s — much smaller than any pathology


def test_kinetic_energy_is_non_negative(ds_uv_grid):
    ke = kinetic_energy(ds_uv_grid)
    assert bool((ke["ke"] >= 0.0).all())


def test_relative_vorticity_shape(ds_uv_grid):
    zeta = relative_vorticity(ds_uv_grid)
    assert "vort_r" in zeta.data_vars
    assert zeta["vort_r"].dims == ("lat", "lon")


def test_absolute_vorticity_shape(ds_uv_grid):
    out = absolute_vorticity(ds_uv_grid)
    assert "vort_a" in out.data_vars


def test_divergence_shape(ds_uv_grid):
    out = divergence(ds_uv_grid)
    assert "div" in out.data_vars


def test_enstrophy_non_negative(ds_uv_grid):
    zeta = relative_vorticity(ds_uv_grid)
    ens = enstrophy(zeta)
    assert bool((ens["ens"] >= 0.0).all())


def test_shear_tensor_strain_shapes(ds_uv_grid):
    sh = shear_strain(ds_uv_grid)
    st = tensor_strain(ds_uv_grid)
    assert "shear_strain" in sh.data_vars
    assert "tensor_strain" in st.data_vars


def test_strain_magnitude_non_negative(ds_uv_grid):
    out = strain_magnitude(ds_uv_grid)
    assert bool((out["strain"] >= 0.0).all())


def test_okubo_weiss_same_shape_as_uv(ds_uv_grid):
    ow = okubo_weiss(ds_uv_grid)
    assert ow["ow"].dims == ds_uv_grid["u"].dims
    assert ow["ow"].shape == ds_uv_grid["u"].shape


# ---------- new kinematics: advection, ageostrophic, vorticity decomp,
#            frontogenesis, barotropic PV ----------------------------------


@pytest.fixture
def ds_uv_ssh_grid(ds_uv_grid, ds_ssh_grid) -> xr.Dataset:
    return xr.merge([ds_uv_grid, ds_ssh_grid])


def test_advection_constant_field_is_zero(ds_uv_grid):
    """``∇c = 0`` ⇒ ``-u·∇c = 0``."""
    ds = ds_uv_grid.assign(c=lambda d: d["u"] * 0.0 + 7.0)
    out = advection(ds, scalar="c")
    assert "c_advection" in out.data_vars
    np.testing.assert_allclose(out["c_advection"].values, 0.0, atol=1e-30)


def test_advection_sign_convention_matches_minus_u_dot_grad(ds_uv_grid):
    """The result is -u·∇c, so a tracer that decreases eastward in
    eastward flow gives positive advection."""
    ds = ds_uv_grid.copy()
    # c grows linearly with longitude; u is positive ⇒ -u·∂c/∂x < 0
    lon2, _ = np.meshgrid(ds["lon"].values, ds["lat"].values, indexing="xy")
    ds["c"] = (("lat", "lon"), lon2.astype(float))
    out = advection(ds, scalar="c")
    # ds_uv_grid has u = 0.5 cos(lat) > 0 everywhere.
    interior = out["c_advection"].values[1:-1, 1:-1]
    assert (interior < 0.0).all()


def test_advection_components_dims_mismatch_raises(ds_uv_grid):
    ds = ds_uv_grid.assign(c=lambda d: d["u"])
    with pytest.raises(ValueError, match="same length"):
        advection(ds, scalar="c", components=("u", "v"), dims=("lon",))


def test_advection_rejects_wrong_dim_count(ds_uv_grid):
    ds = ds_uv_grid.assign(c=lambda d: d["u"])
    with pytest.raises(ValueError, match="two horizontal dims"):
        advection(ds, scalar="c", components=("u",), dims=("lon",))


def test_advection_rejects_non_horizontal_dim(ds_uv_grid):
    """The leading pair must be lon/lat so the spherical metric applies."""
    ds = ds_uv_grid.assign(c=lambda d: d["u"])
    with pytest.raises(ValueError, match="lon/lat"):
        advection(ds, scalar="c", components=("u", "v"), dims=("lon", "depth"))


def test_shear_vorticity_zero_speed_returns_zero():
    lon = np.linspace(-10.0, 10.0, 5)
    lat = np.linspace(20.0, 40.0, 5)
    zeros = np.zeros((5, 5))
    ds = xr.Dataset(
        {"u": (("lat", "lon"), zeros), "v": (("lat", "lon"), zeros)},
        coords={"lon": lon, "lat": lat},
    )
    out = shear_vorticity(ds)
    assert np.isfinite(out["vort_shear"].values).all()
    np.testing.assert_array_equal(out["vort_shear"].values, 0.0)


def test_curvature_vorticity_zero_speed_returns_zero():
    lon = np.linspace(-10.0, 10.0, 5)
    lat = np.linspace(20.0, 40.0, 5)
    zeros = np.zeros((5, 5))
    ds = xr.Dataset(
        {"u": (("lat", "lon"), zeros), "v": (("lat", "lon"), zeros)},
        coords={"lon": lon, "lat": lat},
    )
    out = curvature_vorticity(ds)
    assert np.isfinite(out["vort_curv"].values).all()
    np.testing.assert_array_equal(out["vort_curv"].values, 0.0)


def test_ageostrophic_velocities_zero_for_purely_geostrophic_input(ds_ssh_grid):
    """If the total wind equals the geostrophic wind, ageostrophic = 0."""
    geo = geostrophic_velocities(ds_ssh_grid)
    ds = xr.merge([ds_ssh_grid, geo])
    out = ageostrophic_velocities(ds, variable="ssh")
    np.testing.assert_allclose(out["u_a"].values, 0.0, atol=1e-30)
    np.testing.assert_allclose(out["v_a"].values, 0.0, atol=1e-30)


def test_ageostrophic_velocities_returns_u_a_v_a(ds_uv_ssh_grid):
    out = ageostrophic_velocities(ds_uv_ssh_grid, variable="ssh")
    assert set(out.data_vars) == {"u_a", "v_a"}


def test_shear_plus_curvature_vorticity_sums_to_relative_vorticity(ds_uv_grid):
    """``ζ = shear_vorticity + curvature_vorticity`` (Majumdar 2024)."""
    zeta = relative_vorticity(ds_uv_grid)["vort_r"]
    zs = shear_vorticity(ds_uv_grid)["vort_shear"]
    zc = curvature_vorticity(ds_uv_grid)["vort_curv"]
    # The sum is the vorticity of the velocity gradient, ∂v/∂x − ∂u/∂y + u tan φ / R;
    # relative_vorticity is the flux form of the same, equal to truncation.
    from xrops.grad import EARTH_RADIUS, partial

    u, v = ds_uv_grid["u"], ds_uv_grid["v"]
    plain_zeta = (
        partial(v, "lon", geometry="spherical")
        - partial(u, "lat", geometry="spherical")
        + u * np.tan(np.deg2rad(u["lat"])) / EARTH_RADIUS
    )
    interior = (zs + zc - plain_zeta).values[2:-2, 2:-2]
    np.testing.assert_allclose(interior, 0.0, atol=1e-18)
    np.testing.assert_allclose(
        (zs + zc).values, zeta.values, atol=0.1 * abs(zeta).max()
    )
    assert zeta.dims == zs.dims  # shape sanity


def test_shear_vorticity_dataset_var_name(ds_uv_grid):
    out = shear_vorticity(ds_uv_grid)
    assert "vort_shear" in out.data_vars


def test_curvature_vorticity_dataset_var_name(ds_uv_grid):
    out = curvature_vorticity(ds_uv_grid)
    assert "vort_curv" in out.data_vars


def test_frontogenesis_zero_on_uniform_scalar(ds_uv_grid):
    """A scalar with no gradient ⇒ frontogenesis identically zero."""
    ds = ds_uv_grid.assign(theta=lambda d: d["u"] * 0.0 + 280.0)
    out = frontogenesis(ds, scalar="theta")
    np.testing.assert_allclose(out["theta_frontogenesis"].values, 0.0, atol=1e-30)


def test_frontogenesis_returns_named_dataset(ds_uv_grid):
    ds = ds_uv_grid.assign(theta=lambda d: d["u"])
    out = frontogenesis(ds, scalar="theta")
    assert "theta_frontogenesis" in out.data_vars


def test_potential_vorticity_barotropic_unit_height_equals_absolute_vorticity(
    ds_uv_grid,
):
    """``h = 1`` ⇒ PV = absolute vorticity."""
    ds = ds_uv_grid.assign(h=lambda d: d["u"] * 0.0 + 1.0)
    pv = potential_vorticity_barotropic(ds, height="h")["pv_barotropic"]
    eta = absolute_vorticity(ds_uv_grid)["vort_a"]
    np.testing.assert_allclose(pv.values, eta.values, atol=1e-15)


# ---- velocity magnitudes / EKE / N² / MLD --------------------------------


@pytest.fixture
def ds_uvw_grid(ds_uv_grid) -> xr.Dataset:
    return ds_uv_grid.assign(w=lambda d: d["u"] * 0.0 + 0.01)


@pytest.fixture
def ds_density_profile() -> xr.Dataset:
    """1-D ocean density profile with a clear mixed layer.

    ρ stays at 1024.5 kg/m³ for the upper 50 m (mixed), then increases
    by 0.5 kg/m³ over the next 50 m, then continues stratified."""
    depth = np.array([0.0, 5.0, 10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0])
    rho = np.array(
        [1024.5, 1024.5, 1024.5, 1024.5, 1024.5, 1024.7, 1025.0, 1025.5, 1026.0]
    )
    return xr.Dataset(
        {"rho": (("depth",), rho)},
        coords={"depth": depth},
    )


def test_velocity_magnitude_2d(ds_uv_grid):
    out = velocity_magnitude(ds_uv_grid)
    expected = np.sqrt(ds_uv_grid["u"] ** 2 + ds_uv_grid["v"] ** 2)
    np.testing.assert_allclose(out["speed"].values, expected.values, atol=1e-15)


def test_velocity_magnitude_3d_includes_w(ds_uvw_grid):
    out = velocity_magnitude(ds_uvw_grid, w="w")
    expected = np.sqrt(
        ds_uvw_grid["u"] ** 2 + ds_uvw_grid["v"] ** 2 + ds_uvw_grid["w"] ** 2
    )
    np.testing.assert_allclose(out["speed"].values, expected.values, atol=1e-15)


def test_horizontal_velocity_magnitude_matches_2d(ds_uv_grid):
    a = horizontal_velocity_magnitude(ds_uv_grid)
    b = velocity_magnitude(ds_uv_grid)
    np.testing.assert_allclose(a["speed"].values, b["speed"].values, atol=1e-15)


def test_eddy_kinetic_energy_zero_for_zero_anomalies(ds_uv_grid):
    ds = ds_uv_grid.assign(
        u_anom=lambda d: d["u"] * 0.0,
        v_anom=lambda d: d["v"] * 0.0,
    )
    out = eddy_kinetic_energy(ds)
    np.testing.assert_allclose(out["eke"].values, 0.0, atol=1e-30)


def test_eddy_kinetic_energy_matches_definition(ds_uv_grid):
    ds = ds_uv_grid.rename({"u": "u_anom", "v": "v_anom"})
    out = eddy_kinetic_energy(ds)
    expected = 0.5 * (ds["u_anom"] ** 2 + ds["v_anom"] ** 2)
    np.testing.assert_allclose(out["eke"].values, expected.values, atol=1e-15)


def test_brunt_vaisala_frequency_positive_for_stable_profile(
    ds_density_profile,
):
    """Density increasing with depth ⇒ ∂ρ/∂z > 0 ⇒ N² > 0."""
    out = brunt_vaisala_frequency(ds_density_profile)
    # Check the strongly-stratified region (below the mixed layer)
    interior = out["n_squared"].values[5:-1]
    assert (interior > 0.0).all()


def test_brunt_vaisala_frequency_zero_for_homogeneous_column():
    depth = np.linspace(0.0, 100.0, 11)
    rho = np.full_like(depth, 1025.0)
    ds = xr.Dataset({"rho": (("depth",), rho)}, coords={"depth": depth})
    out = brunt_vaisala_frequency(ds)
    np.testing.assert_allclose(out["n_squared"].values, 0.0, atol=1e-20)


def test_brunt_vaisala_frequency_unit_attr(ds_density_profile):
    out = brunt_vaisala_frequency(ds_density_profile)
    assert out["n_squared"].attrs["units"] == "s-2"


def test_mixed_layer_depth_returns_threshold_crossing(ds_density_profile):
    """ρ rises by 0.2 between 50 and 75 m, so by 0.03 at 53.75 m."""
    out = mixed_layer_depth(ds_density_profile)
    assert float(out["mld"].values) == pytest.approx(53.75)


def test_mixed_layer_depth_fully_mixed_returns_deepest():
    depth = np.array([0.0, 10.0, 50.0, 100.0])
    rho = np.full_like(depth, 1025.0)
    ds = xr.Dataset({"rho": (("depth",), rho)}, coords={"depth": depth})
    out = mixed_layer_depth(ds)
    assert float(out["mld"].values) == pytest.approx(100.0)


def test_mixed_layer_depth_2d_horizontal_shape():
    """MLD must broadcast over horizontal dims and return a 2-D field."""
    depth = np.array([0.0, 10.0, 50.0, 75.0, 100.0])
    nx, ny = 3, 4
    # Two columns with different MLDs
    rho = np.broadcast_to(
        np.array([1024.5, 1024.5, 1024.5, 1024.7, 1025.0])[:, None, None],
        (5, nx, ny),
    ).copy()
    ds = xr.Dataset(
        {"rho": (("depth", "x", "y"), rho)},
        coords={"depth": depth, "x": np.arange(nx), "y": np.arange(ny)},
    )
    out = mixed_layer_depth(ds)
    assert out["mld"].dims == ("x", "y")
    assert out["mld"].shape == (nx, ny)
    np.testing.assert_allclose(out["mld"].values, 53.75)


def test_lapse_rate_isothermal_column_is_zero():
    depth = np.linspace(0.0, 100.0, 11)
    T = np.full_like(depth, 280.0)
    ds = xr.Dataset({"T": (("depth",), T)}, coords={"depth": depth})
    out = lapse_rate(ds)
    np.testing.assert_allclose(out["lapse_rate"].values, 0.0, atol=1e-20)


def test_lapse_rate_positive_for_temperature_decreasing_upward():
    """Atmospheric default: T decreases with height ⇒ Γ > 0.

    With ``positive="up"`` and ``∂T/∂z(up) < 0``, ``Γ = −∂T/∂z > 0``.
    """
    height = np.linspace(0.0, 10000.0, 11)  # m, positive upward
    T = 288.0 - 6.5e-3 * height  # standard atmosphere lapse rate
    ds = xr.Dataset({"T": (("z",), T)}, coords={"z": height})
    out = lapse_rate(ds, depth="z", positive="up")
    interior = out["lapse_rate"].values[1:-1]
    np.testing.assert_allclose(interior, 6.5e-3, atol=1e-12)


def test_lapse_rate_invalid_positive_raises():
    ds = xr.Dataset({"T": (("depth",), np.zeros(3))}, coords={"depth": np.arange(3.0)})
    with pytest.raises(ValueError, match="must be 'down' or 'up'"):
        lapse_rate(ds, positive="sideways")


def test_lapse_rate_operator():
    depth = np.linspace(0.0, 100.0, 11)
    T = 280.0 + 0.01 * depth
    ds = xr.Dataset({"T": (("depth",), T)}, coords={"depth": depth})
    out = LapseRate()(ds)
    assert "lapse_rate" in out.data_vars


def test_mixed_layer_depth_density_must_have_depth_dim():
    ds = xr.Dataset({"rho": (("x",), np.array([1.0, 2.0]))})
    with pytest.raises(ValueError, match="not defined on"):
        mixed_layer_depth(ds)


# ---- operator wrappers for the new kinematics ----------------------------


def test_velocity_magnitude_operator(ds_uvw_grid):
    out = VelocityMagnitude(w="w")(ds_uvw_grid)
    assert "speed" in out.data_vars


def test_horizontal_velocity_magnitude_operator(ds_uv_grid):
    out = HorizontalVelocityMagnitude()(ds_uv_grid)
    assert "speed" in out.data_vars


def test_eddy_kinetic_energy_operator(ds_uv_grid):
    ds = ds_uv_grid.rename({"u": "u_anom", "v": "v_anom"})
    out = EddyKineticEnergy()(ds)
    assert "eke" in out.data_vars


def test_brunt_vaisala_frequency_operator(ds_density_profile):
    out = BruntVaisalaFrequency()(ds_density_profile)
    assert "n_squared" in out.data_vars


def test_mixed_layer_depth_operator(ds_density_profile):
    out = MixedLayerDepth()(ds_density_profile)
    assert "mld" in out.data_vars


def test_potential_vorticity_barotropic_doubles_when_height_halves(ds_uv_grid):
    ds_thin = ds_uv_grid.assign(h=lambda d: d["u"] * 0.0 + 0.5)
    ds_thick = ds_uv_grid.assign(h=lambda d: d["u"] * 0.0 + 1.0)
    pv_thin = potential_vorticity_barotropic(ds_thin, height="h")["pv_barotropic"]
    pv_thick = potential_vorticity_barotropic(ds_thick, height="h")["pv_barotropic"]
    np.testing.assert_allclose(pv_thin.values, 2.0 * pv_thick.values, atol=1e-15)


# ---------- SSH composition ------------------------------------------------


def test_calculate_ssh_alongtrack_linear_combination():
    ds = xr.Dataset(
        {
            "sla_filtered": ("track", np.array([1.0, 2.0, 3.0])),
            "mdt": ("track", np.array([0.5, 0.5, 0.5])),
            "lwe": ("track", np.array([0.1, 0.1, 0.1])),
        }
    )
    out = calculate_ssh_alongtrack(ds)
    np.testing.assert_allclose(out["ssh"].values, np.array([1.4, 2.4, 3.4]))
    assert out["ssh"].attrs["units"] == "m"


def test_calculate_ssh_alongtrack_no_lwe():
    """lwe=None reproduces the simple altimetry convention ssh = sla + mdt."""
    ds = xr.Dataset(
        {
            "sla": ("track", np.array([1.0, 2.0, 3.0])),
            "mdt": ("track", np.array([0.5, 0.5, 0.5])),
        }
    )
    out = calculate_ssh_alongtrack(ds, sla="sla", lwe=None)
    np.testing.assert_allclose(out["ssh"].values, np.array([1.5, 2.5, 3.5]))
    assert out["ssh"].attrs["units"] == "m"


def test_calculate_ssh_alongtrack_lwe_none_matches_direct_addition():
    """lwe=None gives exactly sla + mdt, matching upstream sla_to_ssh numerics."""
    sla = np.array([0.12, -0.05, 0.30])
    mdt = np.array([0.80, 0.75, 0.90])
    ds = xr.Dataset(
        {
            "sla": ("track", sla),
            "mdt": ("track", mdt),
        }
    )
    out = calculate_ssh_alongtrack(ds, sla="sla", mdt="mdt", lwe=None)
    np.testing.assert_allclose(out["ssh"].values, sla + mdt, rtol=1e-12)


# ---------- validation -----------------------------------------------------


def test_validate_ssh_tags_with_the_registry_entry():
    ds = xr.Dataset({"zos": ("i", np.arange(3.0), {"units": "cm", "cell": "a"})})
    out = ValidateSSH(variable="zos")(ds)
    assert out["zos"].attrs == {**SSH.cf_attrs(), "cell": "a"}
    assert ds["zos"].attrs["units"] == "cm"


def test_validate_velocity_tags_with_the_registry_entries():
    ds = xr.Dataset({"u": ("i", [0.0]), "v": ("i", [0.0])})
    out = ValidateVelocity()(ds)
    assert out["u"].attrs == UO.cf_attrs()
    assert out["v"].attrs == VO.cf_attrs()


# ---------- L1 operators ---------------------------------------------------


def test_streamfunction_operator(ds_ssh_grid):
    psi = Streamfunction()(ds_ssh_grid)
    assert "psi" in psi.data_vars


def test_geostrophic_velocities_operator(ds_ssh_grid):
    uv = GeostrophicVelocities(variable="ssh")(ds_ssh_grid)
    assert set(uv.data_vars) == {"u", "v"}


def test_streamfunction_is_diagnostic_only(ds_ssh_grid):
    """Streamfunction is a separate diagnostic — not a pipeline step
    feeding geostrophic_velocities (the latter takes SSH directly)."""
    psi = Streamfunction()(ds_ssh_grid)
    assert "psi" in psi.data_vars
    uv = GeostrophicVelocities(variable="ssh")(ds_ssh_grid)
    assert set(uv.data_vars) == {"u", "v"}


def test_ocn_pipeline_full_eddy_metrics(ds_uv_grid):
    pipe = Sequential(
        [
            KineticEnergy(),
        ]
    )
    out = pipe(ds_uv_grid)
    assert "ke" in out.data_vars


def test_divergence_vorticity_okubo_in_sequential(ds_uv_grid):
    zeta = RelativeVorticity()(ds_uv_grid)
    div = Divergence()(ds_uv_grid)
    ow = OkuboWeiss()(ds_uv_grid)
    assert "vort_r" in zeta.data_vars
    assert "div" in div.data_vars
    assert "ow" in ow.data_vars


def test_validate_ssh_operator_config_round_trip():
    op = ValidateSSH(variable="ssh")
    assert op.get_config() == {"variable": "ssh"}
    # pipekit's repr shows only the parameters set away from their defaults
    assert repr(op) == "ValidateSSH()"
    assert repr(ValidateSSH(variable="adt")) == "ValidateSSH(variable='adt')"


def test_calculate_ssh_alongtrack_operator():
    ds = xr.Dataset(
        {
            "sla_filtered": ("track", [1.0]),
            "mdt": ("track", [0.5]),
            "lwe": ("track", [0.1]),
        }
    )
    out = CalculateSSHAlongtrack()(ds)
    assert float(out["ssh"].values[0]) == pytest.approx(1.4)


def test_calculate_ssh_alongtrack_operator_no_lwe():
    ds = xr.Dataset(
        {
            "sla_filtered": ("track", [1.0]),
            "mdt": ("track", [0.5]),
        }
    )
    op = CalculateSSHAlongtrack(lwe=None)
    out = op(ds)
    assert float(out["ssh"].values[0]) == pytest.approx(1.5)
    assert op.get_config() == {
        "variable": "ssh",
        "sla": "sla_filtered",
        "mdt": "mdt",
        "lwe": None,
    }


def test_advection_operator(ds_uv_grid):
    ds = ds_uv_grid.assign(c=lambda d: d["u"] * 0.0)
    out = Advection(scalar="c")(ds)
    assert "c_advection" in out.data_vars


def test_ageostrophic_velocities_operator(ds_ssh_grid):
    geo = geostrophic_velocities(ds_ssh_grid)
    ds = xr.merge([ds_ssh_grid, geo])
    out = AgeostrophicVelocities(variable="ssh")(ds)
    assert set(out.data_vars) == {"u_a", "v_a"}


def test_shear_curvature_vorticity_operators(ds_uv_grid):
    zs = ShearVorticity()(ds_uv_grid)
    zc = CurvatureVorticity()(ds_uv_grid)
    assert "vort_shear" in zs.data_vars
    assert "vort_curv" in zc.data_vars


def test_frontogenesis_operator(ds_uv_grid):
    ds = ds_uv_grid.assign(theta=lambda d: d["u"])
    out = Frontogenesis(scalar="theta")(ds)
    assert "theta_frontogenesis" in out.data_vars


def test_potential_vorticity_barotropic_operator(ds_uv_grid):
    ds = ds_uv_grid.assign(h=lambda d: d["u"] * 0.0 + 1.0)
    out = PotentialVorticityBarotropic(height="h")(ds)
    assert "pv_barotropic" in out.data_vars


# ---------- 3-D advection (vertical term) ----------------------------------


@pytest.fixture
def ds_uvw_3d() -> xr.Dataset:
    """A 3-D field on lon/lat plus a stretched (non-uniform) depth axis."""
    lon = np.linspace(-10.0, 10.0, 11)
    lat = np.linspace(20.0, 40.0, 9)
    depth = np.array([0.0, 5.0, 15.0, 35.0, 80.0, 150.0])
    shape = (depth.size, lat.size, lon.size)
    dims = ("depth", "lat", "lon")
    coords = {"depth": depth, "lat": lat, "lon": lon}
    rng = np.random.default_rng(11)
    return xr.Dataset(
        {name: (dims, rng.normal(size=shape)) for name in ("u", "v", "w")},
        coords=coords,
    )


def test_advection_vertical_term_on_linear_tracer(ds_uvw_3d):
    """``c = αz`` advected by pure vertical motion gives exactly ``−w₀α``."""
    alpha, w0 = 3.0, 0.25
    depth = ds_uvw_3d["depth"]
    ds = ds_uvw_3d.assign(
        c=alpha * depth.broadcast_like(ds_uvw_3d["u"]),
        u=xr.zeros_like(ds_uvw_3d["u"]),
        v=xr.zeros_like(ds_uvw_3d["v"]),
        w=xr.full_like(ds_uvw_3d["w"], w0),
    )
    out = advection(
        ds, scalar="c", components=("u", "v", "w"), dims=("lon", "lat", "depth")
    )
    np.testing.assert_allclose(out["c_advection"].values, -w0 * alpha, rtol=1e-9)


def test_advection_3d_equals_horizontal_plus_vertical_term(ds_uvw_3d):
    from xrops import grad

    ds = ds_uvw_3d.assign(c=lambda d: d["u"] * 2.0)
    full = advection(
        ds, scalar="c", components=("u", "v", "w"), dims=("lon", "lat", "depth")
    )["c_advection"]
    horizontal = advection(ds, scalar="c", components=("u", "v"), dims=("lon", "lat"))[
        "c_advection"
    ]
    vertical = -ds["w"] * grad.partial(ds["c"], "depth", geometry="rectilinear")
    np.testing.assert_allclose(
        full.values, (horizontal + vertical).values, rtol=1e-12, atol=1e-18
    )


def test_advection_2d_unchanged_by_3d_support(ds_uv_grid):
    ds = ds_uv_grid.assign(c=lambda d: d["u"])
    out = advection(ds, scalar="c", components=("u", "v"), dims=("lon", "lat"))
    assert set(out.data_vars) == {"c_advection"}
    assert np.isfinite(out["c_advection"].values).all()


def test_advection_rejects_repeated_vertical_dim(ds_uvw_3d):
    ds = ds_uvw_3d.assign(c=lambda d: d["u"])
    with pytest.raises(ValueError, match="must differ"):
        advection(
            ds, scalar="c", components=("u", "v", "w"), dims=("lon", "lat", "lat")
        )


def test_advection_error_no_longer_claims_xrgrad_gap(ds_uvw_3d):
    """The old message promised a geometry that already existed."""
    ds = ds_uvw_3d.assign(c=lambda d: d["u"])
    try:
        advection(ds, scalar="c", components=("u", "v"), dims=("lon", "depth"))
    except ValueError as exc:
        assert "not yet" not in str(exc)


def test_advection_operator_forwards_three_dims(ds_uvw_3d):
    from xrops.ocn import Advection

    ds = ds_uvw_3d.assign(c=lambda d: d["u"])
    op = Advection("c", components=("u", "v", "w"), dim=("lon", "lat", "depth"))
    assert op.get_config()["dim"] == ("lon", "lat", "depth")
    direct = advection(
        ds, scalar="c", components=("u", "v", "w"), dims=("lon", "lat", "depth")
    )
    np.testing.assert_allclose(
        op(ds)["c_advection"].values, direct["c_advection"].values, atol=0.0
    )


def test_advection_rejects_staggered_vertical_grid(ds_uvw_3d):
    """``w`` on ``depth_w`` would broadcast into a 4-D result, not align."""
    ds = ds_uvw_3d.assign(c=lambda d: d["u"])
    staggered = ds.assign(
        w=xr.DataArray(
            ds["w"].values,
            dims=("depth_w", "lat", "lon"),
            coords={
                "depth_w": ds["depth"].values + 2.5,
                "lat": ds["lat"],
                "lon": ds["lon"],
            },
        )
    )
    with pytest.raises(ValueError, match="Staggered grids are not supported"):
        advection(
            staggered,
            scalar="c",
            components=("u", "v", "w"),
            dims=("lon", "lat", "depth"),
        )


def test_advection_rejects_scalar_missing_the_vertical_dim(ds_uvw_3d):
    ds = ds_uvw_3d.assign(c=lambda d: d["u"].isel(depth=0))
    with pytest.raises(ValueError, match="does not span"):
        advection(
            ds, scalar="c", components=("u", "v", "w"), dims=("lon", "lat", "depth")
        )


def test_coriolis_parameter_is_lazy_on_dask_and_keeps_coords():
    lat = xr.DataArray(
        np.linspace(-60.0, 60.0, 7), dims="lat", name="lat"
    ).assign_coords(lat=np.linspace(-60.0, 60.0, 7))
    f = coriolis_parameter(lat.chunk({"lat": 3}))
    assert f.chunks is not None
    np.testing.assert_allclose(
        f.values, 2.0 * 7.292115e-5 * np.sin(np.deg2rad(lat.values)), rtol=1e-12
    )
    assert f["lat"].equals(lat["lat"])


def test_coriolis_parameter_has_no_attributes_of_the_latitude():
    attrs = {"units": "degrees_north", "standard_name": "latitude"}
    lat = xr.DataArray([10.0, 20.0], dims="lat", coords={"lat": [10.0, 20.0]})
    lat["lat"].attrs = attrs
    f = coriolis_parameter(lat["lat"])
    assert f.attrs == {}
    assert f.name is None
    assert f["lat"].attrs == attrs
