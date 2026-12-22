"""The basin bundle: its layout, the volume it keeps, its coast and its forcing."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from geocontracts import BBox

from xrops.geom import mercator_local_grid
from xrops.ocn import (
    BASIN_BUNDLE_VERSION,
    BuildBasinBundle,
    build_basin_bundle,
    open_basin_bundle,
    validate_basin_bundle,
)


pytest.importorskip("skimage", reason="mask morphology needs the [image] extra")

BOX = BBox(-20.0, 10.0, 30.0, 50.0)


def _gebco(box: BBox = BOX, step: float = 0.125, lake: bool = True) -> xr.Dataset:
    """A sea floor that slopes down west of a coast at 0°E, with a lake inland."""
    lat = np.arange(box.lat_min + step / 2, box.lat_max, step)
    lon = np.arange(box.lon_min + step / 2, box.lon_min + box.width, step)
    depth = np.broadcast_to(np.maximum(-200.0 * lon, 0.0), (lat.size, lon.size)).copy()
    if lake:
        depth[np.ix_((lat > 38) & (lat < 42), (lon > 4) & (lon < 8))] = 90.0
    return xr.Dataset(
        {
            "bathymetry": (
                ("lat", "lon"),
                depth.astype("float32"),
                {"units": "m", "positive": "down"},
            )
        },
        coords={"lat": lat, "lon": lon},
        attrs={"release": "gebco_test", "elevation_sha256": "abc"},
    )


def _era5(box: BBox = BOX, step: float = 0.5, lsm: bool = True) -> xr.Dataset:
    """ERA5 as it comes: north first, longitudes 0 to 360, strong stress on land."""
    lat = np.arange(box.lat_max + 1, box.lat_min - 1.1, -step)
    lon = np.arange(box.lon_min - 1, box.lon_min + box.width + 1.1, step)
    land = np.broadcast_to(lon >= 0.0, (lat.size, lon.size))
    wind = np.broadcast_to((0.01 * (lat - 30.0))[:, None], land.shape)
    dims = ("latitude", "longitude")
    ds = xr.Dataset(
        {
            "tau_x": (dims, np.where(land, 9.0, wind)),
            "tau_y": (dims, np.where(land, 9.0, 0.02)),
            "qnet": (dims, np.where(land, -900.0, 50.0), {"positive": "down"}),
        },
        coords={"latitude": lat, "longitude": lon % 360.0},
        attrs={"title": "era5 test"},
    ).sortby("longitude")
    if lsm:
        ds["lsm"] = xr.where(ds["longitude"] < 180.0, 1.0, 0.0) * xr.ones_like(
            ds["tau_x"]
        )
    return ds


@pytest.fixture
def grid() -> xr.Dataset:
    return mercator_local_grid(BOX, ref_lat=40.0, nx=60, ny=44)


@pytest.fixture
def bundle(grid: xr.Dataset) -> xr.Dataset:
    return build_basin_bundle(_gebco(), _era5(), grid, name="test")


def test_the_layout(bundle, grid):
    assert dict(bundle.sizes) == {"y": 44, "x": 60}
    assert set(bundle.data_vars) == {"bathymetry", "mask", "tau_x", "tau_y", "heat"}
    for name in ("lon", "lat"):
        assert bundle[name].dims == ("y", "x")
        np.testing.assert_allclose(bundle[name], grid[name], atol=1e-12)
    xr.testing.assert_equal(bundle["x"], grid["x"])
    assert bundle["mask"].dtype == "int8"
    assert {bundle[n].dtype.name for n in ("bathymetry", "tau_x", "heat")} == {
        "float32"
    }
    attrs = bundle.attrs
    assert attrs["basin_layout_version"] == BASIN_BUNDLE_VERSION
    assert attrs["geometry_kind"] == "real_basin"
    assert attrs["lon_bounds"] == pytest.approx([-20.0, 10.0])
    assert attrs["lat_bounds"] == pytest.approx([30.0, 50.0])
    assert attrs["ref_lat_deg"] == 40.0
    # 2Ω sin φ and 2Ω cos φ / R at 40°N
    assert attrs["f0"] == pytest.approx(9.37e-5, rel=1e-3)
    assert attrs["beta"] == pytest.approx(1.754e-11, rel=1e-3)
    assert "gebco_test" in attrs["source"] and "era5 test" in attrs["source"]
    assert attrs["elevation_sha256"] == "abc"


def test_the_coast_and_the_depth_agree(bundle):
    ocean = bundle["mask"] == 1
    # the coast is at 0°E, and the lake is not ocean
    xr.testing.assert_equal(ocean, (bundle["lon"] < 0.0).rename("mask"))
    assert bool(((bundle["bathymetry"] > 0) == ocean).all())
    assert float(bundle["bathymetry"].where(ocean).min()) >= 20.0


def test_the_volume_of_water_is_kept(grid):
    # no lake and no floor on the depth, so nothing is removed or deepened
    source = _gebco(lake=False)
    out = build_basin_bundle(
        source,
        _era5(),
        grid,
        name="test",
        min_depth=0.0,
        min_wet_fraction=1e-6,
        remove_spurs=False,
    )

    def volume(depth: xr.DataArray, lat_edges: np.ndarray, dlon: float) -> float:
        band = np.diff(np.sin(np.deg2rad(lat_edges)))
        return float((depth.values.sum(axis=1) * band).sum() * dlon)

    psi = np.arcsinh(np.tan(np.deg2rad([30.0, 50.0])))
    edges = np.rad2deg(np.arctan(np.sinh(np.linspace(*psi, 45))))
    before = volume(source["bathymetry"], np.linspace(30, 50, 161), 0.125)
    after = volume(out["bathymetry"], edges, 0.5)
    # both fields are float32
    assert after == pytest.approx(before, rel=1e-6)


@pytest.mark.parametrize("lsm", [True, False])
def test_the_forcing_is_that_of_the_sea(grid, lsm):
    out = build_basin_bundle(_gebco(), _era5(lsm=lsm), grid, name="test")
    ocean = out["mask"] == 1
    wind = 0.01 * (out["lat"] - 30.0)
    np.testing.assert_allclose(
        out["tau_x"].where(ocean, 0.0), wind.where(ocean, 0.0), atol=1e-6
    )
    np.testing.assert_allclose(out["heat"], xr.where(ocean, 50.0, 0.0), rtol=1e-6)
    np.testing.assert_allclose(out["tau_y"], xr.where(ocean, 0.02, 0.0), rtol=1e-6)


def test_the_smooth_fill():
    pytest.importorskip("functax")
    grid = mercator_local_grid(BOX, ref_lat=40.0, nx=30, ny=22)
    out = build_basin_bundle(
        _gebco(), _era5(), grid, name="test", coast_fill="laplacian"
    )
    ocean = out["mask"] == 1
    # a constant is harmonic; the solve stops at a relative residual of 1e-8
    np.testing.assert_allclose(out["tau_y"].where(ocean, 0.02), 0.02, rtol=1e-3)


def test_a_band_round_the_globe():
    box = BBox(0.0, 360.0, -60.0, -40.0)
    gebco = _gebco(box, step=1.0, lake=False)
    gebco["bathymetry"][:] = 3000.0
    lat, lon = np.arange(-38.0, -62.1, -1.0), np.arange(-180.0, 180.0, 1.0)
    # a wave that is continuous across the seam
    wave = np.broadcast_to(np.cos(np.deg2rad(lon)), (lat.size, lon.size))
    era5 = xr.Dataset(
        {n: (("lat", "lon"), wave) for n in ("tau_x", "tau_y", "qnet")},
        coords={"lat": lat, "lon": lon},
    )
    build = BuildBasinBundle(
        "band", lon_bounds=(0.0, 360.0), lat_bounds=(-60.0, -40.0), nx=180, ny=10
    )
    out = build(gebco, era5)
    assert out.attrs["geometry_kind"] == "spherical_cap"
    assert "Lx_m" not in out.attrs and "x" not in out.coords
    assert int(out["mask"].min()) == 1
    # linear interpolation at 1°: an error of at most h²/8 = 4e-5
    np.testing.assert_allclose(out["tau_x"], np.cos(np.deg2rad(out["lon"])), atol=5e-5)


@pytest.mark.parametrize("coast_fill", ["nearest", "laplacian"])
def test_the_coast_is_filled_across_the_seam(coast_fill):
    gebco = _gebco(BBox(0.0, 360.0, -60.0, -40.0), step=1.0, lake=False)
    gebco["bathymetry"][:] = 3000.0
    lat, lon = np.arange(-62.0, -37.0), np.arange(-180.0, 180.0)
    # land of the forcing from 0 to 7 E; the sea is 1 Pa west of it, 5 Pa east
    land = (lon >= 0.0) & (lon < 8.0)
    stress = np.where(lon < 0.0, 1.0, 5.0)
    era5 = xr.Dataset(
        {
            n: (("lat", "lon"), np.tile(row, (lat.size, 1)))
            for n, row in {
                "tau_x": stress,
                "tau_y": stress,
                "qnet": stress,
                "lsm": land.astype(float),
            }.items()
        },
        coords={"lat": lat, "lon": lon},
    )
    out = BuildBasinBundle(
        "band",
        lon_bounds=(0.0, 360.0),
        lat_bounds=(-60.0, -40.0),
        nx=360,
        ny=20,
        coast_fill=coast_fill,
    )(gebco, era5)
    # one degree from the 1 Pa sea and seven from the 5 Pa sea
    beside = out["tau_x"].values[:, 0]
    assert (beside < 2.0).all()


def test_the_operator_is_the_function(bundle):
    build = BuildBasinBundle(
        "test",
        lon_bounds=(-20.0, 10.0),
        lat_bounds=(30.0, 50.0),
        nx=60,
        ny=44,
        ref_lat=40.0,
    )
    xr.testing.assert_identical(build(_gebco(), _era5()), bundle)
    again = BuildBasinBundle(**build.get_config())
    assert again.get_config() == build.get_config()


def test_a_store_comes_back(bundle, tmp_path):
    path = tmp_path / "test.zarr"
    bundle.to_zarr(path, zarr_format=3, consolidated=False)
    xr.testing.assert_identical(open_basin_bundle(path), bundle)


def test_gridax_reads_the_mask(bundle):
    from gridax import Mask2D

    ocean = bundle["mask"].values == 1
    mask = Mask2D.from_mask(np.pad(ocean, 1))
    np.testing.assert_array_equal(np.asarray(mask.wet())[1:-1, 1:-1], ocean)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b: b.drop_vars("heat"), "no variable 'heat'"),
        (lambda b: b.drop_vars("x"), "no coordinate 'x'"),
        (lambda b: b.assign_coords(lon=0.0), r"'lon' is on \(\)"),
        (lambda b: b.assign_coords(lat=b["lat"] * np.nan), "'lat' is not finite"),
        (lambda b: b.assign_coords(x=-b["x"]), "'x' does not increase"),
        (lambda b: b.assign_attrs(basin_layout_version="0.1.0"), "version 0.1.0"),
        (lambda b: b.assign_attrs(geometry_kind="cube"), "'cube'"),
        (lambda b: b.drop_attrs(), "no attribute 'basin_layout_version'"),
        (lambda b: b.assign(mask=b["mask"] * 2), "values other than 0 and 1"),
        (lambda b: b.assign(mask=1 - b["mask"]), "not positive at sea"),
        (
            lambda b: b.assign(bathymetry=b["bathymetry"].where(b["mask"] == 1, -1.0)),
            "0 on land",
        ),
        (
            lambda b: b.assign(bathymetry=b["bathymetry"].where(b["mask"] == 1)),
            "'bathymetry' is not finite",
        ),
        (
            lambda b: b.assign(
                bathymetry=b["bathymetry"].where(b["mask"] == 0, np.inf)
            ),
            "'bathymetry' is not finite",
        ),
        (lambda b: b.assign(tau_x=b["tau_x"].T), r"'tau_x' is on \('x', 'y'\)"),
        (lambda b: b.assign(heat=b["heat"].assign_attrs(units="J m-2")), "'J m-2'"),
        (lambda b: b.assign(heat=b["heat"].where(b["mask"] == 0)), "not finite"),
        (
            lambda b: b.assign(tau_x=(b["tau_x"] + 1).assign_attrs(units="Pa")),
            "not 0 on land",
        ),
    ],
)
def test_the_validator_names_what_is_wrong(bundle, change, message):
    with xr.set_options(keep_attrs=True), pytest.raises(ValueError, match=message):
        validate_basin_bundle(change(bundle))


def test_errors_say_what_to_do(grid):
    def build(gebco=None, era5=None, target=grid, **options):
        return build_basin_bundle(
            _gebco() if gebco is None else gebco,
            _era5() if era5 is None else era5,
            target,
            name="test",
            **options,
        )

    small = BBox(-10.0, 5.0, 35.0, 45.0)
    with pytest.raises(ValueError, match=r"bathymetry spans .* does not cover"):
        build(gebco=_gebco(small))
    with pytest.raises(ValueError, match="one forcing cell wider"):
        build(era5=_era5(small))
    far = _era5().assign_coords(longitude=_era5()["longitude"] + 185.0)
    with pytest.raises(ValueError, match="forcing has nothing from"):
        build(era5=far)
    with pytest.raises(ValueError, match="mean over time"):
        build(era5=_era5().expand_dims(time=2))
    with pytest.raises(ValueError, match=r"no .*qnet"):
        build(era5=_era5().drop_vars("qnet"))
    up = _gebco()
    up["bathymetry"].attrs["positive"] = "up"
    with pytest.raises(ValueError, match="positive up"):
        build(gebco=up)
    with pytest.raises(ValueError, match="no ocean"):
        build(gebco=_gebco(lake=False) * 0)
    with pytest.raises(ValueError, match="min_wet_fraction"):
        build(min_wet_fraction=0.0)
    with pytest.raises(ValueError, match="coast_fill"):
        build(coast_fill="spline")
    turned = grid.assign_coords(lon=grid["lon"] + 0.1 * grid["lat"])
    with pytest.raises(ValueError, match="along longitudes and latitudes"):
        build(target=turned)
    with pytest.raises(ValueError, match="no coordinate"):
        build(target=grid.drop_vars("lon"))
    with pytest.raises(ValueError, match="increasing lat"):
        build(target=xr.Dataset(coords={"lat": [40.0, 35.0], "lon": [-5.0, -4.0]}))
