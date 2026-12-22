"""The ocean mask of a depth field, and the depth that agrees with it."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from xrops.mask import BathymetryToMask, bathymetry_to_mask


pytest.importorskip("skimage", reason="mask morphology needs the [image] extra")


def _dataset(depth: np.ndarray) -> xr.Dataset:
    ny, nx = depth.shape
    return xr.Dataset(
        {
            "bathymetry": (
                ("lat", "lon"),
                depth.astype("float32"),
                {"units": "m", "positive": "down"},
            )
        },
        coords={"lat": np.arange(ny) * 0.25, "lon": np.arange(nx) * 0.25},
    )


@pytest.fixture
def basin() -> xr.Dataset:
    """Open ocean in the west, land in the east, and one of each defect."""
    depth = np.full((20, 30), 4000.0)
    depth[:, 18:] = -300.0
    depth[5, 5] = -2.0  # an island of one cell
    depth[10:12, 25] = 40.0  # a lake of two cells
    depth[15, 18:21] = 60.0  # an inlet one cell wide
    depth[0, 0] = 3.0  # a shallow cell
    return _dataset(depth)


def test_small_islands_lakes_and_inlets_are_removed(basin):
    out = bathymetry_to_mask(basin, min_area_cells=4)

    expected = np.zeros((20, 30), dtype=bool)
    expected[:, :18] = True
    np.testing.assert_array_equal(out["mask"].values.astype(bool), expected)
    # the island takes the depth around it, not a 20 m seamount
    assert out["bathymetry"].values[5, 5] == 4000.0


def test_an_island_and_a_lake_of_the_minimum_size_stay():
    depth = np.full((20, 30), 1000.0)
    depth[:, 15:] = -1.0
    depth[5:7, 5:7] = -1.0
    depth[5:8, 20:23] = 50.0
    out = bathymetry_to_mask(_dataset(depth), min_area_cells=4, remove_spurs=False)
    np.testing.assert_array_equal(out["mask"].values == 1, depth > 0)


def test_fill_lakes_false_keeps_the_lake(basin):
    out = bathymetry_to_mask(basin, fill_lakes=False, remove_spurs=False)
    assert out["mask"].values[10:12, 25].all()
    assert out["mask"].values[5, 5] == 1


def test_a_strait_of_one_cell_stays_without_the_spur_step():
    depth = np.full((20, 21), 500.0)
    depth[:, 10] = -1.0
    depth[9, 10] = 300.0  # Gibraltar on a coarse grid
    ds = _dataset(depth)
    assert bathymetry_to_mask(ds)["mask"].values[9, 10] == 0
    kept = bathymetry_to_mask(ds, remove_spurs=False)
    assert kept["mask"].values[9, 10] == 1


@pytest.mark.parametrize("min_depth", [0.0, 20.0])
@pytest.mark.parametrize("remove_spurs", [False, True])
def test_mask_and_depth_agree_in_every_cell(min_depth, remove_spurs):
    rng = np.random.default_rng(0)
    depth = rng.normal(30.0, 100.0, (40, 50))
    depth[rng.random(depth.shape) < 0.05] = np.nan
    out = bathymetry_to_mask(
        _dataset(depth), min_depth=min_depth, remove_spurs=remove_spurs
    )
    wet = out["mask"].values == 1
    assert 0 < wet.sum() < wet.size
    np.testing.assert_array_equal(out["bathymetry"].values > 0, wet)
    assert (out["bathymetry"].values[wet] >= min_depth).all()


def test_a_min_depth_of_zero_disables_the_floor(basin):
    floored = bathymetry_to_mask(basin, min_area_cells=1, remove_spurs=False)
    assert floored["bathymetry"].values[0, 0] == 20.0
    out = bathymetry_to_mask(basin, min_depth=0, min_area_cells=1, remove_spurs=False)
    np.testing.assert_array_equal(out["bathymetry"], basin["bathymetry"].clip(min=0.0))


def test_a_field_without_ocean_gives_an_empty_mask():
    out = bathymetry_to_mask(_dataset(np.full((1, 3), -5.0)))
    assert not out["mask"].any()
    assert not out["bathymetry"].any()


def test_attributes_dtype_and_history(basin):
    out = bathymetry_to_mask(basin, mask_name="wet")
    assert out["wet"].dtype == np.int8
    assert out["wet"].attrs["flag_meanings"] == "land ocean"
    np.testing.assert_array_equal(out["wet"].attrs["flag_values"], [0, 1])
    assert out["bathymetry"].dtype == np.float32
    assert out["bathymetry"].attrs == basin["bathymetry"].attrs
    assert out.attrs["mask_history"] == (
        "bathymetry_to_mask(min_depth=20.0, min_area_cells=4, fill_lakes=True, "
        "remove_spurs=True, largest_only=False)"
    )
    assert "mask_history" not in basin.attrs


def test_other_dimension_names_and_order(basin):
    ds = basin.rename(lat="y", lon="x").transpose("x", "y")
    out = bathymetry_to_mask(ds, lon="x", lat="y")
    assert out["mask"].dims == out["bathymetry"].dims == ("x", "y")
    np.testing.assert_array_equal(
        out["mask"].transpose("y", "x"), bathymetry_to_mask(basin)["mask"]
    )


def test_an_elevation_and_a_negative_floor_are_refused(basin):
    with pytest.raises(ValueError, match="min_depth"):
        bathymetry_to_mask(basin, min_depth=-1.0)
    basin["bathymetry"].attrs["positive"] = "up"
    with pytest.raises(ValueError, match="positive up"):
        bathymetry_to_mask(basin)


def test_gridax_sees_the_same_wet_cells(basin):
    mask2d = pytest.importorskip("gridax").Mask2D
    out = bathymetry_to_mask(basin)
    from_mask = mask2d.from_mask(np.pad(out["mask"].values == 1, 1))
    from_depth = mask2d.from_bathymetry(np.pad(out["bathymetry"].values, 1))
    np.testing.assert_array_equal(from_mask.wet(), from_depth.wet())
    np.testing.assert_array_equal(
        np.asarray(from_mask.wet())[1:-1, 1:-1], out["mask"].values == 1
    )


def test_the_operator_matches_the_function(basin):
    op = BathymetryToMask(min_depth=50.0, remove_spurs=False)
    xr.testing.assert_identical(
        op(basin), bathymetry_to_mask(basin, min_depth=50.0, remove_spurs=False)
    )
    assert BathymetryToMask.from_state(op.state).get_config() == op.get_config()


def test_largest_only_drops_a_lake_and_keeps_the_islands():
    depth = np.full((20, 30), 1000.0)
    depth[:, 15:] = -1.0
    depth[5:7, 5:7] = -1.0  # an island
    depth[5:15, 18:28] = 50.0  # a lake of 100 cells
    ds = _dataset(depth)
    assert int(bathymetry_to_mask(ds)["mask"].values[10, 20]) == 1
    out = bathymetry_to_mask(ds, largest_only=True)
    depth[:, 15:] = -1.0
    np.testing.assert_array_equal(out["mask"].values == 1, depth > 0)
    xr.testing.assert_identical(BathymetryToMask(largest_only=True)(ds), out)
