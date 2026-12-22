"""`geocontracts.cf`: coordinate validators, time decoding, renames."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from geocontracts.cf import (
    check_dataset_coords,
    decode_cf_time,
    rename_coords,
    rename_from_cf_standard_names,
    rename_to_cf_standard_names,
    validate_latitude,
    validate_longitude,
    validate_time,
)


@pytest.fixture
def ds_global() -> xr.Dataset:
    """A tiny 3-year daily global dataset."""
    time = pd.date_range("2000-01-01", "2002-12-31", freq="1D")
    lat = np.linspace(-60.0, 60.0, 7)
    lon = np.linspace(-170.0, 170.0, 9)
    rng = np.random.default_rng(42)
    data = rng.standard_normal((len(time), len(lat), len(lon)))
    return xr.Dataset(
        {"ssh": (("time", "lat", "lon"), data)},
        coords={"time": time, "lat": lat, "lon": lon},
    )


def _ds_with_cf_attrs(**kwargs) -> xr.Dataset:
    """Build a tiny Dataset whose data-vars each carry a ``standard_name`` attr."""
    data_vars = {}
    for name, standard_name in kwargs.items():
        da = xr.DataArray([1.0, 2.0], dims="x")
        if standard_name is not None:
            da.attrs["standard_name"] = standard_name
        data_vars[name] = da
    return xr.Dataset(data_vars)


def test_validate_longitude_renames_and_wraps():
    ds = xr.Dataset(
        {"x": (("longitude",), np.array([0.0]))},
        coords={"longitude": np.array([200.0])},
    )
    out = validate_longitude(ds)
    assert "lon" in out.coords
    assert "longitude" not in out.coords
    np.testing.assert_allclose(out["lon"].values, np.array([-160.0]))
    assert out["lon"].attrs["units"] == "degrees_east"
    assert out["lon"].attrs["standard_name"] == "longitude"


def test_validate_longitude_preserves_existing_attrs():
    ds = xr.Dataset(
        coords={"lon": xr.DataArray([10.0], attrs={"provenance": "ERA5"})},
    )
    out = validate_longitude(ds)
    assert out["lon"].attrs["provenance"] == "ERA5"
    assert out["lon"].attrs["units"] == "degrees_east"


def test_validate_latitude_renames_and_wraps():
    ds = xr.Dataset(coords={"latitude": np.array([100.0])})
    out = validate_latitude(ds)
    assert "lat" in out.coords and "latitude" not in out.coords
    np.testing.assert_allclose(out["lat"].values, np.array([-80.0]))
    assert out["lat"].attrs["units"] == "degrees_north"


def test_validate_longitude_raises_when_missing():
    ds = xr.Dataset({"x": ("foo", [1.0])}, coords={"foo": [0.0]})
    with pytest.raises(KeyError, match="longitude"):
        validate_longitude(ds)


def test_rename_coords_ignores_missing_keys():
    ds = xr.Dataset(coords={"lon": [1.0]})
    out = rename_coords(ds, {"longitude": "lon", "time": "t"})
    assert list(out.coords) == ["lon"]


def test_decode_cf_time_with_units():
    ds = xr.Dataset({"ssh": ("time", [1.0, 2.0])}, coords={"time": [0, 1]})
    out = decode_cf_time(ds, units="days since 2000-01-01")
    assert np.issubdtype(out["time"].dtype, np.datetime64)


def test_decode_cf_time_noop_when_already_datetime():
    time = pd.date_range("2000-01-01", periods=3)
    ds = xr.Dataset({"ssh": ("time", [1.0, 2.0, 3.0])}, coords={"time": time})
    out = decode_cf_time(ds)
    xr.testing.assert_identical(ds, out)


def test_decode_cf_time_no_units_no_op_for_integers():
    ds = xr.Dataset({"ssh": ("time", [1.0])}, coords={"time": [42]})
    out = decode_cf_time(ds)
    assert out["time"].values[0] == 42


def test_validate_time_coerces_string():
    ds = xr.Dataset({"ssh": ("time", [1.0])}, coords={"time": ["2000-01-01"]})
    out = validate_time(ds)
    assert np.issubdtype(out["time"].dtype, np.datetime64)


def test_validate_time_noop_already_datetime():
    time = pd.date_range("2000-01-01", periods=3)
    ds = xr.Dataset({"ssh": ("time", [1.0, 2.0, 3.0])}, coords={"time": time})
    out = validate_time(ds)
    assert np.issubdtype(out["time"].dtype, np.datetime64)


def test_validate_time_does_not_mutate_input():
    time = pd.date_range("2000-01-01", periods=2)
    ds = xr.Dataset({"ssh": ("time", [1.0, 2.0])}, coords={"time": time})
    _ = validate_time(ds)
    xr.testing.assert_identical(
        ds["time"], xr.DataArray(time, dims="time", name="time")
    )


def test_check_dataset_coords_passes_valid(ds_global):
    ds = validate_longitude(validate_latitude(ds_global))
    check_dataset_coords(ds, require=("time", "lat", "lon"))


def test_check_dataset_coords_raises_on_missing():
    ds = xr.Dataset(coords={"lat": [0.0], "lon": [0.0]})
    with pytest.raises(AssertionError, match="time"):
        check_dataset_coords(ds)


def test_check_dataset_coords_custom_require(ds_global):
    check_dataset_coords(ds_global, require=("time",))


def test_check_dataset_coords_validate_false_skips_roundtrip(ds_global):
    check_dataset_coords(ds_global, require=("time", "lat", "lon"), validate=False)


def test_check_dataset_coords_sorted_missing_in_message():
    ds = xr.Dataset()
    with pytest.raises(AssertionError, match="lat") as exc_info:
        check_dataset_coords(ds, require=("time", "lat", "lon"))
    assert "lon" in str(exc_info.value)
    assert "time" in str(exc_info.value)


def test_check_dataset_coords_rejects_data_var_with_required_name():
    """A data variable named ``time`` does not satisfy the schema —
    ``.sel(time=...)`` and other coord-based ops still need the name to
    be a coordinate."""
    ds = xr.Dataset({"time": ("row", [0, 1, 2])})
    with pytest.raises(AssertionError, match="time"):
        check_dataset_coords(ds, require=("time",))


def test_validate_time_unit_seconds_since_epoch():
    """Numeric times need an explicit ``unit`` — without it,
    pandas would interpret 1.0 as one nanosecond past the epoch."""
    ds = xr.Dataset({"ssh": ("time", [1.0])}, coords={"time": [1.0]})
    out = validate_time(ds, unit="s")
    assert out["time"].values[0] == np.datetime64("1970-01-01T00:00:01")


def test_validate_time_preserves_attrs():
    time = pd.date_range("2000-01-01", periods=2)
    ds = xr.Dataset({"ssh": ("time", [1.0, 2.0])}, coords={"time": time})
    ds["time"].attrs["standard_name"] = "time"
    ds["time"].attrs["axis"] = "T"
    out = validate_time(ds)
    assert out["time"].attrs == {"standard_name": "time", "axis": "T"}


def test_rename_to_cf_renames_annotated_vars():
    ds = _ds_with_cf_attrs(
        ssh="sea_surface_height_above_geoid",
        sst="sea_surface_temperature",
    )
    out = rename_to_cf_standard_names(ds)
    assert "sea_surface_height_above_geoid" in out.data_vars
    assert "sea_surface_temperature" in out.data_vars
    assert "ssh" not in out.data_vars
    assert "sst" not in out.data_vars


def test_rename_to_cf_leaves_unannotated_unchanged():
    ds = _ds_with_cf_attrs(ssh="sea_surface_height_above_geoid", myvar=None)
    out = rename_to_cf_standard_names(ds)
    assert "myvar" in out.data_vars


def test_rename_to_cf_already_cf_named_is_noop():
    """If the variable name already equals its standard_name, nothing changes."""
    ds = _ds_with_cf_attrs(
        sea_surface_height_above_geoid="sea_surface_height_above_geoid"
    )
    out = rename_to_cf_standard_names(ds)
    assert "sea_surface_height_above_geoid" in out.data_vars


def test_rename_to_cf_include_coords_false_skips_coords():
    ds = _ds_with_cf_attrs(ssh="sea_surface_height_above_geoid")
    # Add a coord with a standard_name attr
    ds = ds.assign_coords(
        mycoord=xr.DataArray([0.0, 1.0], dims="x", attrs={"standard_name": "depth"})
    )
    out = rename_to_cf_standard_names(ds, include_coords=False)
    # data var was renamed
    assert "sea_surface_height_above_geoid" in out.data_vars
    # coord was not renamed
    assert "mycoord" in out.coords
    assert "depth" not in out.coords


def test_rename_to_cf_include_coords_true_renames_coords():
    ds = _ds_with_cf_attrs(ssh="sea_surface_height_above_geoid")
    ds = ds.assign_coords(
        mycoord=xr.DataArray([0.0, 1.0], dims="x", attrs={"standard_name": "depth"})
    )
    out = rename_to_cf_standard_names(ds, include_coords=True)
    assert "depth" in out.coords
    assert "mycoord" not in out.coords


def test_rename_to_cf_collision_raises():
    ds = _ds_with_cf_attrs(
        a="sea_surface_height_above_geoid",
        b="sea_surface_height_above_geoid",
    )
    with pytest.raises(ValueError, match="sea_surface_height_above_geoid"):
        rename_to_cf_standard_names(ds)


def test_rename_from_cf_known_name_is_renamed():
    """A registered CF standard_name is renamed to the canonical name."""
    ds = xr.Dataset({"sea_surface_height_above_geoid": xr.DataArray([1.0], dims="x")})
    out = rename_from_cf_standard_names(ds)
    assert "ssh" in out.data_vars
    assert "sea_surface_height_above_geoid" not in out.data_vars


def test_rename_from_cf_already_canonical_passthrough():
    """A single-word canonical name like 'ssh' passes through silently."""
    ds = xr.Dataset({"ssh": xr.DataArray([1.0], dims="x")})
    out = rename_from_cf_standard_names(ds)
    assert "ssh" in out.data_vars


def test_rename_from_cf_unknown_cf_shaped_passthrough():
    """An unknown multi-word name passes through when fallback='passthrough'."""
    ds = xr.Dataset({"unknown_cf_quantity": xr.DataArray([1.0], dims="x")})
    out = rename_from_cf_standard_names(ds, fallback="passthrough")
    assert "unknown_cf_quantity" in out.data_vars


def test_rename_from_cf_unknown_cf_shaped_raise():
    """An unknown multi-word name raises when fallback='raise'."""
    ds = xr.Dataset({"unknown_cf_quantity": xr.DataArray([1.0], dims="x")})
    with pytest.raises(KeyError, match="unknown_cf_quantity"):
        rename_from_cf_standard_names(ds, fallback="raise")


def test_rename_from_cf_single_word_never_raises():
    """Single-word names (already canonical) never raise even with fallback='raise'."""
    ds = xr.Dataset({"ssh": xr.DataArray([1.0], dims="x")})
    out = rename_from_cf_standard_names(ds, fallback="raise")
    assert "ssh" in out.data_vars


def test_rename_from_cf_include_coords_false_skips_coords():
    ds = xr.Dataset({"sea_surface_height_above_geoid": xr.DataArray([1.0], dims="x")})
    ds = ds.assign_coords(eastward_sea_water_velocity=xr.DataArray([0.0], dims="x"))
    out = rename_from_cf_standard_names(ds, include_coords=False)
    # data var renamed
    assert "ssh" in out.data_vars
    # coord not renamed
    assert "eastward_sea_water_velocity" in out.coords


def test_rename_from_cf_include_coords_true_renames_coords():
    ds = xr.Dataset({"sea_surface_height_above_geoid": xr.DataArray([1.0], dims="x")})
    ds = ds.assign_coords(eastward_sea_water_velocity=xr.DataArray([0.0], dims="x"))
    out = rename_from_cf_standard_names(ds, include_coords=True)
    assert "uo" in out.coords
    assert "eastward_sea_water_velocity" not in out.coords


def test_round_trip_to_cf_and_back():
    """rename_from_cf(rename_to_cf(ds)) is identity for registry-known vars."""
    ds = _ds_with_cf_attrs(
        ssh="sea_surface_height_above_geoid",
        sst="sea_surface_temperature",
    )
    out_cf = rename_to_cf_standard_names(ds)
    out_back = rename_from_cf_standard_names(out_cf)
    # Variable names should be restored to their canonical forms
    assert "ssh" in out_back.data_vars
    assert "sst" in out_back.data_vars


def test_rename_from_cf_strict_skips_underscored_canonicals():
    """Registered canonical names that legitimately contain underscores
    (e.g. ``ice_conc``, ``air_temperature_daily_mean``) must not be
    flagged as unknown CF standard_names in strict mode — they're
    already canonical even though they contain underscores."""
    ds = xr.Dataset(
        {
            "ice_conc": xr.DataArray([1.0], dims="x"),
            "air_temperature_daily_mean": xr.DataArray([1.0], dims="x"),
        }
    )
    out = rename_from_cf_standard_names(ds, fallback="raise")
    assert "ice_conc" in out.data_vars
    assert "air_temperature_daily_mean" in out.data_vars


def test_rename_from_cf_invalid_fallback_raises():
    ds = xr.Dataset({"unknown_cf_quantity": xr.DataArray([1.0], dims="x")})
    with pytest.raises(ValueError, match="fallback"):
        rename_from_cf_standard_names(ds, fallback="pass_through")


def test_rename_to_cf_existing_target_raises_with_clear_message():
    """If a non-renamed variable already has the target CF name, surface
    a helpful error before xarray's generic rename-collision message."""
    ds = _ds_with_cf_attrs(ssh="sea_surface_height_above_geoid")
    ds["sea_surface_height_above_geoid"] = xr.DataArray([0.0, 0.0], dims="x")
    with pytest.raises(ValueError, match="already exists"):
        rename_to_cf_standard_names(ds)


def test_rename_to_cf_dim_coord_renames_dimension_too():
    """Renaming a dimension coord (e.g. ``lat`` with
    standard_name='latitude') also renames the corresponding dim. This
    test locks in that behavior so accidental dim-renaming doesn't
    regress silently."""
    ds = xr.Dataset(
        {"ssh": (("lat",), [1.0, 2.0])},
        coords={
            "lat": xr.DataArray(
                [0.0, 1.0], dims="lat", attrs={"standard_name": "latitude"}
            )
        },
    )
    out = rename_to_cf_standard_names(ds, include_coords=True)
    assert "latitude" in out.dims
    assert "lat" not in out.dims
