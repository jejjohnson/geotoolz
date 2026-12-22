"""The CF standard-name rename operators; `geocontracts.cf` tests the functions."""

from __future__ import annotations

import xarray as xr

from xrops.cf.operators import RenameFromCFStandardNames, RenameToCFStandardNames


# ---------- helpers -----------------------------------------------------------


def _ds_with_cf_attrs(**kwargs) -> xr.Dataset:
    """Build a tiny Dataset whose data-vars each carry a ``standard_name`` attr."""
    data_vars = {}
    for name, standard_name in kwargs.items():
        da = xr.DataArray([1.0, 2.0], dims="x")
        if standard_name is not None:
            da.attrs["standard_name"] = standard_name
        data_vars[name] = da
    return xr.Dataset(data_vars)


# ---------- operators --------------------------------------------------------


def test_rename_to_cf_operator_applies():
    ds = _ds_with_cf_attrs(ssh="sea_surface_height_above_geoid")
    op = RenameToCFStandardNames()
    out = op(ds)
    assert "sea_surface_height_above_geoid" in out.data_vars


def test_rename_from_cf_operator_applies():
    ds = xr.Dataset({"sea_surface_height_above_geoid": xr.DataArray([1.0], dims="x")})
    op = RenameFromCFStandardNames()
    out = op(ds)
    assert "ssh" in out.data_vars


def test_rename_to_cf_operator_get_config_round_trip():
    op = RenameToCFStandardNames(include_coords=False)
    cfg = op.get_config()
    assert cfg == {"include_coords": False}
    op2 = RenameToCFStandardNames(**cfg)
    assert op2.include_coords is False


def test_rename_from_cf_operator_get_config_round_trip():
    op = RenameFromCFStandardNames(fallback="raise", include_coords=False)
    cfg = op.get_config()
    assert cfg == {"fallback": "raise", "include_coords": False}
    op2 = RenameFromCFStandardNames(**cfg)
    assert op2.fallback == "raise"
    assert op2.include_coords is False
