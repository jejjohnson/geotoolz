"""ERA5 stresses and heat fluxes: the monthly form, and the names in the file."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest
from geocontracts import (
    L4_REANALYSIS_WIND,
    MSLHF,
    MSNLWRF,
    MSNSWRF,
    MSSHF,
    TAUX,
    TAUY,
    U10,
    V10,
    BBox,
    TimeRange,
    validate_dataset,
)

from geoproducts import CATALOG, describe
from geoproducts.cds import CDSCredentials, CDSSource


FLUXES = [TAUX, TAUY, MSNLWRF, MSNSWRF, MSLHF, MSSHF]
MONTHLY = CATALOG["era5.single_levels.monthly"].dataset_id
GULF_STREAM = BBox(-82.0, -40.0, 25.0, 45.0)


class FakeCdsClient:
    """Records the form and writes what ``fields`` says a CDS file holds."""

    def __init__(self, fields: dict[str, str] | None = None) -> None:
        self.fields = fields
        self.form: dict[str, Any] = {}

    def retrieve(self, dataset_id: str, form: dict[str, Any], target: str) -> None:
        self.form = form
        if self.fields is None:
            Path(target).write_text("stub")
            return
        import numpy as np
        import pandas as pd
        import xarray as xr

        time = pd.date_range("2022-01-01", "2023-12-01", freq="MS")
        xr.Dataset(
            {
                name: (
                    ("valid_time", "latitude", "longitude"),
                    np.full((time.size, 2, 3), 0.1, dtype="float32"),
                    {"units": units, "standard_name": "unknown"},
                )
                for name, units in self.fields.items()
            },
            coords={
                "valid_time": time,
                "latitude": [45.0, 44.75],
                "longitude": [-82.0, -81.75, -81.5],
            },
        ).to_netcdf(target)


def _source(client: FakeCdsClient, **kwargs: Any) -> CDSSource:
    return CDSSource(CDSCredentials("https://example", "abc"), client=client, **kwargs)


def _form(tmp_path: Path, time: TimeRange, **kwargs: Any) -> dict[str, Any]:
    client = FakeCdsClient()
    _source(client).download(
        MONTHLY, tmp_path / "x.nc", variables=FLUXES, time=time, **kwargs
    )
    return client.form


def test_the_monthly_form(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # whole years fetch nothing extra
        form = _form(tmp_path, TimeRange.parse("1993-01", "2023-12"), bbox=GULF_STREAM)
    assert form == {
        "product_type": "monthly_averaged_reanalysis",
        "variable": [
            "mean_eastward_turbulent_surface_stress",
            "mean_northward_turbulent_surface_stress",
            "mean_surface_net_long_wave_radiation_flux",
            "mean_surface_net_short_wave_radiation_flux",
            "mean_surface_latent_heat_flux",
            "mean_surface_sensible_heat_flux",
        ],
        "year": [str(year) for year in range(1993, 2024)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "time": ["00:00"],
        "area": [45.0, -82.0, 25.0, -40.0],
        "data_format": "netcdf",
    }


def test_months_of_two_part_years_warn_that_more_is_fetched(tmp_path):
    with pytest.warns(UserWarning, match="superset"):
        _form(tmp_path, TimeRange.parse("2022-11", "2023-02"))


def test_the_caller_can_ask_for_the_means_by_hour_of_day(tmp_path):
    by_hour = "monthly_averaged_reanalysis_by_hour_of_day"
    form = _form(
        tmp_path,
        TimeRange.parse("2023-01", "2023-01"),
        product_type=by_hour,
    )
    assert form["product_type"] == by_hour

    client = FakeCdsClient()
    _source(client, product_type=by_hour).download(MONTHLY, tmp_path / "y.nc")
    assert client.form["product_type"] == by_hour


def test_both_presets_list_the_stresses_and_fluxes():
    for name in ("era5.single_levels", "era5.single_levels.monthly"):
        assert set(FLUXES) <= set(describe(name).variables)


@pytest.mark.parametrize(
    "names",
    [
        ("avg_iews", "avg_inss", "avg_snlwrf", "avg_snswrf", "avg_slhtf", "avg_ishf"),
        ("metss", "mntss", "msnlwrf", "msnswrf", "mslhf", "msshf"),
    ],
    ids=["since-eccodes-2.39", "before"],
)
def test_open_gives_the_registry_names(names, tmp_path, monkeypatch):
    pytest.importorskip("netCDF4")
    monkeypatch.setenv("GEOPRODUCTS_CACHE", str(tmp_path))
    units = ["N m**-2"] * 2 + ["W m**-2"] * 4
    client = FakeCdsClient({**dict(zip(names, units, strict=True)), "sst": "K"})

    ds = _source(client).open(
        MONTHLY, variables=FLUXES, time=TimeRange.parse("2023-01", "2023-12")
    )

    assert set(ds.data_vars) == {v.name for v in FLUXES} | {"sst"}
    assert validate_dataset(ds, FLUXES).issues == []
    # stamped on the first of the month, so December is in the window
    assert ds.sizes["valid_time"] == 12


def test_an_era5_wind_meets_the_reanalysis_contract(tmp_path, monkeypatch):
    pytest.importorskip("netCDF4")
    monkeypatch.setenv("GEOPRODUCTS_CACHE", str(tmp_path))
    fields = {"u10": "m s**-1", "v10": "m s**-1", "lsm": "(0 - 1)", "t2m": "degC"}

    ds = _source(FakeCdsClient(fields)).open(
        MONTHLY, variables=[U10, V10], time=TimeRange.parse("2023-01", "2023-12")
    )

    for contract in L4_REANALYSIS_WIND:
        assert contract.check(ds).issues == []
    # only the spelling of units is corrected, never the unit
    assert ds["lsm"].attrs["units"] == "1"
    assert ds["t2m"].attrs == {"units": "degC", "standard_name": "unknown"}
    report = describe("era5.single_levels.monthly").contract.check(ds)
    assert {issue.variable for issue in report.errors()} == {"t2m"}
