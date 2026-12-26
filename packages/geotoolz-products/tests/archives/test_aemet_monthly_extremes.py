"""The month's extremes in `AemetSource.get_monthly`, and `AemetArchive.backfill`."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from geocontracts import AIR_TEMPERATURE_MAX, TimeRange

from geoproducts import Station, StationCollection
from geoproducts.aemet import AemetArchive, AEMETCredentials, AemetError, AemetSource


# Fields of three rows AEMET served for station 3195 (Madrid, Retiro) in 2018.
MARCH = {
    "fecha": "2018-3",
    "tm_max": "12.6",
    "tm_min": "5.1",
    "ta_max": "20.8(28)",
    "ta_min": "-0.3(22)",
    "p_mes": "140.7",
    "p_max": "23.7(10)",
    "np_010": "18",
    "np_100": "6",
    "np_300": "0",
    "nt_30": "0",
    "nt_00": "1",
    "nw_55": "7",
    "nw_91": "0",
    "w_racha": "25/23.3(01)",
    "q_max": "948.3(27)",
    "q_min": "907.3(01)",
    "hr": "67",
}
JULY = {
    "fecha": "2018-7",
    "ta_max": "35.3(31)",
    "p_max": "0.0(--)",
    "nt_30": "26",
    "w_racha": "23/12.5(04)",
}
YEAR = {"fecha": "2018-13", "ta_max": "39.9(03/ago)", "nt_30": "86", "np_100": "20"}


def _monthly(rows: list[dict[str, Any]], monkeypatch, **kwargs) -> xr.Dataset:
    """`get_monthly` for 2018 when AEMET answers ``rows``."""
    source = AemetSource(credentials=AEMETCredentials(api_key="t"), max_workers=1)
    monkeypatch.setattr(source, "_get_json", lambda path: rows)
    return source.get_monthly(
        ["3195"], time=TimeRange.parse("2018-01-01", "2018-12-31"), **kwargs
    )


def test_monthly_keeps_the_extremes_and_their_day(monkeypatch):
    ds = _monthly([YEAR, MARCH, JULY], monkeypatch).sel(station="3195")
    march = ds.sel(time="2018-03-01")
    expected = {
        "air_temperature_daily_max": 12.6,  # the mean of the daily maxima
        "air_temperature_max": 20.8,  # the highest of the month
        "air_temperature_max_day": 28,
        "air_temperature_min": -0.3,
        "air_temperature_min_day": 22,
        "precipitation_amount_daily_max": 23.7,
        "precipitation_amount_daily_max_day": 10,
        "wind_speed_of_gust_daily": 23.3,
        "wind_speed_of_gust_daily_day": 1,
        "wind_from_direction_of_gust": 250,
        "surface_pressure_max_hpa": 948.3,
        "surface_pressure_max_hpa_day": 27,
        "surface_pressure_min_hpa": 907.3,
        "surface_pressure_min_hpa_day": 1,
        "relative_humidity": 67,
        "days_precip_ge_1mm": 18,
        "days_precip_ge_10mm": 6,
        "days_precip_ge_30mm": 0,
        "days_tmax_ge_30c": 0,
        "days_tmin_le_0c": 1,
        "days_wind_ge_55kmh": 7,
        "days_wind_ge_91kmh": 0,
    }
    assert {name: float(march[name]) for name in expected} == expected


def test_annual_row_is_not_a_month(monkeypatch):
    ds = _monthly([YEAR, MARCH, JULY], monkeypatch)
    assert float(ds["air_temperature_max"].max()) == 35.3
    assert float(ds["days_tmax_ge_30c"].max()) == 26


def test_dry_month_has_zero_rain_and_no_day(monkeypatch):
    july = _monthly([JULY], monkeypatch).sel(station="3195", time="2018-07-01")
    assert float(july["precipitation_amount_daily_max"]) == 0.0
    assert np.isnan(july["precipitation_amount_daily_max_day"])


def test_a_day_the_month_does_not_have_is_dropped(monkeypatch):
    rows = [{"fecha": "2018-2", "ta_max": "21.0(30)"}]
    feb = _monthly(rows, monkeypatch).sel(station="3195", time="2018-02-01")
    assert float(feb["air_temperature_max"]) == 21.0
    assert np.isnan(feb["air_temperature_max_day"])


def test_the_day_gives_the_date(monkeypatch):
    """The example of the `get_monthly` docstring."""
    ds = _monthly([MARCH], monkeypatch).sel(station="3195")
    date = ds["time"] + (ds["air_temperature_max_day"] - 1) * np.timedelta64(1, "D")
    assert date.sel(time="2018-03-01").values == np.datetime64("2018-03-28")
    assert np.isnat(date.sel(time="2018-04-01").values)


def test_extremes_can_be_selected(monkeypatch):
    wanted = [AIR_TEMPERATURE_MAX, "ta_min", "days_tmax_ge_30c"]
    ds = _monthly([MARCH], monkeypatch, variables=wanted)
    assert set(ds.data_vars) == {
        "air_temperature_max",
        "air_temperature_min",
        "days_tmax_ge_30c",
    }


def test_day_counts_stay_numbers_in_netcdf(monkeypatch, tmp_path):
    """``units="days"`` would come back from a file as a timedelta."""
    _monthly([MARCH], monkeypatch).to_netcdf(tmp_path / "m.nc")
    with xr.open_dataset(tmp_path / "m.nc") as ds:
        assert ds["days_precip_ge_1mm"].dtype == np.float64
        assert ds["air_temperature_max_day"].dtype == np.float64


# ---- backfill -------------------------------------------------------------


@pytest.fixture
def archive(tmp_path) -> AemetArchive:
    """An empty archive whose source answers March 2018 for any station."""

    def get_monthly(stations, *, time):
        return xr.Dataset(
            {"air_temperature_max": (("station", "time"), [[20.8]])},
            coords={
                "station": list(stations),
                "time": pd.DatetimeIndex(["2018-03-01"]),
            },
        )

    source = MagicMock(spec=AemetSource)
    source.list_stations.return_value = StationCollection.from_iter(
        Station(id=i, name=i, lon=0.0, lat=40.0, source="aemet")
        for i in ("a", "b", "c")
    )
    source.get_monthly.side_effect = get_monthly
    return AemetArchive(root=tmp_path, source=source)


def _requested(archive: AemetArchive) -> list[tuple[str, int]]:
    """(station, first year) of each request, in order."""
    calls = archive.source.get_monthly.call_args_list
    return [(call.args[0][0], call.kwargs["time"].start.year) for call in calls]


def test_backfill_goes_on_after_an_interruption(archive):
    answer = archive.source.get_monthly.side_effect

    def fail_on_b(stations, *, time):
        if stations == ("b",):
            raise AemetError("quota")
        return answer(stations, time=time)

    archive.source.get_monthly.side_effect = fail_on_b
    with pytest.raises(AemetError):
        archive.backfill("aemet_monthly")
    assert set(archive.load("aemet_monthly")["station_id"]) == {"a"}

    archive.source.get_monthly.side_effect = answer
    assert archive.backfill("aemet_monthly") == ("b", "c")
    assert set(archive.load("aemet_monthly")["station_id"]) == {"a", "b", "c"}
    assert archive.backfill("aemet_monthly") == ()


def test_backfill_starts_each_station_where_its_record_starts(archive):
    stations = StationCollection(tuple(reversed(archive.load_stations().stations)))
    archive.backfill("aemet_monthly", stations=stations, since={"b": "1984-01-01"})
    assert _requested(archive) == [("c", 1920), ("b", 1984), ("a", 1920)]


def test_backfill_refuses_a_rolling_preset(archive):
    with pytest.raises(ValueError, match="cannot backfill 'aemet_hourly'"):
        archive.backfill("aemet_hourly")


def test_interrupted_write_keeps_the_stored_rows(archive, monkeypatch):
    archive.backfill("aemet_monthly", stations=archive.load_stations()[:1])

    def cut_short(self, path, **kwargs):
        path.write_bytes(b"half a file")
        raise KeyboardInterrupt

    monkeypatch.setattr("geopandas.GeoDataFrame.to_parquet", cut_short)
    with pytest.raises(KeyboardInterrupt):
        archive.backfill("aemet_monthly")
    monkeypatch.undo()
    assert set(archive.load("aemet_monthly")["station_id"]) == {"a"}
