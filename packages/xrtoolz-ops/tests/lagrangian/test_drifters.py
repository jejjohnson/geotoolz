"""The readers of observed drifters (geotoolz #701).

The fixtures have the layout of the real files: gdp-v2.01.1 (ragged, hourly) and
one GL_TS_DC file per drifter of the Copernicus in-situ centre.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from geocontracts import BBox, TimeRange

from xrops.lagrangian import from_cmems_drifter, from_gdp, validate_trajectory


def _hours(start: str, count: int) -> np.ndarray:
    begin = np.datetime64(start, "ns")
    return begin + np.arange(count) * np.timedelta64(1, "h")


@pytest.fixture
def gdp() -> xr.Dataset:
    """Three drifters of 4, 3 and 5 positions; the last crosses the date line."""
    times = [
        _hours("2019-06-01", 4),
        _hours("2019-06-01T02", 3),
        _hours("2019-07-01", 5),
    ]
    lon = [
        [-60.0, -59.9, -59.8, -59.7],
        [10.0, 10.1, 10.2],
        [179.8, 179.9, -180, -179.9, -179.8],
    ]
    lat = [[35.0, 35.1, 35.2, 35.3], [40.0, 40.1, 40.2], [0.0] * 5]
    # GDP rounds its dates down to the day
    first = np.array([t[0] for t in times]).astype("datetime64[D]")
    last = np.array([t[-1] for t in times]).astype("datetime64[D]")
    return xr.Dataset(
        {
            "rowsize": ("traj", np.array([4, 3, 5], dtype=np.int32)),
            "WMO": ("traj", np.array([4101539, 6203000, 5100000], dtype=np.int32)),
            "typebuoy": ("traj", np.array([b"SVP ", b"SVPB", b"SVP"], dtype="S10")),
            "start_date": ("traj", first.astype("datetime64[ns]")),
            "end_date": ("traj", last.astype("datetime64[ns]")),
            "ve": ("obs", np.arange(12, dtype=np.float32), {"units": "m/s"}),
            "gap": ("obs", np.full(12, 3600.0, dtype=np.float32), {"units": "s"}),
            "drogue_status": ("obs", np.array([1, 1, 0, 0] + [1] * 8, dtype=bool)),
        },
        coords={
            "id": ("traj", np.array([300234061475430, 2578, 9421], dtype=np.int64)),
            "time": ("obs", np.concatenate(times)),
            "lon": ("obs", np.concatenate(lon)),
            "lat": ("obs", np.concatenate(lat)),
        },
    )


def test_gdp_puts_each_drifter_on_the_common_times(gdp: xr.Dataset) -> None:
    out = validate_trajectory(from_gdp(gdp))
    # sorted as in the archive; hours 0 to 4 of June 1 and 0 to 4 of July 1
    assert out.particle_id.values.tolist() == [300234061475430, 2578, 9421]
    assert out.sizes["time"] == 10
    np.testing.assert_array_equal(out.lon[0, :5], [-60.0, -59.9, -59.8, -59.7, np.nan])
    np.testing.assert_array_equal(out.lon[1, :5], [np.nan, np.nan, 10.0, 10.1, 10.2])
    assert np.isfinite(out.lat).sum("time").values.tolist() == [4, 3, 5]
    # the values stay with their positions, and the flag is a number
    np.testing.assert_array_equal(out.ve[1, 2:5], [4.0, 5.0, 6.0])
    np.testing.assert_array_equal(out.drogue_status[0, :5], [1, 1, 0, 0, np.nan])
    assert out.ve.attrs["units"] == "m/s"


def test_gdp_keeps_what_is_known_of_each_drifter(gdp: xr.Dataset) -> None:
    out = from_gdp(gdp, time=TimeRange.parse("2019-07-01", "2019-07-02"))
    assert out.WMO.values.tolist() == [5100000]
    assert out.typebuoy.values.tolist() == ["SVP"]
    assert out.start_date.values[0] == np.datetime64("2019-07-01")
    assert "rowsize" not in out


def test_gdp_window_includes_both_ends(gdp: xr.Dataset) -> None:
    window = TimeRange.parse("2019-06-01T01:00", "2019-06-01T03:00")
    out = from_gdp(gdp, time=window)
    np.testing.assert_array_equal(out.time, _hours("2019-06-01T01", 3))
    np.testing.assert_array_equal(out.lon[1], [np.nan, 10.0, 10.1])


def test_gdp_keeps_a_drifter_that_reports_late_on_its_last_day(gdp) -> None:
    # end_date is the start of June 1, before the window
    out = from_gdp(gdp, time=TimeRange.parse("2019-06-01T03:00", "2019-06-02"))
    assert out.particle_id.values.tolist() == [300234061475430, 2578]


def test_gdp_box_picks_drifters_and_leaves_their_tracks_whole(gdp) -> None:
    out = from_gdp(gdp, bbox=BBox(-59.85, -50.0, 30.0, 45.0))
    assert out.particle_id.values.tolist() == [300234061475430]
    np.testing.assert_array_equal(out.lon[0], [-60.0, -59.9, -59.8, -59.7])


@pytest.mark.parametrize(
    "bbox", [BBox(179.85, -179.85, -5.0, 5.0), BBox(179.85, 180.15, -5.0, 5.0)]
)
def test_gdp_box_can_cross_the_date_line(gdp: xr.Dataset, bbox: BBox) -> None:
    assert from_gdp(gdp, bbox=bbox).particle_id.values.tolist() == [9421]


def test_gdp_reads_a_file_and_the_variables_asked_for(gdp, tmp_path: Path) -> None:
    gdp.to_netcdf(tmp_path / "gdp.nc")
    out = from_gdp(tmp_path / "gdp.nc", variables=["gap"])
    # a duration in seconds, not a timedelta
    assert float(out.gap[0, 0]) == 3600.0
    assert "ve" not in out
    xr.testing.assert_equal(out.lon, from_gdp(gdp).lon)


def test_gdp_errors_say_what_is_wrong(gdp: xr.Dataset) -> None:
    with pytest.raises(ValueError, match="rowsize"):
        from_gdp(gdp.drop_vars("rowsize"))
    with pytest.raises(KeyError, match="salinity"):
        from_gdp(gdp, variables=["salinity"])
    with pytest.raises(ValueError, match="no drifter"):
        from_gdp(gdp, bbox=BBox(-10.0, 0.0, -60.0, -50.0))


def _cmems_file(
    path: Path, code: str, start: str, lon: list[float], **variables: object
) -> Path:
    n = len(lon)
    ds = xr.Dataset(
        {
            "TIME_QC": ("TIME", np.ones(n)),
            "POSITION_QC": ("TIME", np.ones(n)),
            "EWCT": (("TIME", "DEPTH"), np.full((n, 1), 0.5), {"units": "m s-1"}),
            "EWCT_QC": (("TIME", "DEPTH"), np.ones((n, 1))),
            "DROGUE_TEST": (("TIME", "DEPTH"), np.ones((n, 1))),
            **variables,
        },
        coords={
            "TIME": _hours(start, n),
            "LATITUDE": ("TIME", np.full(n, 35.0, dtype=np.float32)),
            "LONGITUDE": ("TIME", np.asarray(lon, dtype=np.float32)),
        },
        attrs={
            "platform_code": code,
            "wmo_platform_code": code.rstrip("AB") or " ",
            "platform_name": "Drifting Buoy",
            "institution": "Scripps",
        },
    )
    ds.to_netcdf(path)
    return path


def test_cmems_joins_one_file_per_drifter(tmp_path: Path) -> None:
    # the same WMO number, given to two drifters
    files = [
        _cmems_file(tmp_path / "a.nc", "1100901A", "2019-06-01", [-60.0, -59.0]),
        _cmems_file(tmp_path / "b.nc", "1100901B", "2019-06-01T01", [-58.0, -57.0]),
    ]
    out = validate_trajectory(from_cmems_drifter(files))
    np.testing.assert_array_equal(out.time, _hours("2019-06-01", 3))
    np.testing.assert_array_equal(out.lon, [[-60, -59, np.nan], [np.nan, -58, -57]])
    assert out.particle_id.values.tolist() == [1100901, 1100901]
    assert out.platform_code.values.tolist() == ["1100901A", "1100901B"]
    assert out.institution.values.tolist() == ["Scripps", "Scripps"]
    assert out.EWCT.attrs["units"] == "m s-1"
    assert not [name for name in out.variables if str(name).endswith("_QC")]


def test_cmems_leaves_out_what_is_flagged_bad(tmp_path: Path) -> None:
    file = _cmems_file(
        tmp_path / "a.nc",
        "4101539",
        "2019-06-01",
        [-60.0, 20.0, -58.0, -57.0],
        POSITION_QC=("TIME", [1.0, 4.0, 1.0, 1.0]),
        EWCT_QC=(("TIME", "DEPTH"), [[1.0], [1.0], [3.0], [1.0]]),
    )
    out = from_cmems_drifter(file)
    np.testing.assert_array_equal(out.lon, [[-60.0, -58.0, -57.0]])
    np.testing.assert_array_equal(out.EWCT, [[0.5, np.nan, 0.5]])


def test_cmems_takes_the_depth_that_has_the_value(tmp_path: Path) -> None:
    file = _cmems_file(
        tmp_path / "a.nc",
        "4101539",
        "2019-06-01",
        [-60.0, -59.0],
        EWCT=(("TIME", "DEPTH"), [[np.nan, 0.2], [np.nan, np.nan]]),
        EWCT_QC=(("TIME", "DEPTH"), np.ones((2, 2))),
        DROGUE_TEST=("TIME", [1.0, 3.0]),
    )
    out = from_cmems_drifter(file)
    np.testing.assert_array_equal(out.EWCT, [[0.2, np.nan]])


def test_cmems_window_and_box_choose_the_files(tmp_path: Path) -> None:
    files = [
        _cmems_file(tmp_path / "a.nc", "1", "2019-06-01", [-60.0, -59.0]),
        _cmems_file(tmp_path / "b.nc", " ", "2019-06-01", [10.0, 11.0]),
    ]
    west = from_cmems_drifter(files, bbox=BBox(-59.5, -50.0, 30.0, 45.0))
    assert west.particle_id.values.tolist() == [1]
    assert west.sizes["time"] == 2
    late = from_cmems_drifter(
        files, time=TimeRange.parse("2019-06-01T01:00", "2019-06-02")
    )
    # no WMO number
    assert late.particle_id.values.tolist() == [1, -1]
    assert late.sizes["time"] == 1


def test_cmems_errors_say_what_is_wrong(tmp_path: Path, gdp: xr.Dataset) -> None:
    file = _cmems_file(tmp_path / "a.nc", "1", "2019-06-01", [-60.0])
    with pytest.raises(KeyError, match="TEMP"):
        from_cmems_drifter(file, variables=["EWCT", "TEMP"])
    with pytest.raises(ValueError, match="no drifter"):
        from_cmems_drifter(file, time=TimeRange.parse("2020-01-01", "2020-01-02"))
    gdp.to_netcdf(tmp_path / "gdp.nc")
    with pytest.raises(ValueError, match="LONGITUDE"):
        from_cmems_drifter(tmp_path / "gdp.nc")
