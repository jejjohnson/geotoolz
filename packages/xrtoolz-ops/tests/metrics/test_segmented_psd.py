"""Tests for gap-tolerant segmented along-track PSD metrics."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from scipy import signal

from xrops.metrics import (
    SegmentedPSDScore,
    along_track_psd_score,
    psd_score_by_region,
    resolved_scale,
)


def _track_dataset(n: int = 192) -> xr.Dataset:
    rng = np.random.default_rng(4)
    dim = "num_lines"
    ref = rng.standard_normal(n)
    pred = 0.8 * ref
    lon = np.linspace(-20.0, 20.0, n)
    lat = np.linspace(-5.0, 5.0, n)
    seconds = np.arange(n, dtype="timedelta64[s]")
    seconds[96:] += np.timedelta64(10, "s")
    time = np.datetime64("2020-01-01") + seconds
    return xr.Dataset(
        {
            "ssh_ref": (dim, ref),
            "ssh_pred": (dim, pred),
            "lon": (dim, lon),
            "lat": (dim, lat),
            "time": (dim, time),
        }
    )


def _is_near_zero_meridian(lon: float) -> bool:
    return min(lon, 360.0 - lon) < 0.1


def test_along_track_psd_score_detects_time_gaps() -> None:
    ds = _track_dataset()
    out = along_track_psd_score(
        ds["ssh_pred"],
        ds["ssh_ref"],
        lon=ds["lon"],
        lat=ds["lat"],
        time=ds["time"],
        npt=64,
        overlap=0.5,
        spacing_km=7.0,
    )
    no_gap = along_track_psd_score(
        ds["ssh_pred"],
        ds["ssh_ref"],
        lon=ds["lon"],
        lat=ds["lat"],
        time=ds["time"],
        npt=64,
        overlap=0.5,
        max_gap=np.timedelta64(1, "D"),
        spacing_km=7.0,
    )

    assert out.sizes["segment"] == 4
    assert no_gap.sizes["segment"] == 5


def test_along_track_psd_score_bounds() -> None:
    ds = _track_dataset()
    out = along_track_psd_score(
        ds["ssh_pred"],
        ds["ssh_ref"],
        lon=ds["lon"],
        lat=ds["lat"],
        time=ds["time"],
        npt=64,
        overlap=0.5,
        spacing_km=7.0,
    )
    assert float(out["psd_score"].min()) > 0.0
    assert float(out["psd_score"].max()) < 1.0
    assert {
        "psd_ref",
        "psd_pred",
        "psd_err",
        "psd_score",
        "csd_real",
        "csd_imag",
    } == set(out.data_vars)


def test_along_track_segment_longitude_uses_circular_mean() -> None:
    npt = 64
    dim = "num_lines"
    x = np.arange(npt, dtype=float)
    lon = np.concatenate(
        [np.linspace(358.0, 359.9, npt // 2), np.linspace(0.1, 2.0, npt // 2)]
    )
    ds = xr.Dataset(
        {
            "ssh_ref": (dim, np.sin(2 * np.pi * x / npt)),
            "ssh_pred": (dim, 0.9 * np.sin(2 * np.pi * x / npt)),
            "lon": (dim, lon),
            "lat": (dim, np.zeros(npt)),
            "time": (dim, np.datetime64("2020-01-01") + x.astype("timedelta64[s]")),
        }
    )

    out = along_track_psd_score(
        ds["ssh_pred"],
        ds["ssh_ref"],
        lon=ds["lon"],
        lat=ds["lat"],
        time=ds["time"],
        npt=npt,
        spacing_km=7.0,
    )
    segment_lon = float(out["segment_lon"].item())
    assert _is_near_zero_meridian(segment_lon)


def test_resolved_scale_returns_exact_crossing_wavelength() -> None:
    score = xr.DataArray(
        [0.8, 0.5, 0.2],
        dims=("wavenumber",),
        coords={"wavenumber": [0.01, 0.02, 0.04]},
    )
    wavelength = resolved_scale(score, frequency="wavenumber", level=0.5)
    assert float(wavelength) == pytest.approx(50.0)


def test_psd_score_by_region_applies_min_segments_threshold() -> None:
    ds_segments = xr.Dataset(
        {
            "psd_ref": (("segment", "wavenumber"), np.ones((3, 2))),
            "psd_pred": (("segment", "wavenumber"), np.ones((3, 2)) * 0.8),
            "psd_err": (("segment", "wavenumber"), np.ones((3, 2)) * 0.25),
        },
        coords={
            "segment_lon": ("segment", [359.0, 1.0, 30.0]),
            "segment_lat": ("segment", [0.0, 0.0, 0.0]),
            "wavenumber": ("wavenumber", [0.0, 0.1]),
            "wavelength": ("wavenumber", [np.inf, 10.0]),
        },
    )

    out = psd_score_by_region(
        ds_segments,
        lat_centers=[0.0],
        lon_centers=[0.0, 30.0],
        delta_lat=2.0,
        delta_lon=4.0,
        min_segments=2,
    )
    assert np.all(np.isfinite(out["psd_score"].sel(lat=0.0, lon=0.0)))
    assert np.all(np.isnan(out["psd_score"].sel(lat=0.0, lon=30.0)))


def test_psd_score_by_region_accepts_lon_centers_in_minus180_180() -> None:
    """Callers can pass ``lon_centers`` in either [-180, 180] or
    [0, 360] convention — they are normalized to [0, 360) so the
    circular-distance computation is correct either way."""
    ds_segments = xr.Dataset(
        {
            "psd_ref": (("segment", "wavenumber"), np.ones((2, 2))),
            "psd_pred": (("segment", "wavenumber"), np.ones((2, 2)) * 0.8),
            "psd_err": (("segment", "wavenumber"), np.ones((2, 2)) * 0.25),
        },
        coords={
            "segment_lon": ("segment", [358.0, 2.0]),
            "segment_lat": ("segment", [0.0, 0.0]),
            "wavenumber": ("wavenumber", [0.0, 0.1]),
        },
    )
    out = psd_score_by_region(
        ds_segments,
        lat_centers=[0.0],
        lon_centers=[-1.0],
        delta_lat=2.0,
        delta_lon=10.0,
        min_segments=2,
    )
    # Both segments fall within ±5° of the prime meridian once the
    # negative center is normalized to 359°.
    assert np.all(np.isfinite(out["psd_score"].sel(lat=0.0)))


def test_psd_score_by_region_omits_psd_score_when_inputs_missing() -> None:
    """``psd_score`` is only well-defined when both ``psd_ref`` and
    ``psd_err`` are present; otherwise the function must not raise."""
    ds_segments = xr.Dataset(
        {"psd_pred": (("segment", "wavenumber"), np.ones((2, 2)))},
        coords={
            "segment_lon": ("segment", [0.0, 0.0]),
            "segment_lat": ("segment", [0.0, 0.0]),
            "wavenumber": ("wavenumber", [0.0, 0.1]),
        },
    )
    out = psd_score_by_region(
        ds_segments,
        lat_centers=[0.0],
        lon_centers=[0.0],
        delta_lat=2.0,
        delta_lon=2.0,
        min_segments=1,
    )
    assert "psd_score" not in out.data_vars


@pytest.mark.parametrize("scaling", ["density", "spectrum"])
def test_regional_coherence_is_scipys_over_the_segments(scaling) -> None:
    """Averaged over a box, it is Welch's coherence of the track."""
    n, npt, dim = 64 * 40, 64, "num_lines"
    rng = np.random.default_rng(7)
    ref, noise = rng.standard_normal((2, n))
    pred = 0.5 * ref + noise

    def by_region(pred: np.ndarray, **options: int) -> xr.Dataset:
        out = along_track_psd_score(
            xr.DataArray(pred, dims=dim),
            xr.DataArray(ref, dims=dim),
            lon=xr.DataArray(np.zeros(n), dims=dim),
            lat=xr.DataArray(np.zeros(n), dims=dim),
            max_gap=None,
            npt=npt,
            overlap=0.5,
            spacing_km=7.0,
            scaling=scaling,
        )
        if options:
            out = out.isel(segment=[0])
        return psd_score_by_region(out, lat_centers=[0.0], lon_centers=[0.0], **options)

    _, expected = signal.coherence(ref, pred, fs=1.0 / 7.0, nperseg=npt)
    coherence = by_region(pred)["coherence"].values.squeeze()
    np.testing.assert_allclose(coherence, expected, rtol=1e-10)
    # unrelated series: near 0, not 1
    assert float(by_region(noise)["coherence"].mean()) < 0.1
    # one segment has none
    assert np.isnan(by_region(pred, min_segments=1)["coherence"]).all()


def test_segmented_psd_score_operator_config_round_trips() -> None:
    op = SegmentedPSDScore(
        var_ref="ssh_ref",
        var_pred="ssh_pred",
        npt=64,
        overlap=0.25,
        spacing_km=7.0,
        window="boxcar",
    )
    cfg = op.get_config()
    assert SegmentedPSDScore(**cfg).get_config() == cfg


@pytest.mark.parametrize("window", ["hann", ("tukey", 0.3)])
@pytest.mark.parametrize("scaling", ["density", "spectrum"])
def test_along_track_psd_score_is_scipy_welch_per_window(window, scaling) -> None:
    """The per-window spectra on diagnostix equal SciPy's Welch of each window."""
    ds = _track_dataset()
    out = along_track_psd_score(
        ds["ssh_pred"],
        ds["ssh_ref"],
        lon=ds["lon"],
        lat=ds["lat"],
        max_gap=None,
        npt=64,
        overlap=0.5,
        spacing_km=7.0,
        window=window,
        scaling=scaling,
    )
    starts = np.arange(0, ds.sizes["num_lines"] - 64 + 1, 32)
    rows = starts[:, None] + np.arange(64)
    ref = ds["ssh_ref"].values[rows]
    err = ds["ssh_pred"].values[rows] - ref
    kw = {"fs": 1.0 / 7.0, "window": window, "nperseg": 64, "noverlap": 0}
    freqs, psd_ref = signal.welch(ref, scaling=scaling, axis=-1, **kw)
    _, psd_err = signal.welch(err, scaling=scaling, axis=-1, **kw)
    np.testing.assert_allclose(out["wavenumber"].values, freqs, rtol=1e-12)
    np.testing.assert_allclose(out["psd_ref"].values, psd_ref, rtol=1e-10)
    np.testing.assert_allclose(out["psd_err"].values, psd_err, rtol=1e-10)
