"""Behavioral tests for the Tier-C encoder operators (#95)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xrops.transforms.encoders import (
    cyclical_encode,
    encode_time_cyclical,
    encode_time_ordinal,
    fourier_features,
    positional_encoding,
    random_fourier_features,
    time_rescale,
)
from xrops.transforms.operators import (
    CyclicalEncode,
    EncodeTimeCyclical,
    EncodeTimeOrdinal,
    FourierFeatures,
    PositionalEncoding,
    RandomFourierFeatures,
    TimeRescale,
    TimeUnrescale,
)


# ---------- fixtures ------------------------------------------------------


@pytest.fixture
def ds_scalar() -> xr.Dataset:
    rng = np.random.default_rng(0)
    return xr.Dataset(
        {"angle": (("sample",), rng.uniform(0, 2 * np.pi, size=8))},
        coords={"sample": np.arange(8)},
    )


@pytest.fixture
def ds_time() -> xr.Dataset:
    time = pd.date_range("2020-01-01", periods=10, freq="6h")
    return xr.Dataset(
        {"x": (("time",), np.arange(10, dtype=float))},
        coords={"time": time},
    )


# ---------- parity --------------------------------------------------------


def test_cyclical_encode_parity(ds_scalar: xr.Dataset) -> None:
    op = CyclicalEncode(variable="angle", period=2 * np.pi)
    out = op(ds_scalar)
    encoded = cyclical_encode(ds_scalar["angle"], period=2 * np.pi)
    np.testing.assert_allclose(out["angle_sin"].values, encoded["sin"].values)
    np.testing.assert_allclose(out["angle_cos"].values, encoded["cos"].values)
    assert "angle" in out  # original preserved


def test_fourier_features_parity(ds_scalar: xr.Dataset) -> None:
    op = FourierFeatures(variable="angle", num_freqs=4, scale=2.0)
    out = op(ds_scalar)
    expected = fourier_features(ds_scalar["angle"], num_freqs=4, scale=2.0)
    np.testing.assert_allclose(out["angle_fourier"].values, expected.values)
    assert out["angle_fourier"].dims == ("sample", "feature")
    assert out.sizes["feature"] == 8


def test_random_fourier_features_parity(ds_scalar: xr.Dataset) -> None:
    op = RandomFourierFeatures(variable="angle", num_features=10, sigma=1.5, seed=42)
    out = op(ds_scalar)
    expected = random_fourier_features(
        ds_scalar["angle"], num_features=10, sigma=1.5, seed=42
    )
    np.testing.assert_allclose(out["angle_rff"].values, expected.values)
    assert out["angle_rff"].dims == ("sample", "feature")


def test_random_fourier_features_rejects_scalar_input() -> None:
    ds = xr.Dataset({"x": ((), np.float64(1.5))})
    op = RandomFourierFeatures(variable="x", num_features=4, seed=0)
    with pytest.raises(ValueError, match="non-scalar"):
        op(ds)


def test_random_fourier_features_replaces_trailing_axis_for_vector_input() -> None:
    rng = np.random.default_rng(0)
    ds = xr.Dataset(
        {"x": (("sample", "channel"), rng.standard_normal((6, 3)))},
        coords={"sample": np.arange(6), "channel": np.arange(3)},
    )
    op = RandomFourierFeatures(variable="x", num_features=8, sigma=1.0, seed=1)
    out = op(ds)
    expected = random_fourier_features(
        ds["x"], num_features=8, sigma=1.0, seed=1, input_dim="channel"
    )
    # Output should be 2-D (sample, feature) — trailing channel axis replaced.
    assert out["x_rff"].dims == ("sample", "feature")
    assert out["x_rff"].shape == (6, 8)
    np.testing.assert_allclose(out["x_rff"].values, expected.values)


def test_positional_encoding_parity(ds_scalar: xr.Dataset) -> None:
    op = PositionalEncoding(variable="angle", num_freqs=3, include_input=True)
    out = op(ds_scalar)
    expected = positional_encoding(ds_scalar["angle"], num_freqs=3, include_input=True)
    np.testing.assert_allclose(out["angle_posenc"].values, expected.values)


def test_encode_time_cyclical_parity(ds_time: xr.Dataset) -> None:
    op = EncodeTimeCyclical(components=("hour", "dayofyear"))
    out = op(ds_time)
    # After the PR γ flip the primitive returns a Dataset of the new
    # sin/cos variables only; the operator attaches them as coords on
    # the input Dataset. Check the values match what the primitive
    # produced for each component.
    encoded = encode_time_cyclical(ds_time["time"], components=("hour", "dayofyear"))
    for name in ("hour_sin", "hour_cos", "dayofyear_sin", "dayofyear_cos"):
        np.testing.assert_array_equal(out.coords[name].values, encoded[name].values)


def test_encode_time_ordinal_parity(ds_time: xr.Dataset) -> None:
    op = EncodeTimeOrdinal(unit="h")
    out = op(ds_time)
    expected = encode_time_ordinal(ds_time["time"], unit="h")
    np.testing.assert_array_equal(out.coords["time_ordinal"].values, expected.values)


def test_encode_time_cyclical_primitive_preserves_time_coord(
    ds_time: xr.Dataset,
) -> None:
    """Regression: direct callers of the primitive must retain the source
    time coord so label-based selection still works on the encoded
    output."""
    out = encode_time_cyclical(ds_time["time"], components=("hour",))
    assert "time" in out.coords
    np.testing.assert_array_equal(out.coords["time"].values, ds_time["time"].values)
    # Each sin/cos DataArray inside the Dataset carries the time coord
    # too, so ``.sel(time=...)`` works on individual variables.
    assert "time" in out["hour_sin"].coords


def test_encode_time_ordinal_primitive_preserves_time_coord(
    ds_time: xr.Dataset,
) -> None:
    """Regression: ``encode_time_ordinal`` used to drop the source time
    coord, breaking label-based alignment for direct callers."""
    out = encode_time_ordinal(ds_time["time"], unit="h")
    assert "time" in out.coords
    np.testing.assert_array_equal(out.coords["time"].values, ds_time["time"].values)


def test_encode_time_ordinal_operator_handles_aux_time_coord() -> None:
    """Regression: when the time variable is an auxiliary 2-D coord (its
    own ``dims`` is not just ``(self.time,)``), the operator must build
    the output coord with the source variable's dims rather than
    hardcoding ``(self.time,)``."""
    # ``valid_time`` is a 2-D auxiliary coord on ``(forecast, lead)``;
    # there is no top-level ``valid_time`` dimension.
    forecast = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")
    lead = pd.timedelta_range("0h", periods=3, freq="6h")
    valid_time = forecast[:, None] + lead.to_numpy()[None, :]
    ds = xr.Dataset(
        {"x": (("forecast", "lead"), np.ones((2, 3)))},
        coords={
            "forecast": forecast,
            "lead": lead,
            "valid_time": (("forecast", "lead"), valid_time),
        },
    )
    op = EncodeTimeOrdinal(time="valid_time", unit="h")
    out = op(ds)
    assert out.coords["valid_time_ordinal"].dims == ("forecast", "lead")


def test_time_round_trip_is_exact_over_a_decade() -> None:
    """The offsets keep the seconds of dates far from the first one."""
    dates = np.datetime64("2010-01-01T00:00:07", "ns") + (
        np.array([0, 86_401, 315_360_013]).astype("timedelta64[s]")
    )
    ds = xr.Dataset(coords={"time": dates})
    for unit in ("s", "h", "D"):
        rescaled = TimeRescale(freq_unit=unit)(ds)
        np.testing.assert_array_equal(TimeUnrescale()(rescaled)["time"], dates)


def test_time_rescale_unrescale_round_trip(ds_time: xr.Dataset) -> None:
    rescale = TimeRescale(freq_dt=6.0, freq_unit="h")
    unrescale = TimeUnrescale()
    rescaled = rescale(ds_time)
    np.testing.assert_array_equal(
        time_rescale(ds_time["time"], freq_dt=6.0, freq_unit="h").values,
        rescaled["time"].values,
    )
    restored = unrescale(rescaled)
    xr.testing.assert_allclose(
        restored["time"].astype("datetime64[ns]").astype(np.int64),
        ds_time["time"].astype("datetime64[ns]").astype(np.int64),
    )


# ---------- get_config ----------------------------------------------------


@pytest.mark.parametrize(
    "op",
    [
        CyclicalEncode(variable="x", period=24.0),
        FourierFeatures(variable="x", num_freqs=4),
        RandomFourierFeatures(variable="x", num_features=8, seed=0),
        PositionalEncoding(variable="x", num_freqs=3),
        EncodeTimeCyclical(components=("hour",)),
        EncodeTimeOrdinal(unit="D"),
        TimeRescale(freq_dt=1.0, freq_unit="h"),
        TimeUnrescale(),
    ],
    ids=lambda op: type(op).__name__,
)
def test_get_config_json_round_trips(op) -> None:
    cfg = op.get_config()
    assert json.loads(json.dumps(cfg)) == cfg


def test_time_ops_stringify_datetime64_in_config() -> None:
    t0 = np.datetime64("2020-06-15T00:00:00")
    rescale = TimeRescale(freq_dt=1.0, freq_unit="D", t0=t0)
    ordinal = EncodeTimeOrdinal(reference_date=t0)
    for cfg in (rescale.get_config(), ordinal.get_config()):
        assert json.loads(json.dumps(cfg)) == cfg
