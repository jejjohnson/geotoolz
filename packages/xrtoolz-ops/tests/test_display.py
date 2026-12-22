"""What an xarray Dataset shows in pipekit's display (geotoolz#939)."""

from __future__ import annotations

import numpy as np
import xarray as xr
from pipekit_ops import Identity, Sequential, signature_of

import xrops  # noqa: F401  (registers the Dataset reader)


def _cube(units: tuple[str, str] = ("K", "K")) -> xr.Dataset:
    data = np.zeros((2, 3, 4), "f4")
    return xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), data, {"units": units[0]}),
            "t2m": (("time", "lat", "lon"), data, {"units": units[1]}),
        },
        coords={"lat": [0.0, 0.25, 0.5], "lon": [0.0, 0.25, 0.5, 0.75]},
    )


def test_a_dataset_shows_its_variables_grid_and_units() -> None:
    sig = signature_of(_cube())
    assert sig.carrier == "Dataset"
    assert sig.dims == (("time", 2), ("lat", 3), ("lon", 4))
    assert sig.dtype == "float32"
    assert sig.extras == {
        "variables": "sst, t2m",
        "grid": "lat-lon 0.25°",
        "units": "K",
    }


def test_mixed_units_and_dtypes_are_left_out() -> None:
    ds = _cube(units=("K", "m s-1")).assign(n=(("lat",), np.arange(3)))
    sig = signature_of(ds)
    assert "units" not in sig.extras
    assert sig.dtype is None


def test_uneven_spacing_names_the_grid_without_a_size() -> None:
    ds = _cube().assign_coords(lat=[0.0, 0.25, 1.0])
    assert signature_of(ds).extras["grid"] == "lat-lon"


def test_a_label_coordinate_labels_its_dim() -> None:
    ds = xr.Dataset(
        {"r": (("band", "y"), np.zeros((2, 3)))}, coords={"band": ["red", "nir"]}
    )
    sig = signature_of(ds)
    assert sig.labels == {"band": ("red", "nir")}
    assert "grid" not in sig.extras


def test_the_summary_reads_a_dataset() -> None:
    text = Sequential({"keep": Identity()}).summary(_cube())
    row = next(line for line in text.splitlines() if "keep" in line)
    assert "Dataset" in row
    assert "lat-lon 0.25°" in row
