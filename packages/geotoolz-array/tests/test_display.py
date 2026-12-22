"""The geo fields a carrier shows in pipekit's display (geotoolz#939)."""

from __future__ import annotations

from types import ModuleType

import numpy as np
from pipekit_ops import Identity, Sequential, Signature, signature_of

from geoarray import GeoArray, GeoPoints, GeoSwath
from geoarray.coords import SpectralAxis


def _scene(**kwargs: object) -> GeoArray:
    defaults: dict[str, object] = {
        "transform": (60.0, 0.0, 6e5, 0.0, -60.0, 3.5e6),
        "crs": "EPSG:32611",
        "dims": "band y x",
        "coords": (SpectralAxis(("b1", "b2", "b3"), (450.0, 860.0, 2200.0)),),
        "attrs": {"units": "uW cm-2 sr-1 nm-1"},
    }
    defaults.update(kwargs)
    transform = defaults.pop("transform")
    crs = defaults.pop("crs")
    return GeoArray(np.zeros((3, 4, 5), np.float32), transform, crs, **defaults)


def test_a_geoarray_shows_its_grid_units_bands_and_wavelengths() -> None:
    sig = signature_of(_scene())
    assert sig.dims == (("band", 3), ("y", 4), ("x", 5))
    assert sig.dtype == "float32"
    assert sig.carrier == "GeoArray"
    assert sig.labels == {"band": ("b1", "b2", "b3")}
    assert sig.extras == {
        "crs": "EPSG:32611",
        "res": "60 m",
        "units": "uW cm-2 sr-1 nm-1",
        "wavelengths": "450–2200 nm",
    }


def test_a_geographic_grid_shows_degrees_and_a_rectangular_pixel() -> None:
    sig = signature_of(
        _scene(transform=(0.25, 0.0, 0.0, 0.0, -0.5, 0.0), crs="EPSG:4326")
    )
    assert sig.extras["res"] == "0.25x0.5°"


def test_a_carrier_without_crs_units_or_coords_shows_only_what_it_has() -> None:
    g = GeoArray(np.zeros((4, 4)), (1.0, 0, 0, 0, -1.0, 0), None, dims="y x")
    sig = signature_of(g)
    assert sig.extras == {"res": "1"}
    assert sig.labels == {}


def test_a_batched_carrier_leaves_the_resolution_out() -> None:
    rows = np.tile(np.array([60.0, 0, 0, 0, -60.0, 0]), (2, 1))
    g = GeoArray(np.zeros((2, 4, 4)), rows, "EPSG:32611", dims=("patch", "y", "x"))
    assert "res" not in signature_of(g).extras


def test_a_traced_carrier_is_read_without_its_values(x64: ModuleType) -> None:
    seen: dict[str, object] = {}

    def f(g: GeoArray) -> object:
        seen["sig"] = signature_of(g)
        return g.data.sum()

    x64.jit(f)(_scene().to_jax())
    sig = seen["sig"]
    assert isinstance(sig, Signature)
    assert sig.extras["crs"] == "EPSG:32611"
    assert "res" not in sig.extras


def test_a_swath_and_points_name_their_geometry() -> None:
    lat, lon = np.meshgrid(
        np.linspace(31, 32, 4), np.linspace(-104, -103, 5), indexing="ij"
    )
    swath = GeoSwath(np.zeros((2, 4, 5)), lat, lon, dims="band row col")
    assert signature_of(swath).extras == {"grid": "swath EPSG:4326"}
    assert signature_of(swath).carrier == "GeoSwath"
    points = GeoPoints(np.zeros(3), xy=np.zeros((3, 2)), dims="obs")
    assert signature_of(points).extras == {"grid": "points EPSG:4326"}


def test_the_summary_shows_the_geo_columns() -> None:
    text = Sequential({"keep": Identity()}).summary(_scene())
    row = next(line for line in text.splitlines() if "keep" in line)
    assert "EPSG:32611 60 m" in row
    assert "uW cm-2 sr-1 nm-1" in row
    assert "band=3 y=4 x=5" in row
