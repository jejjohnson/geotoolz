"""`grid_metrics_from_coords` with and without CF bounds (#725)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from xrops.grad import EARTH_RADIUS, grid_metrics_from_coords


# Cell edges of three stretched axes; no centre is half-way between its neighbours.
EDGES = {
    "lat": np.array([-30.0, -10.0, 0.0, 5.0]),
    "lon": np.array([0.0, 1.0, 3.0, 7.0, 15.0]),
    "depth": np.array([0.0, 10.0, 30.0, 70.0, 150.0, 310.0]),
}
VOLUME = ["cell_area", "cell_volume", "dx", "dy", "dz"]
FACES = ["area_e", "area_n", "area_top", "dx_e", "dy_n", "dz_top"]


def _grid(*, bounds: bool = True, flip: bool = False) -> xr.Dataset:
    ds = xr.Dataset()
    for name, edges in EDGES.items():
        edges = edges[::-1] if flip else edges
        attrs = {"bounds": f"{name}_bnds"} if bounds else {}
        ds = ds.assign_coords({name: (name, 0.5 * (edges[1:] + edges[:-1]), attrs)})
        if bounds:
            pairs = np.stack([edges[:-1], edges[1:]], axis=1)
            ds[f"{name}_bnds"] = ((name, "nv"), pairs)
    return ds


@pytest.mark.parametrize("flip", [False, True])
def test_bounds_give_exact_widths(flip: bool) -> None:
    vol, face = grid_metrics_from_coords(_grid(flip=flip), depth="depth", sphere=False)
    order = slice(None, None, -1) if flip else slice(None)
    for name, edges in (("dx", "lon"), ("dy", "lat"), ("dz", "depth")):
        np.testing.assert_array_equal(vol[name], np.diff(EDGES[edges])[order])
        assert vol[name].attrs["width_source"] == "bounds"
    # the inner faces keep the spacing of the centres; the outer one, of a
    # centred cell, has that cell's width
    depth = EDGES["depth"][order]
    centres = 0.5 * (depth[1:] + depth[:-1])
    np.testing.assert_array_equal(face["dz_top"][:-1], np.abs(np.diff(centres)))
    assert float(face["dz_top"][-1]) == abs(depth[-1] - depth[-2])
    assert float(vol["cell_volume"].sum()) == 35.0 * 15.0 * 310.0


def test_outer_face_uses_an_off_centre_edge() -> None:
    ds = _grid()
    ds = ds.assign_coords(depth=("depth", [5.0, 20.0, 50.0, 110.0, 250.0]))
    ds["depth"].attrs["bounds"] = "depth_bnds"
    _, face = grid_metrics_from_coords(ds, depth="depth")
    assert float(face["dz_top"][-1]) == 2.0 * (310.0 - 250.0)


def test_spherical_widths_scale_the_bounds() -> None:
    vol, _ = grid_metrics_from_coords(_grid())
    phi = np.deg2rad(_grid()["lat"].values)
    dlat, dlon = (np.deg2rad(np.diff(EDGES[k])) for k in ("lat", "lon"))
    np.testing.assert_allclose(vol["dy"], EARTH_RADIUS * dlat, rtol=1e-14)
    want = EARTH_RADIUS * np.cos(phi)[:, None] * dlon
    np.testing.assert_allclose(vol["dx"].transpose("lat", "lon"), want, rtol=1e-14)


def test_without_bounds_the_widths_are_the_centre_spacings() -> None:
    plain = grid_metrics_from_coords(_grid(bounds=False), depth="depth")
    opted_out = grid_metrics_from_coords(_grid(), depth="depth", use_bounds=False)
    for a, b in zip(plain, opted_out, strict=True):
        xr.testing.assert_equal(a, b)
    vol, face = plain
    np.testing.assert_array_equal(vol["dz"], [15.0, 22.5, 45.0, 90.0, 120.0])
    np.testing.assert_array_equal(face["dz_top"], [15.0, 30.0, 60.0, 120.0, 120.0])
    assert {vol[d].attrs["width_source"] for d in ("dx", "dy", "dz")} == {"centers"}


@pytest.mark.parametrize("kw", [{}, {"use_bounds": False}, {"sphere": False}])
def test_the_schema_does_not_depend_on_the_source(kw: dict) -> None:
    for bounds in (True, False):
        vol, face = grid_metrics_from_coords(_grid(bounds=bounds), depth="depth", **kw)
        assert sorted(vol.data_vars) == VOLUME and sorted(face.data_vars) == FACES
        assert set(vol["cell_volume"].dims) == {"lat", "lon", "depth"}


def test_bounds_that_xarray_moved_to_the_encoding() -> None:
    ds = _grid().set_coords([f"{name}_bnds" for name in EDGES])
    for name in EDGES:
        ds[name].encoding["bounds"] = ds[name].attrs.pop("bounds")
    vol, _ = grid_metrics_from_coords(ds, depth="depth")
    assert vol["dz"].attrs["width_source"] == "bounds"


def _missing(ds: xr.Dataset) -> xr.Dataset:
    return ds.drop_vars("lon_bnds")


def _transposed(ds: xr.Dataset) -> xr.Dataset:
    return ds.assign(lon_bnds=ds["lon_bnds"].transpose())


def _zero_width(ds: xr.Dataset) -> xr.Dataset:
    return ds.assign(lon_bnds=ds["lon_bnds"] * [1.0, 0.0] + [0.0, 1.0])


def _shuffled(ds: xr.Dataset) -> xr.Dataset:
    return ds.assign(lon_bnds=ds["lon_bnds"].copy(data=ds["lon_bnds"][[0, 2, 1, 3]]))


@pytest.mark.parametrize(
    ("breaks", "match"),
    [
        (_missing, "not in the Dataset"),
        (_transposed, "shape"),
        (_zero_width, "positive width"),
        (_shuffled, "monotonic"),
    ],
)
def test_malformed_bounds_raise_and_name_the_variable(breaks, match) -> None:
    ds = breaks(_grid())
    with pytest.raises(ValueError, match=f"lon_bnds.*{match}"):
        grid_metrics_from_coords(ds)
    vol, _ = grid_metrics_from_coords(ds, use_bounds=False)
    assert vol["dx"].attrs["width_source"] == "centers"


def test_two_dimensional_coordinates_raise() -> None:
    ds = xr.Dataset(
        coords={
            "lat": (("y", "x"), np.ones((3, 4))),
            "lon": (("y", "x"), np.ones((3, 4))),
        }
    )
    with pytest.raises(ValueError, match="1-D coordinates only"):
        grid_metrics_from_coords(ds)


@pytest.mark.parametrize("bounds", [True, False])
def test_cells_of_a_sphere_add_up_to_its_area(bounds: bool) -> None:
    """The area of a lon/lat cell is exact, at any resolution (#748)."""
    edges = np.linspace(-90.0, 90.0, 19)
    ds = xr.Dataset(
        coords={"lat": 0.5 * (edges[1:] + edges[:-1]), "lon": np.arange(5.0, 360.0, 10)}
    )
    if bounds:
        ds["lat"].attrs["bounds"] = "lat_bnds"
        ds["lat_bnds"] = (("lat", "nv"), np.stack([edges[:-1], edges[1:]], axis=1))
    vol, _ = grid_metrics_from_coords(ds)
    total = float(vol["cell_area"].sum())
    np.testing.assert_allclose(total, 4 * np.pi * EARTH_RADIUS**2, rtol=1e-13)


def test_areas_of_a_stretched_latitude_come_from_its_edges() -> None:
    """A centre away from the middle of its cell does not change the area."""
    edges = np.array([0.0, 10.0, 40.0, 90.0])
    ds = xr.Dataset(coords={"lat": [4.0, 20.0, 60.0], "lon": [45.0, 135.0]})
    ds["lat"].attrs["bounds"] = "lat_bnds"
    ds["lat_bnds"] = (("lat", "nv"), np.stack([edges[:-1], edges[1:]], axis=1))
    vol, _ = grid_metrics_from_coords(ds)
    want = EARTH_RADIUS**2 * np.pi / 2 * np.diff(np.sin(np.deg2rad(edges)))
    np.testing.assert_allclose(vol["cell_area"].sel(lon=45.0), want, rtol=1e-13)
