"""Boxes in km over the sphere: `GeodesicBox`, `GeodesicStride`, `LinearEdge`."""

from __future__ import annotations

import json
from itertools import pairwise

import numpy as np
import pytest
from geophysix.earth import great_circle_distance

from geopatcher import Patch, SpatialPatcher, spatial
from geopatcher.fields import GridDomain, XarrayField
from geopatcher.observe import PatchJournal


xr = pytest.importorskip("xarray")

SIZE, OVERLAP = 1100.0, 280.0


def _grid(west: float = -180.0, step: float = 1.0, north: float = 60.0) -> GridDomain:
    """Cell centres of a grid round the Earth, from ``west`` on."""
    return GridDomain(
        {
            "lat": np.arange(-north + 0.5 * step, north, step),
            "lon": np.arange(west + 0.5 * step, west + 360.0, step),
        }
    )


def _smooth(domain: GridDomain, extra: int = 0) -> XarrayField:
    """A field without a jump anywhere, the date line included."""
    lat, lon = (np.deg2rad(domain.coords[d]) for d in ("lat", "lon"))
    values = np.cos(lat)[:, None] * np.sin(3 * lon + 0.4) + np.sin(2 * lat)[:, None]
    da = xr.DataArray(values, dims=("lat", "lon"), coords=dict(domain.coords))
    if extra:
        da = da * xr.DataArray(np.arange(1.0, extra + 1), dims="time")
        da = da.assign_coords(time=np.arange(extra)).transpose("time", "lat", "lon")
    return XarrayField(da)


def _patcher(size=SIZE, overlap=OVERLAP, sea=None, **kwargs) -> SpatialPatcher:
    return SpatialPatcher(
        geometry=spatial.geometry.GeodesicBox(size_km=size),
        sampler=spatial.sampler.GeodesicStride(overlap_km=overlap, sea=sea),
        window=spatial.window.LinearEdge(width_km=overlap),
        aggregation=spatial.aggregation.OverlapAdd(**kwargs),
    )


def _radii(lat: float, lon: float) -> float:
    """A strip that is wide near the equator, capped, and wider in the east."""
    return min(280.0 / max(np.sin(np.deg2rad(abs(lat))), 0.35), 800.0) + (
        60.0 if lon > 0 else 0.0
    )


# --- cut and joined ---


@pytest.mark.parametrize("west", [-180.0, 0.0, 20.0])
@pytest.mark.parametrize("overlap", [OVERLAP, _radii, 0.0])
def test_a_smooth_global_field_comes_back_to_round_off(west, overlap):
    field = _smooth(_grid(west))
    patcher = _patcher(overlap=overlap)
    patches = list(patcher.split(field))
    back = patcher.merge(patches, field.domain)
    np.testing.assert_allclose(back, field.da.values, rtol=0, atol=1e-13)
    # some patches do go over the edge of the grid
    if overlap:
        assert any(isinstance(p.indices["lon"], np.ndarray) for p in patches)


def test_a_patch_over_the_date_line_reads_the_field_as_one_piece():
    """The data of the patch is the smooth function at its own longitudes."""
    field = _smooth(_grid())
    patcher = _patcher()
    patch = patcher.patch_at(field, (10.0, 179.9))
    lon = patch.indices.lon
    assert (np.diff(lon) > 0).all()
    assert lon[0] < 180.0 < lon[-1]
    lat = np.deg2rad(patch.indices.lat)[:, None]
    expected = np.cos(lat) * np.sin(3 * np.deg2rad(lon) + 0.4) + np.sin(2 * lat)
    np.testing.assert_allclose(patch.data, expected, atol=1e-13)


def test_the_other_dims_are_kept_whole():
    field = _smooth(_grid(), extra=3)
    patcher = _patcher()
    patches = list(patcher.split(field))
    assert {p.data.shape[0] for p in patches} == {3}
    np.testing.assert_allclose(
        patcher.merge(patches, field.domain), field.da, atol=1e-12
    )


def test_a_grid_with_the_north_first_is_the_same():
    domain = _grid()
    field = _smooth(
        GridDomain({"lat": domain.coords["lat"][::-1], "lon": domain.coords["lon"]})
    )
    patcher = _patcher()
    np.testing.assert_allclose(
        patcher.merge(patcher.split(field), field.domain), field.da, atol=1e-13
    )


# --- the size ---


@pytest.mark.parametrize("lat", [0.0, 30.0, 60.0, -60.0])
@pytest.mark.parametrize("lon", [0.0, 179.9])
def test_every_patch_is_size_km_wide_to_within_one_cell(lat, lon):
    """Measured with great circles between the outer cells, not with the box."""
    step = 0.25
    domain = _grid(step=step, north=75.0)
    box = spatial.geometry.GeodesicBox(size_km=SIZE)
    cells = box.neighborhood(domain, (lat, lon))
    ny, nx = cells.shape
    cell_ns = great_circle_distance(0.0, 0.0, 0.0, step) / 1000.0
    cell_ew = great_circle_distance(0.0, lat, step, lat) / 1000.0
    west_east = np.r_[cells.lon[:-1], cells.lon[1:]].reshape(2, -1)
    along = great_circle_distance(west_east[0], lat, west_east[1], lat).sum() / 1000.0
    up = great_circle_distance(lon, cells.lat[0], lon, cells.lat[-1]) / 1000.0
    assert abs(along + cell_ew - SIZE) <= cell_ew
    assert abs(up + cell_ns - SIZE) <= cell_ns
    assert (ny, nx) == (len(cells.lat), len(cells.lon))
    # twice as many columns at 60° as at the equator
    assert nx == pytest.approx(SIZE / cell_ew, abs=1)


@pytest.mark.parametrize("lat, error", [(0.0, 0.004), (30.0, 0.05), (60.0, 0.15)])
def test_the_length_error_at_the_edge_is_as_documented(lat, error):
    domain = _grid(step=0.25, north=75.0)
    cells = spatial.geometry.GeodesicBox(size_km=SIZE).neighborhood(domain, (lat, 0.0))
    assert cells.length_error == pytest.approx(error, rel=0.12)
    # and it is what great circles say of the outer row
    row = int(np.argmax(np.abs(cells.lat - lat) * np.sign(abs(cells.lat) - abs(lat))))
    true = great_circle_distance(0.0, cells.lat[row], cells.lon[1], cells.lat[row])
    flat = abs(cells.east_km[1])
    assert abs(true / 1000.0 / flat - 1.0) <= cells.length_error * 1.02


def test_the_frame_of_a_patch():
    """North and east in km from the centre, and the box in degrees."""
    cells = spatial.geometry.GeodesicBox(size_km=SIZE).neighborhood(
        _grid(step=0.5), (30.0, 180.0)
    )
    lon_axis = great_circle_distance(180.0, 30.0, cells.lon, 30.0) / 1000.0
    np.testing.assert_allclose(np.abs(cells.east_km), lon_axis, rtol=2e-3)
    np.testing.assert_allclose(
        np.abs(cells.north_km),
        great_circle_distance(0.0, 30.0, 0.0, cells.lat) / 1000.0,
        rtol=1e-9,
    )
    west, south, east, north = cells.bounds
    assert west < 180.0 < east
    assert (cells.lon >= west).all() and (cells.lon <= east).all()
    assert (cells.lat >= south).all() and (cells.lat <= north).all()


def test_a_box_wider_than_its_circle_takes_all_of_it():
    domain = _grid(north=90.0)
    cells = spatial.geometry.GeodesicBox(size_km=2000.0).neighborhood(
        domain, (89.0, 0.0)
    )
    assert cells.shape[1] == 360
    assert np.isinf(cells.edge_km["lon"]).all()
    # so a grid from pole to pole comes back too
    field = _smooth(domain)
    patcher = _patcher(size=2000.0, overlap=300.0)
    np.testing.assert_allclose(
        patcher.merge(patcher.split(field), field.domain), field.da, atol=1e-13
    )


# --- the strip and the weights ---


def test_two_columns_are_a_region_and_not_the_whole_circle():
    domain = GridDomain({"lat": np.array([10.0, 11.0]), "lon": np.array([10.0, 11.0])})
    box = spatial.geometry.GeodesicBox(size_km=SIZE)
    anchors = list(spatial.sampler.GeodesicStride(OVERLAP).anchors(domain, box))
    assert anchors
    for anchor in anchors:
        assert box.neighborhood(domain, anchor).shape == (2, 2)


def test_a_grid_of_one_latitude_comes_back():
    lon = np.arange(-180.0, 180.0)
    values = np.cos(np.deg2rad(lon))[None]
    field = XarrayField(
        xr.DataArray(values, dims=("lat", "lon"), coords={"lat": [0.0], "lon": lon})
    )
    patcher = _patcher()
    joined = patcher.merge(patcher.split(field), field.domain)
    np.testing.assert_allclose(np.asarray(joined), values, atol=1e-12)


def test_a_whole_circle_begins_at_its_far_side():
    lat, lon = np.arange(60.0, 90.0), np.arange(0.0, 360.0)
    cells = spatial.geometry.GeodesicBox(size_km=1000.0).neighborhood(
        GridDomain({"lat": lat, "lon": lon}), (89.5, 33.0)
    )
    assert cells.lon.size == 360
    np.testing.assert_allclose(np.diff(cells.lon), 1.0)
    np.testing.assert_allclose((lon[cells["lon"]] - cells.lon) % 360.0, 0.0)


@pytest.mark.parametrize("overlap", [OVERLAP, _radii])
def test_the_strip_between_neighbours_is_at_least_overlap_km(overlap):
    """Both along a row and between rows, at the latitude of the centres."""
    patcher = _patcher(overlap=overlap)
    anchors = np.array(patcher.anchors(_smooth(_grid())))
    width = overlap if callable(overlap) else lambda lat, lon: overlap
    rows = np.unique(anchors[:, 0])
    for lat in rows:
        lons = np.sort(anchors[anchors[:, 0] == lat, 1])
        # the last and the first are neighbours too
        lons = np.append(lons, lons[0] + 360.0)
        per_degree = great_circle_distance(0.0, lat, 1.0, lat) / 1000.0
        strips = SIZE - np.diff(lons) * per_degree
        asked = [
            max(width(lat, a), width(lat, (b + 180.0) % 360.0 - 180.0))
            for a, b in pairwise(lons)
        ]
        assert (strips >= np.array(asked) - 0.1).all()
    between = SIZE - np.diff(rows) * 111.195
    widest = [max(width(lat, 1.0), width(lat, -1.0)) for lat in rows]
    assert (between >= np.maximum(widest[1:], widest[:-1]) - 0.1).all()


def test_the_strip_follows_a_function_of_the_place():
    """Where the strip is wide, the patches are closer and the taper longer."""
    patcher = _patcher(overlap=_radii)
    anchors = np.array(patcher.anchors(_smooth(_grid())))
    low = anchors[np.abs(anchors[:, 0]).argmin(), 0]
    row = anchors[anchors[:, 0] == low, 1]
    # 860 km east of 0° and 800 km west: steps of 240 km and of 300 km
    east, west = (row[(row > a) & (row < b)] for a, b in ((20, 160), (-160, -20)))
    scale = 111.195 * np.cos(np.deg2rad(low))
    np.testing.assert_allclose(np.diff(np.sort(east)) * scale, 240.0, atol=0.5)
    np.testing.assert_allclose(np.diff(np.sort(west)) * scale, 300.0, atol=0.5)

    domain = _grid(step=0.25)
    window = spatial.window.LinearEdge(width_km=_radii)
    box = spatial.geometry.GeodesicBox(size_km=SIZE)
    for lat, lon in ((50.0, -90.0), (0.0, 90.0)):
        cells = box.neighborhood(domain, (lat, lon))
        middle = window.patch_weights(cells)[cells.shape[0] // 2]
        edge = np.minimum(cells.east_km - cells.east_km[0], 1e9)
        half = 0.5 * 0.25 * 111.195 * np.cos(np.deg2rad(lat))
        expected = np.minimum((edge + half) / _radii(lat, lon), 1.0)
        side = cells.shape[1] // 2
        np.testing.assert_allclose(
            middle[:side] / middle[side - 1],
            expected[:side] / expected[side - 1],
            rtol=1e-6,
        )


@pytest.mark.parametrize("overlap", [OVERLAP, _radii, 0.0])
def test_the_weights_are_above_zero_at_every_sea_cell(overlap):
    domain = _grid()
    sea = np.ones((120, 360), dtype=bool)
    sea[30:100, 40:140] = False
    field = _smooth(domain)
    patcher = _patcher(overlap=overlap, sea=sea)
    total = np.zeros((120, 360))
    patches = list(patcher.split(field))
    for patch in patches:
        assert (patch.weights > 0).all()
        total[np.ix_(_where(patch, "lat"), _where(patch, "lon"))] += patch.weights
    assert (total[sea] > 0).all()
    back = patcher.merge(patches, field.domain)
    np.testing.assert_allclose(back[sea], field.da.values[sea], atol=1e-13)


def _where(patch: Patch, dim: str) -> np.ndarray:
    index = patch.indices[dim]
    return np.arange(index.start, index.stop) if isinstance(index, slice) else index


def test_a_patch_without_sea_is_left_out():
    domain = _grid()
    field = _smooth(domain)
    sea = np.zeros((120, 360), dtype=bool)
    # one cell, just over the date line from most of the boxes that hold it
    sea[60, 0] = True
    anchors = _patcher(sea=sea).anchors(field)
    everywhere = _patcher().anchors(field)
    box = spatial.geometry.GeodesicBox(size_km=SIZE)
    expected = [
        a
        for a in everywhere
        if 60 in np.arange(120)[box.neighborhood(domain, a)["lat"]]
        and 0 in np.arange(360)[box.neighborhood(domain, a)["lon"]]
    ]
    assert 0 < len(anchors) < 5
    assert anchors == expected


# --- one patch at a time ---


def test_a_run_goes_on_from_its_journal(tmp_path):
    """The mapping loop: box from the indices, one map saved, join from files."""
    field = _smooth(_grid(step=2.0))
    patcher = _patcher()
    path = tmp_path / "run.jsonl"

    def run(stop: int | None = None) -> int:
        journal = PatchJournal(path)
        done = 0
        for patch in patcher.split(field, journal=journal):
            np.save(tmp_path / f"{hash(patch.anchor)}.npy", 2.0 * patch.data.values)
            journal.commit(patch.anchor, status="ok", runtime_s=0.0)
            done += 1
            if done == stop:
                break
        return done

    anchors = patcher.anchors(field)
    assert run(stop=7) == 7
    assert run() == len(anchors) - 7
    assert run() == 0

    def saved():
        # without the field: the anchor alone gives the cells and the weights
        for anchor in anchors:
            cells = patcher.geometry.neighborhood(field.domain, anchor)
            yield Patch(
                data=np.load(tmp_path / f"{hash(anchor)}.npy"),
                anchor=anchor,
                indices=cells,
                weights=patcher.window.patch_weights(cells),
            )

    back = patcher.aggregation.merge(saved(), field.domain)
    np.testing.assert_allclose(back, 2.0 * field.da.values, atol=1e-13)


def test_the_config_of_a_patch_gives_its_cells_back():
    domain = _grid()
    box = spatial.geometry.GeodesicBox(size_km=SIZE)
    for anchor in ((10.0, 179.9), (-30.0, 20.0)):
        cells = box.neighborhood(domain, anchor)
        config = json.loads(json.dumps(cells.get_config()))
        again = spatial.geometry.GeodesicBox(config["size_km"]).neighborhood(
            domain, config["centre"]
        )
        for dim in ("lat", "lon"):
            n = len(domain.coords[dim])
            index = np.arange(n)[cells[dim]]
            np.testing.assert_array_equal(np.arange(n)[again[dim]], index)
            start, size = config["start"][dim], config["size"][dim]
            np.testing.assert_array_equal((start + np.arange(size)) % n, index)


def test_the_streaming_join_writes_a_wrapped_patch(tmp_path):
    pytest.importorskip("zarr")
    field = _smooth(_grid(step=2.0))
    patcher = _patcher(streaming=True, target_path=str(tmp_path), chunks=(30, 60))
    back = np.asarray(patcher.merge(patcher.split(field), field.domain)[:])
    # the accumulators are float32
    np.testing.assert_allclose(back, field.da, atol=1e-6)


# --- what is refused ---


def test_a_strip_as_wide_as_the_box_is_refused():
    field = _smooth(_grid())
    with pytest.raises(ValueError, match="less than size_km"):
        _patcher(overlap=SIZE).anchors(field)
    with pytest.raises(ValueError, match="less than size_km"):
        _patcher(overlap=lambda lat, lon: 100.0 / abs(np.sin(lat))).anchors(field)


def test_the_axes_refuse_what_does_not_fit():
    domain = _grid()
    box = spatial.geometry.GeodesicBox(size_km=SIZE)
    for size in (0.0, -1.0, np.inf):
        with pytest.raises(ValueError, match="size_km"):
            spatial.geometry.GeodesicBox(size_km=size)
    with pytest.raises(ValueError, match="no grid cell"):
        box.neighborhood(domain, (89.0, 0.0))
    with pytest.raises(ValueError, match="GeodesicBox needs one of the dims"):
        box.neighborhood(GridDomain({"y": np.arange(3.0)}), (0.0, 0.0))
    with pytest.raises(NotImplementedError):
        box.neighborhood(object(), (0.0, 0.0))
    stride = spatial.sampler.GeodesicStride(overlap_km=OVERLAP)
    rectangle = spatial.geometry.Rectangular(size=(8, 8))
    with pytest.raises(TypeError, match="GeodesicBox"):
        list(stride.anchors(domain, rectangle))
    with pytest.raises(NotImplementedError):
        list(stride.anchors(object(), box))
    with pytest.raises(ValueError, match="sea must be on"):
        list(
            spatial.sampler.GeodesicStride(OVERLAP, sea=np.ones((2, 2))).anchors(
                domain, box
            )
        )
    window = spatial.window.LinearEdge(width_km=OVERLAP)
    with pytest.raises(TypeError, match="patch_weights"):
        window.weights(rectangle)
    with pytest.raises(TypeError, match="GeodesicBox"):
        window.patch_weights({"lat": slice(0, 2)})
    for bad in (-1.0, np.nan):
        with pytest.raises(ValueError, match="strip"):
            spatial.window.LinearEdge(width_km=bad)


def test_a_function_or_a_mask_has_no_config_to_rebuild_from():
    named = spatial.window.LinearEdge(width_km=_radii)
    assert named.get_config() == {"width_km": "_radii"}
    with pytest.raises(TypeError, match="cannot be rebuilt"):
        spatial.window.LinearEdge(**named.get_config())
    masked = spatial.sampler.GeodesicStride(OVERLAP, sea=np.ones((4, 5), bool))
    assert masked.forbid_in_yaml
    assert not spatial.sampler.GeodesicStride(OVERLAP).forbid_in_yaml
    with pytest.raises(TypeError, match="cannot be rebuilt"):
        spatial.sampler.GeodesicStride(**masked.get_config())
