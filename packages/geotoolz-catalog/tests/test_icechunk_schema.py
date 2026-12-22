"""Icechunk collections: the cell key, the schema, the row, `create_collection`."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest
import shapely
from hypothesis import assume, given, strategies as st

from geocatalog._src._antimeridian import lonlat_box
from geocatalog._src.backends.icechunk.cells import cover_cells
from geocatalog._src.backends.icechunk.row import decode_row, encode_row
from geocatalog._src.backends.icechunk.schema import SCHEMA_ATTR
from geocatalog.backends import CollectionSchemaError
from geocatalog.build import CollectionSchema, create_collection


needs_icechunk = pytest.mark.skipif(
    importlib.util.find_spec("icechunk") is None, reason="needs the [icechunk] extra"
)

PERMIAN_TILE = shapely.box(-103.62, 31.52, -102.45, 32.51)
SCHEMA = CollectionSchema(
    cell_degrees=1.0,
    max_duration=pd.Timedelta(minutes=1),
    fields={
        "platform": "string",
        "eo:cloud_cover": "float64",
        "orbit": "int64",
        "daytime": "bool",
        "processed": "timestamp",
    },
)
ROW = {
    "kind": "product",
    "start_time": pd.Timestamp("2026-06-03T17:45:21"),
    "end_time": pd.Timestamp("2026-06-03T17:45:21"),
}


# --- cover_cells (gate S1) ----------------------------------------------------

SIDES = st.sampled_from([0.1, 0.25, 0.5, 1.0, 5.0, 7.5, 36.0])


def windows(side: float) -> Any:
    """The south-west corner of a few cells on ±180° or at a pole."""
    return st.tuples(
        st.sampled_from([-180.0, -2 * side, 180 - 2 * side]),
        st.sampled_from([-90.0, -side, max(90 - 3 * side, -90.0)]),
    )


@st.composite
def lonlat_geometries(draw: st.DrawFn, side: float, window: tuple[float, float]) -> Any:
    """Boxes and triangles in a window of 4 x 3 cells."""
    # Whole multiples of the side put edges and vertices on cell edges.
    on_grid = draw(st.booleans())

    def coordinate(low: float, high: float) -> float:
        if on_grid:
            steps = st.integers(math.ceil(low / side), math.floor(high / side))
            return min(max(draw(steps) * side, low), high)
        return draw(st.floats(low, high))

    west, south = window
    lons = [coordinate(west, west + 4 * side) for _ in range(3)]
    lats = [coordinate(south, min(south + 3 * side, 90.0)) for _ in range(3)]
    if draw(st.booleans()):
        geometry = shapely.Polygon(zip(lons, lats, strict=True))
    else:
        geometry = shapely.box(min(lons), min(lats), max(lons), max(lats))
    assume(geometry.area > 1e-9)
    return geometry


def cell_box(cell: str) -> Any:
    side, west, south = map(float, cell.split("/"))
    return shapely.box(west, south, west + side, south + side)


def split(geometry: Any) -> Any:
    """``geometry`` split at 180°, independently of the code under test."""
    globe = shapely.box(-180, -90, 180, 90)
    shifted = shapely.transform(geometry, lambda xy: xy - [360, 0])
    return shapely.union(
        shapely.intersection(geometry, globe), shapely.intersection(shifted, globe)
    )


@given(data=st.data(), side=SIDES)
def test_geometries_that_intersect_share_a_cell(data: Any, side: float) -> None:
    window = data.draw(windows(side))
    footprint = data.draw(lonlat_geometries(side, window))
    box = data.draw(lonlat_geometries(side, window))
    assume(shapely.intersects(footprint, box))
    assert set(cover_cells(footprint, side)) & set(cover_cells(box, side))


@given(data=st.data(), side=st.sampled_from([5.0, 7.5, 36.0]))
def test_cover_is_the_cells_shapely_finds(data: Any, side: float) -> None:
    footprint = data.draw(lonlat_geometries(side, data.draw(windows(side))))
    cover = set(cover_cells(footprint, side))
    parts = split(footprint)
    lons = np.arange(round(-180 / side), round(180 / side)) * side
    lats = np.arange(math.floor(-90 / side), math.ceil(90 / side)) * side
    for lon in lons:
        for lat in lats:
            box = shapely.box(lon, lat, lon + side, lat + side)
            if shapely.intersection(parts, box).area > 1e-9:
                assert f"{side:g}/{lon:g}/{lat:g}" in cover
    # Nothing far away: a covering cell touches the footprint, the seam folded.
    for cell in cover:
        gap = min(
            shapely.distance(cell_box(cell), footprint),
            shapely.distance(cell_box(cell), parts),
            shapely.distance(shapely.box(-180, -90, 180, 90).exterior, parts),
        )
        assert gap < 1e-9


def test_cells_of_the_design_example() -> None:
    assert set(cover_cells(PERMIAN_TILE, 1.0)) == {
        "1/-104/31",
        "1/-103/31",
        "1/-104/32",
        "1/-103/32",
    }


def test_a_box_edge_on_a_cell_edge_touches_the_next_cell() -> None:
    # -101 is in [-101, -100), so the Permian box has 5 x 4 cells, not 4 x 4.
    cells = cover_cells(lonlat_box(-104.5, 30.5, -101.0, 33.5), 1.0)
    assert len(cells) == 20
    assert "1/-101/30" in cells


def test_a_triangle_leaves_out_the_cells_of_its_empty_corner() -> None:
    triangle = shapely.Polygon([(0, 0), (3, 0), (0, 3)])
    assert "1/2/2" not in cover_cells(triangle, 1.0)


def test_the_antimeridian_is_one_meridian() -> None:
    expected = {"1/179/0", "1/-180/0"}
    assert set(cover_cells(lonlat_box(179.5, 0.2, -179.5, 0.8), 1.0)) == expected
    # The same footprint, continuing past 180° instead of split there.
    assert set(cover_cells(shapely.box(179.5, 0.2, 180.5, 0.8), 1.0)) == expected
    # Both sides of the seam share a cell.
    east = cover_cells(shapely.box(179.5, 0.2, 180.0, 0.8), 1.0)
    west = cover_cells(shapely.box(-180.0, 0.2, -179.5, 0.8), 1.0)
    assert set(east) & set(west)


def test_poles_and_the_globe() -> None:
    assert cover_cells(shapely.Point(10.5, 90.0), 1.0) == ("1/10/89",)
    assert cover_cells(shapely.Point(10.5, -90.0), 1.0) == ("1/10/-90",)
    assert len(cover_cells(shapely.box(-180, -90, 180, 90), 5.0)) == 72 * 36
    # 36 divides 180 but not 90: the polar rows are cut short by the pole.
    assert len(cover_cells(shapely.box(-180, -90, 180, 90), 36.0)) == 10 * 6


def test_cell_strings_are_exact_decimals() -> None:
    cells = cover_cells(shapely.box(0.32, -0.28, 0.38, -0.22), 0.1)
    assert cells == ("0.1/0.3/-0.3",)


def test_cover_cells_edge_inputs() -> None:
    assert cover_cells(shapely.Polygon(), 1.0) == ()
    with pytest.raises(ValueError, match="not lon/lat"):
        cover_cells(shapely.box(500_000, 4_000_000, 510_000, 4_010_000), 1.0)


# --- CollectionSchema ---------------------------------------------------------


def test_cell_size_is_required_and_says_where_to_read() -> None:
    with pytest.raises(CollectionSchemaError, match="Choosing the cell size"):
        CollectionSchema()


@pytest.mark.parametrize("side", [0, -1.0, 7.0, 0.7, 360, math.nan, math.inf, "wide"])
def test_cell_size_must_divide_180(side: Any) -> None:
    with pytest.raises(CollectionSchemaError, match="cell_degrees"):
        CollectionSchema(cell_degrees=side)


@pytest.mark.parametrize("side", [0.1, 0.25, 0.5, 1, 5, 36, 180])
def test_cell_sizes_that_divide_180(side: float) -> None:
    assert CollectionSchema(cell_degrees=side).cell_degrees == side


@pytest.mark.parametrize(
    ("options", "field"),
    [
        ({"max_duration": pd.Timedelta(-1, "s")}, "max_duration"),
        ({"max_duration": pd.NaT}, "max_duration"),
        ({"max_duration": "soon"}, "max_duration"),
        ({"fields": {"a/b": "string"}}, "a/b"),
        ({"fields": {"a~b": "string"}}, "a~b"),
        ({"fields": {"": "string"}}, "fields"),
        ({"fields": {"filepath": "string"}}, "filepath"),
        ({"fields": {"algo": "text"}}, "algo"),
        ({"cell_scheme": "h3"}, "cell_scheme"),
    ],
)
def test_schema_refuses(options: dict[str, Any], field: str) -> None:
    with pytest.raises(CollectionSchemaError, match=field):
        CollectionSchema(cell_degrees=1.0, **options)


def test_schema_round_trips_through_json() -> None:
    attrs = json.loads(json.dumps(SCHEMA.to_attrs()))
    assert CollectionSchema.from_attrs(attrs) == SCHEMA


def test_schema_reads_the_design_example_and_refuses_other_versions() -> None:
    attrs = {
        "version": 1,
        "cell_scheme": "lonlat",
        "cell_degrees": 1.0,
        "max_duration": "PT1H",
        "fields": {"algo": "string"},
    }
    schema = CollectionSchema.from_attrs(attrs)
    assert schema.max_duration == pd.Timedelta(hours=1)
    with pytest.raises(CollectionSchemaError, match="version"):
        CollectionSchema.from_attrs({**attrs, "version": 2})
    del attrs["cell_degrees"]
    with pytest.raises(CollectionSchemaError, match="cell_degrees"):
        CollectionSchema.from_attrs(attrs)


def test_index_definitions() -> None:
    where = {
        "and": [
            {"node_type": "group"},
            {"attr": {"pointer": "/geocatalog:row", "exists": True}},
        ]
    }
    definitions = SCHEMA.index_definitions()
    assert all(d["where"] == where and d["strict"] is True for d in definitions)
    assert [(d["name"], d["value_type"], d["selector"]) for d in definitions] == [
        ("geocatalog:cell", "string", "/geocatalog:row/cells"),
        ("geocatalog:start_time", "timestamp", "/geocatalog:row/start_time"),
        ("geocatalog:kind", "string", "/geocatalog:row/kind"),
        *(
            (f"geocatalog:extras:{name}", kind, f"/geocatalog:row/extras/{name}")
            for name, kind in SCHEMA.fields.items()
        ),
    ]
    for definition in definitions:
        zoned = definition["value_type"] == "timestamp"
        assert definition.get("transforms") == (
            [{"assume_tz": "UTC"}] if zoned else None
        )


# --- the row ------------------------------------------------------------------


def encode(
    footprint: Any = PERMIAN_TILE, crs: Any = "EPSG:32613", **fields: Any
) -> dict[str, Any]:
    return encode_row({**ROW, **fields}, footprint=footprint, crs=crs, schema=SCHEMA)


def test_row_attribute_matches_the_design() -> None:
    row = encode(
        parent="icechunk://s3://bkt/scenes@abc/scenes/a",
        platform="sentinel-2a",
        algo="mf",
        **{"eo:cloud_cover": np.float32(4.0)},
    )
    assert json.loads(json.dumps(row, allow_nan=False)) == row
    assert row["start_time"] == "2026-06-03T17:45:21.000"
    assert row["bbox"] == [-103.62, 31.52, -102.45, 32.51]
    assert row["footprint"]["type"] == "Polygon"
    assert row["cells"] == ["1/-103/31", "1/-103/32", "1/-104/31", "1/-104/32"]
    # `algo` is not declared: stored, not indexed.
    assert row["extras"] == {
        "platform": "sentinel-2a",
        "algo": "mf",
        "eo:cloud_cover": 4.0,
    }


def test_row_decodes_to_a_catalog_row() -> None:
    parent = "icechunk://s3://bkt/scenes@abc/scenes/a"
    uri = "icechunk://s3://bkt/products@def/products/mf/a"
    row = decode_row(encode(parent=parent, orbit=7), filepath=uri)
    assert row.filepath == uri
    assert row.geometry.equals_exact(PERMIAN_TILE, 0.0)
    assert row.crs.to_epsg() == 4326
    assert row.interval == pd.Interval(
        ROW["start_time"], ROW["end_time"], closed="both"
    )
    assert row.extras == {
        "orbit": 7,
        "kind": "product",
        "parent": parent,
        "native_crs": "EPSG:32613",
    }
    with pytest.raises(CollectionSchemaError, match="footprint"):
        decode_row({"extras": {}, "kind": "scene", "crs": "x"}, filepath=uri)


def test_row_times_become_naive_utc_milliseconds() -> None:
    start = pd.Timestamp("2026-06-03T12:45:21.123456", tz="America/Chicago")
    row = encode(start_time=start, end_time=start, processed=start)
    assert row["start_time"] == "2026-06-03T17:45:21.123"
    assert row["extras"]["processed"] == "2026-06-03T17:45:21.123"


def test_row_footprint_is_stored_split_at_the_antimeridian() -> None:
    row = encode(footprint=shapely.box(179.5, 0.2, 180.5, 0.8))
    assert row["footprint"]["type"] == "MultiPolygon"
    assert row["cells"] == ["1/-180/0", "1/179/0"]


@pytest.mark.parametrize(
    ("fields", "named"),
    [
        ({"start_time": None}, "start_time"),
        ({"start_time": pd.NaT}, "start_time"),
        ({"end_time": "yesterday-ish"}, "end_time"),
        ({"end_time": pd.Timestamp("2026-06-03T17:45:20")}, "end_time"),
        ({"end_time": pd.Timestamp("2026-06-03T17:46:22")}, "max_duration"),
        ({"kind": "granule"}, "kind"),
        ({"parent": 3}, "parent"),
        ({"cells": ["1/0/0"]}, "cells"),
        ({"filepath": "a.tif"}, "filepath"),
        ({"run_time": "2026-06-01"}, "run_time"),
        ({"platform": 2}, "platform"),
        ({"platform": None}, "platform"),
        ({"eo:cloud_cover": "4.2"}, "eo:cloud_cover"),
        ({"eo:cloud_cover": math.nan}, "eo:cloud_cover"),
        ({"eo:cloud_cover": True}, "eo:cloud_cover"),
        ({"orbit": 1.5}, "orbit"),
        ({"orbit": 2**63}, "orbit"),
        ({"daytime": 1}, "daytime"),
        ({"processed": "later"}, "processed"),
        ({"note": math.inf}, "note"),
        ({"note": object()}, "note"),
        ({"crs": "EPSG:nope"}, "crs"),
        ({"footprint": shapely.Polygon()}, "footprint"),
        ({"footprint": shapely.box(5e5, 4e6, 6e5, 5e6)}, "footprint"),
    ],
)
def test_row_refusals_name_the_field(fields: dict[str, Any], named: str) -> None:
    with pytest.raises(CollectionSchemaError, match=named):
        encode(**fields)


def test_a_row_exactly_as_long_as_max_duration_is_kept() -> None:
    assert encode(end_time=ROW["start_time"] + SCHEMA.max_duration)


# --- create_collection (gate S2) ----------------------------------------------


@needs_icechunk
def test_create_collection_writes_the_schema_in_one_commit() -> None:
    import zarr

    repo = create_collection("memory://create-schema", SCHEMA)
    history = [snapshot.message for snapshot in repo.ancestry(branch="main")]
    assert history[0] == "Create the collection"
    root = zarr.open_group(repo.readonly_session("main").store, mode="r")
    assert CollectionSchema.from_attrs(root.attrs[SCHEMA_ATTR]) == SCHEMA


@needs_icechunk
def test_create_collection_refuses_what_is_already_there() -> None:
    import zarr
    from geocloud.icechunk import open_repo

    create_collection("memory://create-twice", SCHEMA)
    with pytest.raises(FileExistsError, match="already holds a collection"):
        create_collection("memory://create-twice", SCHEMA)

    repo = open_repo("memory://create-over-data", create=True)
    session = repo.writable_session("main")
    zarr.open_group(session.store, mode="a").create_group("scenes")
    before = session.commit("data")
    with pytest.raises(FileExistsError, match="not empty"):
        create_collection("memory://create-over-data", SCHEMA)
    assert repo.lookup_branch("main") == before


@needs_icechunk
def test_create_collection_completes_an_empty_repository() -> None:
    from geocloud.icechunk import open_repo

    open_repo("memory://create-resumed", create=True)
    assert create_collection("memory://create-resumed", SCHEMA)


@needs_icechunk
def test_create_collection_declares_the_indexes_on_spec_version_3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from geocloud import icechunk as cloud

    repo = cloud.open_repo("memory://create-indexes", create=True)
    created: list[dict[str, Any]] = []

    class Session:
        """An Icechunk 2 session that records `create_index` until its commit."""

        def __init__(self) -> None:
            self._session = repo.writable_session("main")
            self.store = self._session.store

        def create_index(
            self, name: str, value_type: str, selector: str, **options: Any
        ) -> None:
            created.append(
                {
                    "name": name,
                    "value_type": value_type,
                    "selector": selector,
                    **options,
                }
            )

        def commit(self, message: str) -> str:
            assert created, "the indexes belong to the schema's commit"
            return self._session.commit(message)

    class Repo:
        spec_version = 3

        def writable_session(self, branch: str) -> Session:
            return Session()

    monkeypatch.setattr(cloud, "open_repo", lambda uri, *, create: Repo())
    create_collection("memory://create-indexes", SCHEMA)
    assert created == SCHEMA.index_definitions()


@pytest.mark.ic3
def test_create_collection_builds_the_indexes_on_icechunk_3(tmp_path: Any) -> None:
    import icechunk

    path = str(tmp_path / "collection.icechunk")
    icechunk.Repository.create(icechunk.local_filesystem_storage(path), spec_version=3)
    repo = create_collection(path, SCHEMA)
    keys = ("name", "value_type", "selector", "where", "transforms", "strict")
    listed = [
        {key: getattr(index, key) for key in keys}
        for index in repo.readonly_session("main").list_indexes()
    ]
    declared = [{"transforms": [], **d} for d in SCHEMA.index_definitions()]
    assert sorted(listed, key=lambda d: d["name"]) == sorted(
        declared, key=lambda d: d["name"]
    )


def test_import_geocatalog_does_not_import_icechunk() -> None:
    code = "import sys, geocatalog.build; assert 'icechunk' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_extra_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "icechunk", None)
    with pytest.raises(ImportError, match=r"geotoolz-catalog\[icechunk\]"):
        create_collection("memory://no-extra", SCHEMA)
