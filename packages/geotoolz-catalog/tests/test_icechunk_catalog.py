"""`IcechunkGeoCatalog`: rows read off a collection's groups at a snapshot."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely

import geocatalog as gc
from geocatalog.backends import (
    CollectionSchemaError,
    IcechunkGeoCatalog,
    InMemoryGeoCatalog,
)
from geocatalog.build import CollectionSchema, create_collection
from tests.conftest import needs_duckdb, needs_icechunk
from tests.icechunk_collections import commit_rows
from tests.test_protocol_surface import _protocol_members


pytestmark = needs_icechunk

SCHEMA = CollectionSchema(
    cell_degrees=1.0,
    max_duration=pd.Timedelta(days=2),
    fields={
        "algo": "string",
        "eo:cloud_cover": "float64",
        "orbit": "int64",
        "processed": "timestamp",
    },
)


def row(day: int = 1, hours: float = 0.0, **fields: Any) -> dict[str, Any]:
    start = pd.Timestamp("2026-06-01") + pd.Timedelta(days=day - 1)
    end = start + pd.Timedelta(hours=hours)
    return {"kind": "product", "start_time": start, "end_time": end, **fields}


PERMIAN = {
    "scenes/s1": (shapely.box(-104, 31, -103, 32), {**row(1), "kind": "scene"}),
    "products/mf/a": (
        shapely.box(-104, 31, -103, 32),
        row(1, algo="mf", orbit=7, note={"by": ["me"]}, **{"eo:cloud_cover": 5.0}),
    ),
    "products/mf/b": (
        shapely.box(-102, 31, -101, 32),
        row(10, algo="mf", processed="2026-07-01", **{"eo:cloud_cover": 20.0}),
    ),
    "products/ace/c": (shapely.box(-90, 40, -89, 41), row(20, algo="ace")),
    "cubes/l3": (shapely.box(-110, 25, -95, 40), {**row(15), "kind": "cube"}),
}


def keys(catalog: gc.GeoCatalog) -> set[str]:
    """The group paths of a catalog's rows."""
    return {r.filepath.partition("@")[2].partition("/")[2] for r in catalog.iter_rows()}


@pytest.fixture
def collection(request: pytest.FixtureRequest) -> tuple[Any, str, str]:
    """``(repo, uri, snapshot)`` of a collection that holds `PERMIAN`."""
    uri = f"memory://{request.node.name}"
    repo = create_collection(uri, SCHEMA)
    return repo, uri, commit_rows(repo, SCHEMA, PERMIAN)


# --- opening and snapshots ----------------------------------------------------


def test_open_catalog_reads_every_row_pinned_to_the_snapshot(
    collection: tuple[Any, str, str],
) -> None:
    _, uri, snapshot = collection
    catalog = gc.open_catalog(f"icechunk://{uri}@main")
    assert isinstance(catalog, IcechunkGeoCatalog)
    assert catalog.snapshot == snapshot
    paths = [r.filepath for r in catalog.iter_rows()]
    assert paths == [f"icechunk://{uri}@{snapshot}/{key}" for key in sorted(PERMIAN)]
    first = next(r for r in catalog.iter_rows() if r.filepath.endswith("mf/a"))
    # Only the fields the group carries, and as they were written.
    assert first.extras == {
        "kind": "product",
        "native_crs": "EPSG:32613",
        "algo": "mf",
        "orbit": 7,
        "eo:cloud_cover": 5.0,
        "note": {"by": ["me"]},
    }
    assert keys(gc.open_catalog(uri, engine="icechunk")) == set(PERMIAN)


def test_a_snapshot_keeps_its_rows_after_a_later_commit(
    collection: tuple[Any, str, str],
) -> None:
    repo, uri, before = collection
    repo.create_tag("june", before)
    opened = gc.open_catalog(f"icechunk://{uri}@main")
    after = commit_rows(
        repo, SCHEMA, {"products/mf/z": (shapely.box(-104, 31, -103, 32), row(1))}
    )
    # A branch is resolved once, when the catalog is opened.
    assert keys(opened) == set(PERMIAN)
    for ref in (before, "june"):
        assert keys(gc.open_catalog(f"icechunk://{uri}@{ref}")) == set(PERMIAN)
        assert opened.at(ref).snapshot == before
    tip = opened.at("main")
    assert (tip.snapshot, keys(tip)) == (after, {*PERMIAN, "products/mf/z"})
    # The queries applied so far carry over.
    narrowed = opened.query(bounds=(-103.5, 31, -103.4, 31.1), time=("2026-06-01",) * 2)
    assert keys(narrowed) == {"scenes/s1", "products/mf/a"}
    assert keys(narrowed.at("main")) == keys(narrowed) | {"products/mf/z"}
    with pytest.raises(KeyError, match="nowhere"):
        opened.at("nowhere")


def test_groups_without_a_row_and_other_roots_are_not_rows() -> None:
    import zarr

    repo = create_collection("memory://foreign-groups", SCHEMA)
    box = shapely.box(0, 0, 1, 1)
    commit_rows(repo, SCHEMA, {"scenes/a": (box, row()), "scratch/b": (box, row())})
    session = repo.writable_session("main")
    zarr.open_group(session.store, path="scenes/no-row", mode="a")
    session.commit("a group with no row")
    assert keys(gc.open_catalog("icechunk://memory://foreign-groups@main")) == {
        "scenes/a"
    }


def test_open_refusals(collection: tuple[Any, str, str]) -> None:
    from geocloud.icechunk import open_repo

    _, uri, _ = collection
    at_main = f"icechunk://{uri}@main"
    with pytest.raises(ValueError, match="names a group"):
        gc.open_catalog(f"{at_main}/products/mf/a")
    with pytest.raises(ValueError, match="'duckdb' cannot read"):
        gc.open_catalog(at_main, engine="duckdb")
    with pytest.raises(ValueError, match="takes no kind"):
        gc.open_catalog(at_main, crs="EPSG:4326")
    with pytest.raises(ValueError, match="cannot contain '@'"):
        IcechunkGeoCatalog.open("memory://me@home")
    open_repo("memory://not-a-collection", create=True)
    with pytest.raises(CollectionSchemaError, match="not a collection"):
        gc.open_catalog("icechunk://memory://not-a-collection@main")


# --- query --------------------------------------------------------------------


def random_slices(count: int) -> list[gc.GeoSlice]:
    """Boxes over the test footprints, a third each in three CRSs."""
    rng = np.random.default_rng(664)
    slices = []
    for i in range(count):
        west, south = rng.uniform((-106, 28), (-98, 36))
        width, height = rng.uniform(0.05, 4, size=2)
        crs = ("EPSG:4326", "EPSG:32613", "EPSG:3857")[i % 3]
        to_crs = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        bounds = to_crs.transform_bounds(west, south, west + width, south + height)
        start = pd.Timestamp("2026-06-01") + pd.Timedelta(hours=rng.uniform(-48, 720))
        end = start + pd.Timedelta(hours=rng.uniform(1, 240))
        slices.append(
            gc.GeoSlice(
                bounds=bounds,
                interval=pd.Interval(start, end, closed="both"),
                resolution=(bounds[2] - bounds[0], bounds[3] - bounds[1]),
                crs=crs,
                align="off",
            )
        )
    return slices


@pytest.mark.parametrize(
    "backend", ["memory", pytest.param("duckdb", marks=needs_duckdb)]
)
def test_random_slices_keep_the_rows_the_other_backends_keep(backend: str) -> None:
    """Gate A1: the same keys for 100 random slices, in three CRSs."""
    rng = np.random.default_rng(1)
    rows = {}
    for i in range(150):
        lon, lat = rng.uniform((-106, 28), (-98, 36))
        # Tilted, so a footprint's bounds are not the footprint.
        tile = shapely.affinity.rotate(shapely.box(lon, lat, lon + 1, lat + 1), 30)
        rows[f"products/mf/{i:03d}"] = (tile, row(int(rng.integers(1, 30)), hours=30))
    uri = f"memory://gate-a1-{backend}"
    commit_rows(create_collection(uri, SCHEMA), SCHEMA, rows)
    catalog = gc.open_catalog(f"icechunk://{uri}@main")

    other: Any = InMemoryGeoCatalog(catalog.gdf, kind="raster")
    if backend == "duckdb":
        other = gc.backends.DuckDBGeoCatalog.from_memory(other)
    counts = []
    for slice_ in random_slices(100):
        kept = catalog.query(slice_)
        assert keys(kept) == keys(other.query(slice_))
        counts.append(len(kept))
    assert min(counts) == 0
    assert max(counts) > 10


@pytest.mark.parametrize(
    ("where", "kept"),
    [
        ({"algo": "mf"}, {"products/mf/a", "products/mf/b"}),
        ({"kind": "cube"}, {"cubes/l3"}),
        # lo ≤ v < hi: 20 is not under 20, and a row without the field never matches.
        ({"eo:cloud_cover": (None, 20.0)}, {"products/mf/a"}),
        ({"eo:cloud_cover": (20, None)}, {"products/mf/b"}),
        ({"eo:cloud_cover": [None, None]}, {"products/mf/a", "products/mf/b"}),
        ({"orbit": np.int64(7)}, {"products/mf/a"}),
        ({"processed": ("2026-06-30", pd.Timestamp("2026-07-02"))}, {"products/mf/b"}),
        ({"kind": "product", "algo": "ace"}, {"products/ace/c"}),
    ],
)
def test_where_filters_declared_fields(
    collection: tuple[Any, str, str], where: dict[str, Any], kept: set[str]
) -> None:
    catalog = gc.open_catalog(f"icechunk://{collection[1]}@main")
    assert keys(catalog.query(where=where)) == kept


@pytest.mark.parametrize(
    ("where", "named"),
    [
        ({"note": "x"}, "declares no field 'note'"),
        ({"kind": "granule"}, "kind"),
        ({"orbit": "7"}, "orbit"),
        ({"algo": None}, "algo"),
        ({"eo:cloud_cover": (0, 1, 2)}, "eo:cloud_cover"),
    ],
)
def test_where_refusals_name_the_field(
    collection: tuple[Any, str, str], where: dict[str, Any], named: str
) -> None:
    catalog = gc.open_catalog(f"icechunk://{collection[1]}@main")
    with pytest.raises(CollectionSchemaError, match=named):
        catalog.query(where=where)


def test_queries_chain_and_refuse_a_slice_with_its_parts(
    collection: tuple[Any, str, str],
) -> None:
    catalog = gc.open_catalog(f"icechunk://{collection[1]}@main")
    west = catalog.query(bounds=(-105, 30, -100, 33))
    assert keys(west) == {"scenes/s1", "products/mf/a", "products/mf/b", "cubes/l3"}
    early = west.query(time=("2026-06-01", "2026-06-10"))
    assert keys(early.query(where={"algo": "mf"})) == {"products/mf/a", "products/mf/b"}
    assert len(catalog) == len(PERMIAN)
    with pytest.raises(TypeError, match="either slice_ or"):
        catalog.query(random_slices(1)[0], crs="EPSG:4326")


# --- the shared protocol ------------------------------------------------------


def test_satisfies_the_protocol(collection: tuple[Any, str, str]) -> None:
    catalog = gc.open_catalog(f"icechunk://{collection[1]}@main")
    assert isinstance(catalog, gc.GeoCatalog)
    assert [m for m in sorted(_protocol_members()) if not hasattr(catalog, m)] == []
    memory = InMemoryGeoCatalog(catalog.gdf, kind="raster")
    assert catalog.crs == memory.crs
    assert catalog.total_bounds == memory.total_bounds == (-110, 25, -89, 41)
    assert catalog.temporal_extent == memory.temporal_extent
    slices = catalog.iter_slices(resolution=(0.5, 0.5))
    assert list(slices) == list(memory.iter_slices(resolution=(0.5, 0.5)))
    assert catalog.get_config()["snapshot"] == collection[2]


def test_an_empty_result_is_a_catalog(collection: tuple[Any, str, str]) -> None:
    empty = gc.open_catalog(f"icechunk://{collection[1]}@main").query(
        bounds=(0, 0, 1, 1)
    )
    assert (len(empty), empty.temporal_extent) == (0, None)
    assert np.isnan(empty.total_bounds).all()
    assert {"kind", "native_crs", *SCHEMA.fields} <= set(empty.gdf.columns)
    assert (
        len(empty.query(where={"algo": "mf"}, time=("2026-01-01", "2027-01-01"))) == 0
    )
    assert len(empty.union(empty)) == 0


def test_set_algebra_gives_in_memory_catalogs(collection: tuple[Any, str, str]) -> None:
    repo, uri, before = collection
    commit_rows(repo, SCHEMA, {"scenes/s2": (shapely.box(0, 0, 1, 1), row())})
    old = gc.open_catalog(f"icechunk://{uri}@{before}")
    new = gc.open_catalog(f"icechunk://{uri}@main")
    both = gc.union(old, new)
    assert len(both) == len(old) + len(new)
    snapshots = {
        r.filepath.partition("@")[2].partition("/")[0] for r in both.iter_rows()
    }
    assert snapshots == {old.snapshot, new.snapshot}

    aoi = InMemoryGeoCatalog(new.query(where={"kind": "scene"}).gdf, kind="vector")
    pairs = new.query(where={"algo": "mf"}).intersect(aoi)
    assert keys(pairs) == {"products/mf/a"}
    # And as the right-hand side of another backend.
    assert len(aoi.intersect(new.query(where={"algo": "mf"}))) == 1


def test_export_to_geoparquet(collection: tuple[Any, str, str], tmp_path: Path) -> None:
    catalog = gc.open_catalog(f"icechunk://{collection[1]}@main").query(
        where={"algo": "mf"}
    )
    catalog.to_geoparquet(tmp_path / "rows.parquet")
    back = gc.open_catalog(tmp_path / "rows.parquet", engine="memory")
    assert keys(back) == keys(catalog)
    assert back.total_bounds == catalog.total_bounds


def test_local_repository(tmp_path: Path) -> None:
    uri = str(tmp_path / "permian.icechunk")
    commit_rows(create_collection(uri, SCHEMA), SCHEMA, PERMIAN)
    assert keys(gc.open_catalog(f"icechunk://{uri}@main")) == set(PERMIAN)


# --- the extra ----------------------------------------------------------------


def test_import_does_not_import_icechunk() -> None:
    code = (
        "import sys, geocatalog.backends as b; b.IcechunkGeoCatalog; "
        "assert 'icechunk' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_extra_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "icechunk", None)
    with pytest.raises(ImportError, match=r"geotoolz-catalog\[icechunk\]"):
        gc.open_catalog("icechunk://memory://no-extra@main")
