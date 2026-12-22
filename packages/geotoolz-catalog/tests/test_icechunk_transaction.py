"""`IcechunkGeoCatalog.transaction`: carriers and their rows in one commit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely.ops
from geoarray import GeoArray

from geocatalog.backends import (
    CatalogConflictError,
    CatalogTransaction,
    CollectionSchemaError,
    IcechunkGeoCatalog,
)
from geocatalog.build import CollectionSchema, create_collection
from tests.conftest import needs_icechunk


pytestmark = needs_icechunk

SCHEMA = CollectionSchema(cell_degrees=1.0, fields={"algo": "string"})
WHEN = pd.Timestamp("2026-06-03T17:45:21")
ROW = {"kind": "product", "algo": "mf", "start_time": WHEN, "end_time": WHEN}


def scene(seed: int = 0, *, east: float = 600_000.0, epsg: int = 32613) -> GeoArray:
    """A (2, 8, 6) float32 scene at 20 m, with a NaN fill in one corner."""
    data = np.random.default_rng(seed).normal(size=(2, 8, 6)).astype("float32")
    data[:, 0, 0] = np.nan
    transform = (20.0, 0.0, east, 0.0, -20.0, 3_550_000.0)
    return GeoArray(data, transform, epsg, fill_value=np.nan, dims="band y x")


def read(catalog: IcechunkGeoCatalog, key: str) -> GeoArray:
    """The carrier at ``key``, read from the repository at the snapshot."""
    import xarray as xr

    store = catalog.repo.readonly_session(snapshot_id=catalog.snapshot).store
    group = xr.open_zarr(store, group=key, consolidated=False, mask_and_scale=False)
    return GeoArray.from_xarray(group["values"])


def keys(catalog: IcechunkGeoCatalog) -> list[str]:
    return [r.filepath.partition("@")[2].partition("/")[2] for r in catalog.iter_rows()]


def messages(catalog: IcechunkGeoCatalog, branch: str = "main") -> list[str]:
    return [s.message for s in catalog.repo.ancestry(branch=branch)]


@pytest.fixture(params=["memory", "disk"])
def catalog(request: pytest.FixtureRequest, tmp_path: Path) -> IcechunkGeoCatalog:
    uri = f"memory://{request.node.name}"
    if request.param == "disk":
        uri = str(tmp_path / "collection.icechunk")
    create_collection(uri, SCHEMA)
    return IcechunkGeoCatalog.open(uri)


def test_put_writes_the_carrier_and_its_row_in_one_commit(
    catalog: IcechunkGeoCatalog,
) -> None:
    before = messages(catalog)
    carrier = scene()
    stamp = {"pipekit:pipeline_hash": "ab12"}
    with catalog.transaction(message="two products") as txn:
        assert isinstance(txn, CatalogTransaction)
        parent = "icechunk://s3://bkt/scenes@ABC/scenes/s"
        key = txn.put(
            "/products/mf/a/", carrier, {**ROW, "parent": parent}, stamp=stamp
        )
        txn.put("scenes/b", scene(1, epsg=32614), {**ROW, "kind": "scene"})
        assert txn.snapshot is None
        with pytest.raises(RuntimeError, match="commit first"):
            txn.uri(key)
    assert messages(catalog) == ["two products", *before]
    assert len(catalog) == 0

    after = catalog.at("main")
    assert after.snapshot == txn.snapshot
    row, other = after.iter_rows()
    assert (
        row.filepath == txn.uri(key) == f"icechunk://{catalog.uri}@{txn.snapshot}/{key}"
    )
    assert row.extras == {
        "kind": "product",
        "algo": "mf",
        "parent": parent,
        "pipekit:pipeline_hash": "ab12",
        "native_crs": "EPSG:32613",
    }
    assert other.extras["native_crs"] == "EPSG:32614"
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", carrier.crs, always_xy=True)
    outline = shapely.ops.transform(to_utm.transform, row.geometry)
    assert outline.bounds == pytest.approx((600_000, 3_549_840, 600_120, 3_550_000))
    stored = read(after, key)
    np.testing.assert_array_equal(stored.data, carrier.data)
    np.testing.assert_array_equal(stored.transform, carrier.transform)
    assert stored.crs == carrier.crs


def test_a_transaction_that_raises_changes_nothing(catalog: IcechunkGeoCatalog) -> None:
    """Gate B1."""
    with pytest.raises(ZeroDivisionError), catalog.transaction(message="x") as txn:
        txn.put("products/mf/a", scene(), ROW)
        raise ZeroDivisionError
    assert catalog.repo.lookup_branch("main") == catalog.snapshot
    assert len(catalog.at("main")) == 0
    with pytest.raises(RuntimeError, match="is over"):
        txn.put("products/mf/a", scene(), ROW)


def test_an_old_snapshot_reads_the_same_after_ten_commits(
    catalog: IcechunkGeoCatalog,
) -> None:
    """Gate B2."""
    with catalog.transaction(message="first") as txn:
        txn.put("products/mf/0", scene(0), ROW)
    catalog.tag("v1", txn.snapshot)
    rows = list(catalog.at("v1").iter_rows())
    for i in range(1, 11):
        with catalog.transaction(message=f"commit {i}") as later:
            later.put(f"products/mf/{i}", scene(i), ROW)
    assert len(catalog.at("main")) == 11
    first = IcechunkGeoCatalog.open(catalog.uri, "v1")
    assert list(first.iter_rows()) == rows
    np.testing.assert_array_equal(read(first, "products/mf/0").data, scene(0).data)


def test_two_writers_from_one_head_both_land(catalog: IcechunkGeoCatalog) -> None:
    """Gate B3': one commit each, in sequence, and both rows at the tip."""
    before = messages(catalog)
    one = catalog.transaction(message="one")
    two = catalog.transaction(message="two")
    one.put("products/a", scene(1), ROW)
    two.put("products/b", scene(2), ROW)
    one.commit()
    tip = two.commit()
    assert messages(catalog) == ["two", "one", *before]
    at_tip = catalog.at(tip)
    assert keys(at_tip.query(where={"algo": "mf"})) == ["products/a", "products/b"]
    np.testing.assert_array_equal(read(at_tip, "products/a").data, scene(1).data)


def test_one_key_written_twice_is_a_conflict(catalog: IcechunkGeoCatalog) -> None:
    one = catalog.transaction(message="one")
    two = catalog.transaction(message="two")
    for txn in (one, two):
        txn.put("products/a", scene(), ROW)
        txn.put(f"products/{id(txn)}", scene(), ROW)
    head = one.commit()
    with pytest.raises(CatalogConflictError, match="committed products/a to"):
        two.commit()
    assert catalog.repo.lookup_branch("main") == head
    with pytest.raises(RuntimeError, match="is over"):
        two.put("products/b", scene(), ROW)
    # Once it is on the branch, the refusal comes at `put`.
    with pytest.raises(CatalogConflictError, match="products/a already exists"):
        catalog.transaction(message="three").put("products/a", scene(), ROW)


def test_a_parent_group_both_writers_create_says_to_run_again(
    catalog: IcechunkGeoCatalog,
) -> None:
    one = catalog.transaction(message="one")
    two = catalog.transaction(message="two")
    one.put("products/new/a", scene(), ROW)
    two.put("products/new/b", scene(), ROW)
    one.commit()
    with pytest.raises(CatalogConflictError, match=r"products/new .*run the transac"):
        two.commit()
    with catalog.transaction(message="two again") as again:
        again.put("products/new/b", scene(), ROW)
    assert keys(catalog.at("main")) == ["products/new/a", "products/new/b"]


def test_a_new_branch_starts_at_the_catalog_and_leaves_main(
    catalog: IcechunkGeoCatalog,
) -> None:
    with catalog.transaction(branch="mf-v2", message="trial") as txn:
        txn.put("products/mf/a", scene(), ROW)
    assert keys(catalog.at("mf-v2")) == ["products/mf/a"]
    assert catalog.repo.lookup_branch("main") == catalog.snapshot


def test_an_empty_transaction_commits_nothing(catalog: IcechunkGeoCatalog) -> None:
    before = messages(catalog)
    with catalog.transaction(message="nothing") as txn:
        pass
    assert txn.snapshot == catalog.snapshot
    assert messages(catalog) == before


@pytest.mark.parametrize(
    "key", ["a", "products", "meta/a", "products//a", "products/.."]
)
def test_keys_outside_the_layout_are_refused(
    catalog: IcechunkGeoCatalog, key: str
) -> None:
    with pytest.raises(ValueError, match="name a group under"):
        catalog.transaction(message="x").put(key, scene(), ROW)


def test_a_refused_or_failed_put_leaves_no_group(
    catalog: IcechunkGeoCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    import geoops.io

    with catalog.transaction(message="survivors") as txn:
        txn.put("scenes/a", scene(), ROW)
        with pytest.raises(ValueError, match="scenes/a is itself"):
            txn.put("scenes/a/b", scene(), ROW)
        with pytest.raises(CollectionSchemaError, match="max_duration"):
            txn.put("scenes/c", scene(), {**ROW, "end_time": WHEN + pd.Timedelta("1D")})
        with pytest.raises(CollectionSchemaError, match="algo: given by both"):
            txn.put("scenes/c", scene(), ROW, stamp={"algo": "ace"})

        class Interrupted(geoops.io.WriteZarr):
            def _apply(self, gt: Any) -> None:
                super()._apply(gt)
                raise OSError("disk full")

        with monkeypatch.context() as patch, pytest.raises(OSError, match="disk full"):
            patch.setattr(geoops.io, "WriteZarr", Interrupted)
            txn.put("products/new/d", scene(), ROW)
    import zarr

    store = catalog.repo.readonly_session("main").store
    assert list(zarr.open_group(store, path="scenes", mode="r")) == ["a"]
    # Nor the parent made for it, which could conflict with another writer's.
    assert list(zarr.open_group(store, path="products", mode="r")) == []


def test_footprint_across_the_antimeridian(catalog: IcechunkGeoCatalog) -> None:
    # UTM zone 60's eastern edge: 834 km east at the equator is 180°.
    across = GeoArray(
        np.zeros((1, 4, 4), "f4"),
        (20_000.0, 0.0, 800_000.0, 0.0, -20_000.0, 100_000.0),
        32660,
        dims="band y x",
    )
    with catalog.transaction(message="dateline") as txn:
        txn.put("scenes/fiji", across, {**ROW, "kind": "scene"})
    after = catalog.at("main")
    assert next(after.iter_rows()).geometry.area < 1
    assert len(after.query(bounds=(179.9, 0.5, 179.95, 0.6))) == 1
    assert len(after.query(bounds=(-179.95, 0.5, -179.9, 0.6))) == 1
    assert len(after.query(bounds=(0, 0.5, 1, 0.6))) == 0


def test_footprint_around_a_pole(catalog: IcechunkGeoCatalog) -> None:
    # The Arctic sea-ice grid: ±3000 km about the pole, so to 63° N at an
    # edge's middle and 52° N at a corner.
    arctic = GeoArray(
        np.zeros((1, 6, 6), "f4"),
        (1e6, 0.0, -3e6, 0.0, -1e6, 3e6),
        3413,
        dims="band y x",
    )
    with catalog.transaction(message="sea ice") as txn:
        txn.put("scenes/arctic", arctic, ROW)
    after = catalog.at("main")
    for lat in (70.0, 85.0, 89.9):
        for lon in (-179.0, -90.0, 0.0, 90.0, 179.0):
            box = (lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05)
            assert len(after.query(bounds=box)) == 1, (lon, lat)
    assert len(after.query(bounds=(0, 40, 1, 41))) == 0
    assert len(after.query(bounds=(0, -89, 1, -88))) == 0


def test_uri_only_names_rows_of_the_transaction(catalog: IcechunkGeoCatalog) -> None:
    with catalog.transaction(message="one") as txn:
        txn.put("scenes/a", scene(), ROW)
    assert txn.uri("scenes/a") == next(catalog.at("main").iter_rows()).filepath
    with pytest.raises(KeyError, match="scenes/b"):
        txn.uri("scenes/b")
