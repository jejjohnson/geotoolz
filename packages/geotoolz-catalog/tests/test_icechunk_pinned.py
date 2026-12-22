"""`PinnedQuery`: a selection at a snapshot, its paths and its fingerprint."""

from __future__ import annotations

import pickle
from typing import Any

import pandas as pd
import pytest

from geocatalog import GeoSlice
from geocatalog.backends import IcechunkGeoCatalog, PinnedQuery
from geocatalog.build import CollectionSchema, create_collection
from tests.conftest import needs_icechunk
from tests.test_icechunk_transaction import ROW, scene


pytestmark = needs_icechunk

# The scenes are near 104 W, 32 N. Both boxes hold them and touch the same
# 1 degree cells.
BOX = (-104.5, 31.5, -103.5, 32.5)
SAME_CELLS = (-104.4, 31.5, -103.5, 32.5)
JUNE = (pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-30"))


@pytest.fixture
def catalog(request: pytest.FixtureRequest) -> IcechunkGeoCatalog:
    uri = f"memory://{request.node.name}"
    schema = CollectionSchema(
        cell_degrees=1.0, fields={"algo": "string", "cloud": "float64"}
    )
    create_collection(uri, schema)
    opened = IcechunkGeoCatalog.open(uri)
    with opened.transaction(message="two products") as txn:
        txn.put("products/b", scene(), {**ROW, "cloud": 5.0})
        txn.put("products/a", scene(1), {**ROW, "algo": "ace", "cloud": 50.0})
    return opened.at("main")


def test_paths_are_the_kept_groups_whatever_is_added_later(
    catalog: IcechunkGeoCatalog,
) -> None:
    pinned = catalog.pin(where={"algo": "mf"})
    version = pinned.fingerprint()
    assert catalog.pin().paths() == ["products/a", "products/b"]
    assert pinned.paths() == ["products/b"]
    with catalog.transaction(message="late") as txn:
        txn.put("products/c", scene(), ROW)
    assert pinned.paths() == ["products/b"]
    assert pickle.loads(pickle.dumps(pinned)).paths() == ["products/b"]
    moved_on = catalog.at("main").pin(where={"algo": "mf"})
    assert moved_on.paths() == ["products/b", "products/c"]
    assert moved_on.fingerprint() != version == pinned.fingerprint()


def test_a_slice_pins_like_its_parts(catalog: IcechunkGeoCatalog) -> None:
    slice_ = GeoSlice(
        bounds=BOX,
        interval=pd.Interval(*JUNE, closed="both"),
        resolution=(0.1, 0.1),
        crs="EPSG:4326",
    )
    by_slice = catalog.pin(slice_)
    by_parts = catalog.query(bounds=BOX, time=JUNE).pin()
    assert by_slice.paths() == ["products/a", "products/b"]
    assert by_slice.fingerprint() == by_parts.fingerprint()


@pytest.mark.parametrize(
    "changed",
    [
        {"bounds": SAME_CELLS},
        {"crs": "EPSG:4269"},
        {"time": (JUNE[0], pd.Timestamp("2026-06-29"))},
        {"where": {"cloud": (None, 11.0)}},
        {"where": {"cloud": (10.0, None)}},
        {"where": {"cloud": 10.0}},
        {"where": {}},
    ],
)
def test_any_change_of_the_query_changes_the_fingerprint(
    catalog: IcechunkGeoCatalog, changed: dict[str, Any]
) -> None:
    asked = {"bounds": BOX, "time": JUNE, "where": {"cloud": (None, 10.0)}}
    base = catalog.query(**asked).pin().fingerprint()
    assert catalog.query(**asked).pin().fingerprint() == base
    assert catalog.query(**{**asked, **changed}).pin().fingerprint() != base


def test_ways_of_writing_one_query_share_a_fingerprint(
    catalog: IcechunkGeoCatalog,
) -> None:
    def version(of: IcechunkGeoCatalog) -> str:
        return of.pin().fingerprint()

    box = catalog.query(bounds=(-104, 31, -103, 33))
    assert version(box) == version(
        catalog.query(bounds=(-104.0, 31.0, -103.0, 33.0), crs=4326)
    )
    mf = {"algo": "mf"}
    assert version(box.query(where=mf)) == version(
        catalog.query(where=mf).query(bounds=(-104, 31, -103, 33))
    )
    assert version(catalog.query()) == version(catalog)


def test_the_fingerprint_does_not_drift_between_releases() -> None:
    # A recorded version must stay reproducible. Do not update this value.
    assert PinnedQuery("s3://bkt/site", "3J8KQ1").fingerprint() == (
        "b0fcd62655556c96b8b5b93ecdcee6d587516c52d5ac84d2b580bb1a73e68efa"
    )
