"""Gate J1: a geopatcher dataset versioned by a geocatalog `PinnedQuery`.

It sits here because a change to either package must run it.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
import zarr

from geocatalog.backends import IcechunkGeoCatalog, PinnedQuery
from geocatalog.build import CollectionSchema, create_collection
from geopatcher.integrations.train import XarrayWindowDataset
from geopatcher.temporal.stencils import TimeStencil


def content_hash(pinned: PinnedQuery, *, seed: int = 0) -> str:
    time = np.arange("2026-06-01", "2026-06-11", dtype="datetime64[D]")
    ds = xr.Dataset({"ch4": ("time", np.arange(10.0))}, coords={"time": time})
    point = TimeStencil("0D", "0D", "0D", closed="both")
    return XarrayWindowDataset(
        {"input": ds, "target": ds},
        {"input": point, "target": point},
        store_version=pinned.fingerprint(),
        seed=seed,
    ).content_hash()


def test_content_hash_follows_the_snapshot_the_selection_and_the_config() -> None:
    uri = "memory://gate-j1"
    repo = create_collection(uri, CollectionSchema(cell_degrees=1.0))
    catalog = IcechunkGeoCatalog.open(uri)
    pinned = catalog.query(bounds=(-104.5, 31.5, -103.5, 32.5)).pin()
    base = content_hash(pinned)

    session = repo.writable_session("main")
    zarr.open_group(session.store, mode="a").create_group("scenes/later")
    session.commit("later")

    assert content_hash(pinned) == base
    same_cells = catalog.query(bounds=(-104.4, 31.5, -103.5, 32.5)).pin()
    later = catalog.at("main").query(bounds=(-104.5, 31.5, -103.5, 32.5)).pin()
    changed = [
        content_hash(later),
        content_hash(same_cells),
        content_hash(pinned, seed=1),
    ]
    assert len({base, *changed}) == 4
