"""`io.WriteIcechunk`: a scene's arrays as one group, committed, with a snapshot id."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from geoarray import GeoArray
from pipekit_ops import Operator

from geoops import io


icechunk = pytest.importorskip("icechunk")
xr = pytest.importorskip("xarray")
geocloud_icechunk = pytest.importorskip("geocloud.icechunk")

UTM = (60.0, 0.0, 500000.0, 0.0, -60.0, 4000000.0)


def _scene(seed: int = 0) -> dict[str, GeoArray]:
    """ΔX, the quality mask, p and Λ of one scene, on one (4, 5) grid."""
    rng = np.random.default_rng(seed)
    grid = {"transform": UTM, "crs": "EPSG:32612", "dims": "y x"}
    return {
        "delta_x": GeoArray(
            rng.normal(size=(4, 5)).astype(np.float32), fill_value=np.nan, **grid
        ),
        "quality": GeoArray(rng.random((4, 5)) > 0.5, fill_value=False, **grid),
        "prob": GeoArray(rng.random((4, 5)), fill_value=-1.0, **grid),
        "labels": GeoArray(
            rng.integers(0, 3, (4, 5)).astype(np.int32), fill_value=0, **grid
        ),
    }


def _read(repo_uri: str, group: str, snapshot_id: str) -> dict[str, GeoArray]:
    """The group at a snapshot, values as stored (no fill masking to NaN)."""
    repo = geocloud_icechunk.open_repo(repo_uri)
    store = repo.readonly_session(snapshot_id=snapshot_id).store
    ds = xr.open_zarr(store, group=group, consolidated=False, mask_and_scale=False)
    return {str(name): GeoArray.from_xarray(ds[name]) for name in ds.data_vars}


def _assert_bitwise(back: GeoArray, gt: GeoArray) -> None:
    np.testing.assert_array_equal(np.asarray(back), np.asarray(gt))
    assert np.asarray(back).dtype == np.asarray(gt).dtype
    assert back.crs == gt.crs
    np.testing.assert_array_equal(back.transform, gt.transform)
    np.testing.assert_equal(back.fill_value, gt.fill_value)


def test_reopens_at_the_returned_snapshot_bitwise(tmp_path: Path) -> None:
    repo = str(tmp_path / "products.icechunk")
    gt = _scene()["delta_x"]
    written = io.WriteIcechunk(repo=repo, group="S1/mf", message="scene S1")(gt)

    assert written == io.IcechunkWrite(repo, "S1/mf", written.snapshot_id)
    assert written.snapshot_id is not None
    _assert_bitwise(_read(repo, "S1/mf", written.snapshot_id)["values"], gt)
    opened = geocloud_icechunk.open_repo(repo)
    assert opened.lookup_snapshot(written.snapshot_id).message == "scene S1"


def test_a_rewrite_keeps_the_first_snapshot(tmp_path: Path) -> None:
    repo = str(tmp_path / "products.icechunk")
    write = io.WriteIcechunk(repo=repo, group="g")
    first_data, second_data = _scene(0)["prob"], _scene(1)["prob"]
    first = write(first_data)
    second = write(second_data)

    assert first.snapshot_id != second.snapshot_id
    _assert_bitwise(_read(repo, "g", first.snapshot_id)["values"], first_data)
    _assert_bitwise(_read(repo, "g", second.snapshot_id)["values"], second_data)


def test_a_dict_lands_as_siblings_in_one_commit(tmp_path: Path) -> None:
    repo = str(tmp_path / "products.icechunk")
    head = geocloud_icechunk.open_repo(repo, create=True).lookup_branch("main")
    scene = _scene()
    written = io.WriteIcechunk(repo=repo, group="S1/mf")(scene)

    back = _read(repo, "S1/mf", written.snapshot_id)
    assert set(back) == set(scene)
    for name, gt in scene.items():
        _assert_bitwise(back[name], gt)
    # One commit on top of the head the write started from.
    snapshot = geocloud_icechunk.open_repo(repo).lookup_snapshot(written.snapshot_id)
    assert snapshot.parent_id == head


def test_commit_none_batches_writes_into_one_snapshot() -> None:
    repo = "memory://test-write-icechunk-batch"
    a = io.WriteIcechunk(repo=repo, group="a", commit="none")
    first = a(_scene(0)["prob"])
    second = a(_scene(1)["labels"])
    assert first.snapshot_id is None and second.snapshot_id is None

    snapshot = a.commit_pending("two scenes")
    assert snapshot is not None
    assert a.commit_pending() is None  # nothing pending any more
    back = _read(repo, "a", snapshot)
    _assert_bitwise(back["values"], _scene(1)["labels"])


def test_a_failed_commit_keeps_the_pending_writes() -> None:
    repo = "memory://test-write-icechunk-retry"
    pending = io.WriteIcechunk(repo=repo, group="a", commit="none")
    pending(_scene(0)["prob"])

    class FailsOnce:
        """The pending session, whose first commit fails as storage might."""

        def __init__(self, session: object) -> None:
            self.session, self.failed = session, False

        def commit(self, *args: object, **kwargs: object) -> str:
            if not self.failed:
                self.failed = True
                raise OSError("storage unavailable")
            return self.session.commit(*args, **kwargs)  # type: ignore[attr-defined]

    pending._session = FailsOnce(pending._session)
    with pytest.raises(OSError, match="storage unavailable"):
        pending.commit_pending()
    snapshot = pending.commit_pending()
    assert snapshot is not None
    _assert_bitwise(_read(repo, "a", snapshot)["values"], _scene(0)["prob"])


def test_disjoint_concurrent_commits_rebase() -> None:
    repo = "memory://test-write-icechunk-rebase"
    pending = io.WriteIcechunk(repo=repo, group="a", commit="none")
    pending(_scene(0)["prob"])
    other = io.WriteIcechunk(repo=repo, group="b")(_scene(1)["prob"])

    snapshot = pending.commit_pending()
    ancestry = list(geocloud_icechunk.open_repo(repo).ancestry(snapshot_id=snapshot))
    assert other.snapshot_id in {s.id for s in ancestry}
    assert set(_read(repo, "b", snapshot)) == {"values"}


def test_a_conflict_that_remains_names_the_branch() -> None:
    repo = "memory://test-write-icechunk-conflict"
    io.WriteIcechunk(repo=repo, group="a")(_scene(0)["prob"])
    pending = io.WriteIcechunk(repo=repo, group="a", commit="none")
    pending(_scene(1)["prob"])
    io.WriteIcechunk(repo=repo, group="a")(_scene(2)["prob"])

    with pytest.raises(io.GeoToolzIOError, match="branch 'main'"):
        pending.commit_pending()


def test_icechunk_uri_and_mismatched_refs(tmp_path: Path) -> None:
    repo = str(tmp_path / "r.icechunk")
    written = io.WriteIcechunk(repo=f"icechunk://{repo}@main", group="g")(
        _scene()["prob"]
    )
    assert _read(repo, "g", written.snapshot_id)["values"].shape == (4, 5)
    plain = io.WriteIcechunk(repo=f"icechunk://{repo}", group="g")(_scene()["prob"])
    assert plain.snapshot_id != written.snapshot_id
    with pytest.raises(ValueError, match="names a ref or a group"):
        io.WriteIcechunk(repo=f"icechunk://{repo}@dev", group="g")(_scene()["prob"])


def test_arrays_that_cannot_share_a_group_are_refused() -> None:
    small = GeoArray(np.zeros((2, 2)), UTM, "EPSG:32612", dims="y x")
    large = GeoArray(np.zeros((3, 3)), UTM, "EPSG:32612", dims="y x")
    with pytest.raises(io.GeoToolzIOError, match="into one group"):
        io.WriteIcechunk(repo="memory://test-write-icechunk-refused", group="g")(
            {"a": small, "b": large}
        )
    shifted = GeoArray(
        np.zeros((2, 2)), (60.0, 0, 0, 0, -60.0, 0), "EPSG:32612", dims="y x"
    )
    with pytest.raises(io.GeoToolzIOError, match="into one group"):
        io.WriteIcechunk(repo="memory://test-write-icechunk-refused", group="g")(
            {"a": small, "b": shifted}
        )
    other_crs = GeoArray(np.zeros((2, 2)), UTM, "EPSG:32613", dims="y x")
    with pytest.raises(io.GeoToolzIOError, match="into one group"):
        io.WriteIcechunk(repo="memory://test-write-icechunk-refused", group="g")(
            {"a": small, "b": other_crs}
        )
    with pytest.raises(TypeError):
        io.WriteIcechunk(repo="memory://test-write-icechunk-refused", group="g")(
            {"a": np.zeros((2, 2))}
        )
    with pytest.raises(ValueError, match="commit"):
        io.WriteIcechunk(repo="memory://x", group="g", commit="later")  # type: ignore[arg-type]


def test_without_the_extra_the_call_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    write = io.WriteIcechunk(repo="memory://no-extra", group="g")  # builds fine
    monkeypatch.setitem(sys.modules, "icechunk", None)
    with pytest.raises(io.GeoToolzIOError, match=r"geotoolz-ops\[icechunk\]"):
        write(_scene()["prob"])
    monkeypatch.setitem(sys.modules, "geocloud", None)
    with pytest.raises(io.GeoToolzIOError, match=r"geotoolz-ops\[icechunk\]"):
        write(_scene()["prob"])


def test_config_round_trip_and_check_operator(tmp_path: Path) -> None:
    from geoops.testing import check_operator

    op = io.WriteIcechunk(
        repo="s3://bkt/products", group="S1/mf", branch="dev", chunks={"y": 2}
    )
    state = json.loads(json.dumps(op.state, allow_nan=False))
    clone = Operator.from_state(state)
    assert type(clone) is io.WriteIcechunk
    assert clone.get_config() == op.get_config()
    assert io.WriteIcechunk._terminal is True

    local = io.WriteIcechunk(repo=str(tmp_path / "c.icechunk"), group="g")
    check_operator(local, _scene()["prob"])
