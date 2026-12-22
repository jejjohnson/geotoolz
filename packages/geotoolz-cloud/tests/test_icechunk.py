"""`geocloud.icechunk`: repositories by URI, refs, snapshot reads, virtual chunks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from geocloud import credentials
from geocloud.icechunk import (
    RepoRef,
    merge_resolver,
    open_dataset,
    open_repo,
    parse_uri,
    resolve,
    virtual_container,
)


icechunk = pytest.importorskip("icechunk")
xr = pytest.importorskip("xarray")
zarr = pytest.importorskip("zarr")


def _write(repo: Any, group: str, values: np.ndarray, message: str) -> str:
    session = repo.writable_session("main")
    xr.Dataset({"v": (("y", "x"), values)}).to_zarr(
        session.store, group=group, consolidated=False, mode="a"
    )
    return session.commit(message)


# --- parse_uri ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("repository", "ref", "group"),
    [
        ("s3://bkt/s2-site", "3J8KQ1", "scenes/S2A_20260601_T30SYJ"),
        ("gs://bkt/a/b/c", "main", "products/mf/S2A"),
        ("az://account/container/repo", "v1.0", "x"),
        ("memory://demo", "main", ""),
        ("/data/products.icechunk", "train-2026-06", "cubes/s2"),
    ],
)
def test_parse_uri_round_trips(repository: str, ref: str, group: str) -> None:
    uri = f"icechunk://{repository}@{ref}" + (f"/{group}" if group else "")
    parsed, path = parse_uri(uri)
    assert parsed == RepoRef(repository, ref)
    assert path == group
    rebuilt = f"icechunk://{parsed.uri}@{parsed.ref}" + (f"/{path}" if path else "")
    assert rebuilt == uri


@pytest.mark.parametrize(
    "uri",
    [
        "icechunk://s3://bkt/s2-site/scenes/a",  # no @ref
        "s3://bkt/s2-site@main/scenes/a",  # not icechunk://
        "icechunk://@main/scenes/a",  # no repository
        "icechunk://s3://bkt/repo@/scenes/a",  # empty ref
    ],
)
def test_parse_uri_rejects(uri: str) -> None:
    with pytest.raises(ValueError, match="icechunk"):
        parse_uri(uri)


# --- open_repo ----------------------------------------------------------------


def test_memory_repository_opens_by_name() -> None:
    repo = open_repo("memory://test-memory-by-name", create=True)
    written = _write(repo, "g", np.ones((2, 2)), "one")
    again = open_repo("memory://test-memory-by-name")
    assert again.lookup_branch("main") == written


def test_local_repository_opens_by_path(tmp_path: Path) -> None:
    path = tmp_path / "repo.icechunk"
    written = _write(open_repo(str(path), create=True), "g", np.ones((2, 2)), "one")
    assert open_repo(str(path)).lookup_branch("main") == written
    assert open_repo(path.as_uri()).lookup_branch("main") == written


def test_a_created_repository_has_its_root_group() -> None:
    repo = open_repo("memory://test-root-group", create=True)
    root = zarr.open_group(repo.readonly_session("main").store, mode="r")
    assert list(root.members()) == []
    # Writers of disjoint groups from one head rebase onto each other.
    first, second = repo.writable_session("main"), repo.writable_session("main")
    for session, group in ((first, "a"), (second, "b")):
        xr.Dataset({"v": ("x", np.arange(3.0))}).to_zarr(
            session.store, group=group, consolidated=False
        )
    second.commit("b")
    first.commit("a", rebase_with=icechunk.ConflictDetector())
    assert set(open_dataset("memory://test-root-group")[0].children) == {"a", "b"}


def test_open_repo_without_create_needs_a_repository(tmp_path: Path) -> None:
    with pytest.raises(icechunk.IcechunkError):
        open_repo(str(tmp_path / "missing"))


def test_open_repo_rejects_icechunk_uris_and_unknown_locations() -> None:
    with pytest.raises(ValueError, match="parse_uri"):
        open_repo("icechunk://memory://x@main/g")
    with pytest.raises(ValueError, match="name the in-memory repository"):
        open_repo("memory://", create=True)
    with pytest.raises(ValueError, match="not a repository location"):
        open_repo("https://example.com/repo", create=True)


# --- resolve and open_dataset --------------------------------------------------


def test_resolve_branch_tag_and_id_agree() -> None:
    repo = open_repo("memory://test-resolve", create=True)
    written = _write(repo, "g", np.ones((2, 2)), "one")
    repo.create_tag("v1", written)
    assert resolve(repo, "main") == written
    assert resolve(repo, None) == written
    assert resolve(repo, "v1") == written
    assert resolve(repo, written) == written
    with pytest.raises(KeyError, match="not a branch, a tag or a snapshot id"):
        resolve(repo, "nope")


# --- merge_resolver -----------------------------------------------------------


def test_merge_resolver_on_spec_version_2_lets_disjoint_groups_land() -> None:
    repo = open_repo("memory://test-merge-resolver", create=True)
    assert repo.spec_version == 2
    assert isinstance(merge_resolver(repo), icechunk.ConflictDetector)

    # A parent both writers create would conflict, so it is committed first.
    parent = repo.writable_session("main")
    zarr.create_group(parent.store, path="scenes")
    parent.commit("scenes")

    session = repo.writable_session("main")
    zarr.create_group(session.store, path="scenes/a")
    first = _write(repo, "scenes/b", np.zeros((2, 3)), "b")
    second = session.commit("a", rebase_with=merge_resolver(repo), rebase_tries=1)
    assert first in {s.id for s in repo.ancestry(snapshot_id=second)}


def test_merge_resolver_follows_the_spec_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Which name is picked; Icechunk 3 itself is exercised by the ic3 workflow."""

    class MergeResolver:
        pass

    monkeypatch.setattr(
        icechunk, "BasicMergeConflictResolver", MergeResolver, raising=False
    )
    assert isinstance(merge_resolver(SimpleNamespace(spec_version=3)), MergeResolver)
    for older in (SimpleNamespace(spec_version=1), SimpleNamespace()):
        assert isinstance(merge_resolver(older), icechunk.ConflictDetector)


def test_open_dataset_reads_the_committed_snapshot(tmp_path: Path) -> None:
    uri = str(tmp_path / "cube.icechunk")
    repo = open_repo(uri, create=True)
    first_values = np.arange(6.0).reshape(2, 3)
    first = _write(repo, "cubes/s2", first_values, "first")
    repo.create_tag("train", first)
    second = _write(repo, "cubes/s2", first_values + 10, "second")

    ds, snapshot = open_dataset(uri, ref="train", group="cubes/s2")
    assert snapshot == first
    np.testing.assert_array_equal(ds["v"].values, first_values)

    ds, snapshot = open_dataset(uri, group="cubes/s2")  # main
    assert snapshot == second
    np.testing.assert_array_equal(ds["v"].values, first_values + 10)

    ds, snapshot = open_dataset(f"icechunk://{uri}@{first}/cubes/s2")
    assert snapshot == first
    np.testing.assert_array_equal(ds["v"].values, first_values)

    tree, snapshot = open_dataset(uri)
    assert snapshot == second
    assert isinstance(tree, xr.DataTree)
    np.testing.assert_array_equal(tree["cubes/s2"]["v"].values, first_values + 10)


# --- virtual chunks -------------------------------------------------------------


def _virtual_repo(root: Path) -> tuple[str, str, np.ndarray]:
    """A local-disk repository whose one array points at a local COG's tiles."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    data = np.arange(64 * 64, dtype="uint16").reshape(64, 64)
    cogs = root / "cogs"
    cogs.mkdir()
    cog = cogs / "a.tif"
    with rasterio.open(
        cog,
        "w",
        driver="COG",
        width=64,
        height=64,
        count=1,
        dtype="uint16",
        blocksize=32,
        compress="NONE",
        overviews="NONE",
        crs="EPSG:32631",
        transform=from_origin(0, 640, 10, 10),
    ) as dst:
        dst.write(data, 1)
    with rasterio.open(cog) as src:
        tiles = {
            (i, j): (
                int(src.get_tag_item(f"BLOCK_OFFSET_{j}_{i}", "TIFF", bidx=1)),
                int(src.get_tag_item(f"BLOCK_SIZE_{j}_{i}", "TIFF", bidx=1)),
            )
            for i in range(2)
            for j in range(2)
        }
    prefix = cogs.as_uri() + "/"
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(
        icechunk.VirtualChunkContainer(
            prefix, icechunk.local_filesystem_store(str(cogs))
        )
    )
    repo_path = str(root / "repo.icechunk")
    repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(repo_path), config=config
    )
    session = repo.writable_session("main")
    group = zarr.group(store=session.store)
    group.create_array(
        "band",
        shape=(64, 64),
        chunks=(32, 32),
        dtype="uint16",
        compressors=None,
        serializer=zarr.codecs.BytesCodec(endian="little"),
        fill_value=0,
    )
    for (i, j), (offset, length) in tiles.items():
        session.store.set_virtual_ref(
            f"band/c/{i}/{j}", prefix + "a.tif", offset=offset, length=length
        )
    session.commit("virtual band")
    return repo_path, prefix, data


def test_virtual_read_needs_its_prefix_authorised(tmp_path: Path) -> None:
    repo_path, prefix, data = _virtual_repo(tmp_path)

    unauthorised = open_repo(repo_path)
    store = unauthorised.readonly_session("main").store
    with pytest.raises(icechunk.InvalidInputError):
        zarr.open_group(store, mode="r")["band"][:]

    authorised = open_repo(repo_path, virtual_prefixes=(prefix,))
    store = authorised.readonly_session("main").store
    np.testing.assert_array_equal(zarr.open_group(store, mode="r")["band"][:], data)


# --- credentials -----------------------------------------------------------------


class _Recorder:
    """Stands in for icechunk's storage builders and `Repository`."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        for name in ("s3_storage", "gcs_storage", "azure_storage"):
            monkeypatch.setattr(icechunk, name, self._builder(name))
        recorder = self

        class Repository:
            @staticmethod
            def open(storage: Any, authorize_virtual_chunk_access: Any = None) -> Any:
                recorder.access = authorize_virtual_chunk_access
                return storage

        monkeypatch.setattr(icechunk, "Repository", Repository)

    def _builder(self, name: str) -> Any:
        def build(**kwargs: Any) -> str:
            self.calls.append((name, kwargs))
            return name

        return build


def test_storage_takes_the_registered_s3_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Recorder(monkeypatch).calls
    credentials.set_credentials(
        "s3://bkt",
        aws_access_key_id="AK",
        aws_secret_access_key="SK",
        region="eu-west-1",
        endpoint="http://localhost:9000",
    )
    open_repo("s3://bkt/products/site")
    assert calls == [
        (
            "s3_storage",
            {
                "bucket": "bkt",
                "prefix": "products/site",
                "access_key_id": "AK",
                "secret_access_key": "SK",
                "region": "eu-west-1",
                "endpoint_url": "http://localhost:9000",
                "allow_http": True,
                "force_path_style": True,
            },
        )
    ]


def test_storage_without_registration_uses_the_default_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Recorder(monkeypatch).calls
    open_repo("gs://bkt")
    credentials.set_credentials("az://acct/cont", sas_token="sv=1&sig=abc&sr=c")
    open_repo("az://acct/cont/repo")
    credentials.set_credentials("s3://pub", anonymous=True)
    open_repo("s3://pub/repo")
    assert calls == [
        ("gcs_storage", {"bucket": "bkt", "prefix": None, "from_env": True}),
        (
            "azure_storage",
            {
                "account": "acct",
                "container": "cont",
                "prefix": "repo",
                "sas_token": "sv=1&sig=abc&sr=c",
            },
        ),
        ("s3_storage", {"bucket": "pub", "prefix": "repo", "anonymous": True}),
    ]


def test_virtual_prefixes_take_their_roots_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recorder = _Recorder(monkeypatch)
    credentials.set_credentials("s3://public-cogs", anonymous=True, region="us-west-2")
    open_repo(
        "s3://bkt/site",
        virtual_prefixes=("s3://public-cogs/", "https://host/data/", "file:///data/"),
    )
    access = recorder.access
    assert set(access) == {"s3://public-cogs/", "https://host/data/", "file:///data/"}
    credentials.set_credentials("az://acct/raw", sas_token="sv=1&sig=abc&sr=c")
    blob = "https://acct.blob.core.windows.net/raw/"
    open_repo("s3://bkt/site", virtual_prefixes=(blob,))
    assert type(recorder.access[blob]).__name__ == "Static"
    assert type(access["s3://public-cogs/"]).__name__ == "Anonymous"
    assert access["https://host/data/"] is icechunk.credentials.HttpAccess
    assert access["file:///data/"] is icechunk.credentials.LocalFileSystemAccess


def test_virtual_container_reaches_the_bucket_without_its_secrets(
    tmp_path: Path,
) -> None:
    credentials.set_credentials(
        "s3://cogs",
        aws_access_key_id="AK",
        aws_secret_access_key="SK",
        region="eu-west-1",
        endpoint="http://localhost:9000",
    )
    container = virtual_container("s3://cogs/")
    assert container.url_prefix == "s3://cogs/"
    options = container.store._0
    assert (options.region, options.endpoint_url) == (
        "eu-west-1",
        "http://localhost:9000",
    )
    assert options.allow_http and options.force_path_style and not options.anonymous
    assert "SK" not in repr(container.store)

    assert virtual_container("https://host/").url_prefix == "https://host/"
    assert virtual_container("gs://cogs/").url_prefix == "gs://cogs/"
    local = virtual_container(f"{tmp_path.as_uri()}/")
    assert local.url_prefix == f"{tmp_path.as_uri()}/"
    with pytest.raises(ValueError, match="must end in '/'"):
        virtual_container("s3://cogs")
    with pytest.raises(ValueError, match="supported under"):
        virtual_container("az://account/container/")


def test_options_icechunk_cannot_take_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Recorder(monkeypatch)
    credentials.set_credentials("az://acct", use_azure_cli=True)
    with pytest.raises(ValueError, match="no Icechunk equivalent"):
        open_repo("az://acct/cont/repo")


# --- the extra ---------------------------------------------------------------------


def test_import_geocloud_does_not_import_icechunk() -> None:
    code = (
        "import sys, geocloud, geocloud.icechunk; "
        "assert 'icechunk' not in sys.modules, 'icechunk imported'; "
        "assert 'xarray' not in sys.modules, 'xarray imported'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_extra_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "icechunk", None)
    with pytest.raises(ImportError, match=r"geotoolz-cloud\[icechunk\]"):
        open_repo("memory://no-extra", create=True)
    monkeypatch.setitem(sys.modules, "xarray", None)
    with pytest.raises(ImportError, match=r"geotoolz-cloud\[icechunk\]"):
        open_dataset("memory://no-extra")
