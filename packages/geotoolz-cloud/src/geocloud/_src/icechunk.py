"""Icechunk repositories by URI, with the registry's credentials.

An Icechunk repository is a transactional Zarr store on object storage:
every commit makes an immutable snapshot with an id, and branches and tags
name snapshots. This module opens one from a URI (``s3://``, ``gs://``,
``az://``, a local path or ``memory://<name>``), builds its storage with
the credentials `geocloud.credentials` holds for the bucket, authorises the
virtual chunk containers a reader names, and reads a Dataset or a DataTree
at a snapshot.

A catalog row names its bytes with one URI that carries the repository
and the snapshot (design D9 of ``docs/catalog/design/icechunk-collections.md``)::

    icechunk://<repository URI>@<ref>/<group path>
    icechunk://s3://bkt/s2-site@3J8K…Q1/scenes/S2A_20260601_T30SYJ

``icechunk`` and ``xarray`` are imported inside the functions, so
``import geocloud`` works without the ``[icechunk]`` extra and only a call
that needs them names it.
"""

from __future__ import annotations

import dataclasses
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from geocloud._src.extras import missing_extra
from geocloud._src.redact import redact
from geocloud._src.store import _locate, get_obstore, local_path


if TYPE_CHECKING:
    import icechunk
    import xarray as xr


__all__ = [
    "RepoRef",
    "merge_resolver",
    "open_dataset",
    "open_repo",
    "parse_uri",
    "resolve",
    "virtual_container",
]

SCHEME = "icechunk://"
"""The scheme of a URI that names a repository, a ref and a group."""

_MEMORY = "memory://"
_DEFAULT_BRANCH = "main"

# One in-memory storage per `memory://<name>`, so a name opened twice in a
# process is one repository (an Icechunk in-memory storage is a fresh,
# empty store each time it is built).
_MEMORY_STORAGES: dict[str, Any] = {}
_MEMORY_LOCK = threading.Lock()

# The store options (`geocloud.store.get_obstore(uri).config`) that only
# say where the store is, not how to sign for it.
_LOCATION_KEYS = frozenset({"bucket", "account_name", "container_name"})


def _icechunk() -> Any:
    try:
        import icechunk
    except ImportError as exc:
        raise missing_extra("geocloud.icechunk", "icechunk") from exc
    return icechunk


def _xarray() -> Any:
    try:
        import xarray
    except ImportError as exc:
        raise missing_extra("geocloud.icechunk.open_dataset", "icechunk") from exc
    return xarray


@dataclasses.dataclass(frozen=True)
class RepoRef:
    """A repository and the state of it a reader means.

    Attributes:
        uri: Where the repository lives, e.g. ``"s3://bkt/s2-site-products"``,
            a local path or ``"memory://<name>"``.
        ref: A branch, a tag or a snapshot id; ``None`` means ``"main"``.

    Examples:
        >>> RepoRef("s3://bkt/s2-site", "main")
        RepoRef(uri='s3://bkt/s2-site', ref='main')
    """

    uri: str
    ref: str | None = None


def parse_uri(uri: str) -> tuple[RepoRef, str]:
    """Split ``icechunk://<repository>@<ref>/<group>`` into a `RepoRef` and a group.

    The repository URI may itself carry a scheme (``s3://…``) but no ``@``;
    the ref is a branch, a tag or a snapshot id and has no ``/``. Everything
    after the first ``/`` that follows the ref is the group path.

    Args:
        uri: An ``icechunk://`` URI.

    Returns:
        ``(RepoRef(repository, ref), group)``; the group is ``""`` when the
        URI names the whole repository.

    Raises:
        ValueError: ``uri`` does not start with ``icechunk://``, has no
            ``@<ref>``, or has an empty repository or ref.

    Examples:
        >>> parse_uri("icechunk://s3://bkt/s2-site@main/scenes/S2A_20260601")
        (RepoRef(uri='s3://bkt/s2-site', ref='main'), 'scenes/S2A_20260601')
        >>> parse_uri("icechunk:///data/products@v1")
        (RepoRef(uri='/data/products', ref='v1'), '')
    """
    if not uri.startswith(SCHEME):
        raise ValueError(
            f"geocloud.icechunk: {redact(uri)!r} is not an `{SCHEME}` URI."
        )
    body = uri[len(SCHEME) :]
    repository, at, rest = body.partition("@")
    if not at:
        raise ValueError(
            f"geocloud.icechunk: {redact(uri)!r} names no ref; write "
            f"`{SCHEME}<repository>@<branch, tag or snapshot id>/<group>`."
        )
    ref, _, group = rest.partition("/")
    if not repository or not ref:
        raise ValueError(
            f"geocloud.icechunk: {redact(uri)!r} has an empty repository or ref."
        )
    return RepoRef(repository, ref), group.strip("/")


# --- storage and credentials --------------------------------------------------


def _store_config(uri: str) -> dict[str, Any]:
    """The pool's normalised store options for ``uri``, credentials included.

    The same lookup `geocloud.store.get_obstore` makes (registered
    credentials for the bucket, merged into the client's config), so a root
    registered once opens its repositories too.
    """
    store = get_obstore(uri)
    if getattr(store, "credential_provider", None) is not None:
        raise ValueError(
            f"geocloud.icechunk: the credential provider registered for "
            f"{redact(uri)!r} cannot be handed to Icechunk; register static "
            "keys, a SAS token or `anonymous=True` for this root."
        )
    config = dict(getattr(store, "config", None) or {})
    return {k: v for k, v in config.items() if k not in _LOCATION_KEYS}


def _true(value: Any) -> bool:
    return str(value).lower() in ("true", "1", "yes")


def _take(config: dict[str, Any], uri: str, keys: dict[str, str]) -> dict[str, Any]:
    """Rename ``config``'s ``keys`` to Icechunk's names; refuse anything else."""
    unknown = sorted(set(config) - set(keys))
    if unknown:
        raise ValueError(
            f"geocloud.icechunk: the options {unknown} registered for "
            f"{redact(uri)!r} have no Icechunk equivalent."
        )
    return {keys[k]: v for k, v in config.items()}


_S3_KEYS = {
    "access_key_id": "access_key_id",
    "secret_access_key": "secret_access_key",
    "session_token": "session_token",
    "region": "region",
    "endpoint": "endpoint_url",
    "skip_signature": "anonymous",
    "virtual_hosted_style_request": "virtual_hosted_style_request",
    "request_payer": "requester_pays",
}
_GCS_KEYS = {
    "service_account": "service_account_file",
    "service_account_key": "service_account_key",
    "application_credentials": "application_credentials",
    "skip_signature": "anonymous",
}
_AZURE_KEYS = {
    "account_key": "access_key",
    "sas_key": "sas_token",
    "bearer_token": "bearer_token",
    "skip_signature": "anonymous",
}
_CREDENTIAL_ONLY = {
    "s3": ("access_key_id", "secret_access_key", "session_token", "anonymous"),
    "gcs": (
        "service_account_file",
        "service_account_key",
        "application_credentials",
        "anonymous",
    ),
    "azure": ("access_key", "sas_token", "bearer_token", "anonymous"),
}


def _signing(backend: str, uri: str) -> dict[str, Any]:
    """Icechunk's keywords for the registered options of ``uri``'s root."""
    keys = {"s3": _S3_KEYS, "gcs": _GCS_KEYS, "azure": _AZURE_KEYS}[backend]
    options = _take(_store_config(uri), uri, keys)
    if _true(options.pop("anonymous", False)):
        options["anonymous"] = True
    if not any(k in options for k in _CREDENTIAL_ONLY[backend]):
        # Nothing registered: the default chain (environment, instance
        # metadata, workload identity), as obstore's own default.
        options["from_env"] = True
    return options


def _s3_reach(options: dict[str, Any]) -> dict[str, Any]:
    """The options that say how to reach an S3 bucket, without the secrets."""
    reach = {key: options[key] for key in ("region", "endpoint_url") if key in options}
    for key in ("anonymous", "requester_pays"):
        if key in options:
            reach[key] = _true(options[key])
    endpoint = reach.get("endpoint_url")
    if endpoint:
        reach["allow_http"] = urlsplit(str(endpoint)).scheme == "http"
        reach["force_path_style"] = not _true(
            options.get("virtual_hosted_style_request", False)
        )
    return reach


def _memory_storage(uri: str) -> Any:
    name = uri[len(_MEMORY) :].strip("/")
    if not name:
        raise ValueError(
            "geocloud.icechunk: name the in-memory repository, `memory://<name>`."
        )
    with _MEMORY_LOCK:
        if name not in _MEMORY_STORAGES:
            _MEMORY_STORAGES[name] = _icechunk().in_memory_storage()
        return _MEMORY_STORAGES[name]


def _storage(uri: str) -> Any:
    """The Icechunk storage for a repository URI, signed with the registry."""
    ic = _icechunk()
    if uri.startswith(_MEMORY):
        return _memory_storage(uri)
    local = local_path(uri)
    if local is not None:
        return ic.local_filesystem_storage(str(Path(local).expanduser().absolute()))
    loc = _locate(uri)
    prefix = loc.key.strip("/")
    if loc.backend == "s3":
        signing = _signing("s3", uri)
        options = _s3_reach(signing) | {
            key: value
            for key, value in signing.items()
            if key in (*_CREDENTIAL_ONLY["s3"], "from_env")
        }
        return ic.s3_storage(bucket=loc.bucket, prefix=prefix or None, **options)
    if loc.backend == "gcs":
        return ic.gcs_storage(
            bucket=loc.bucket, prefix=prefix or None, **_signing("gcs", uri)
        )
    if loc.backend == "azure":
        return ic.azure_storage(
            account=loc.bucket,
            container=loc.scope,
            prefix=prefix,
            **_signing("azure", uri),
        )
    raise ValueError(
        f"geocloud.icechunk: {redact(uri)!r} is not a repository location; use "
        "s3://, gs://, az://, a local path or memory://<name>."
    )


def _container_credentials(prefix: str) -> Any:
    """The credentials Icechunk takes to read virtual chunks under ``prefix``."""
    ic = _icechunk()
    if prefix.startswith("file://") or local_path(prefix) is not None:
        return ic.credentials.LocalFileSystemAccess
    loc = _locate(prefix)
    if loc.backend == "http":
        # A plain HTTP(S) origin; an Azure blob URL resolves to "azure" above
        # and takes the container's registered credentials.
        return ic.credentials.HttpAccess
    if loc.backend not in _CREDENTIAL_ONLY:
        raise ValueError(
            f"geocloud.icechunk: no virtual chunk credentials for {redact(prefix)!r}."
        )
    options = {
        k: v
        for k, v in _signing(loc.backend, prefix).items()
        if k in (*_CREDENTIAL_ONLY[loc.backend], "from_env")
    }
    build = {
        "s3": ic.s3_credentials,
        "gcs": ic.gcs_credentials,
        "azure": ic.azure_credentials,
    }[loc.backend]
    return build(**options)


def virtual_container(prefix: str) -> icechunk.VirtualChunkContainer:
    """The container a writer declares so that ``prefix`` can hold virtual chunks.

    A virtual chunk is a byte range of a file that stays where it is. A
    repository holds references only to files under a container in its
    config, and the container says how to reach them: region, endpoint,
    anonymous access. Those come from the options registered with
    `geocloud.credentials`; secrets are never stored, so each reader
    authorises the prefix with its own (``open_repo(uri,
    virtual_prefixes=(prefix,))``).

    Args:
        prefix: ``"s3://bucket/"``, ``"gs://bucket/"``, ``"https://host/"`` or
            a local directory as ``"file:///data/cogs/"``, ending in ``/``.

    Returns:
        A container for ``RepositoryConfig.set_virtual_chunk_container``.

    Raises:
        ValueError: ``prefix`` does not end in ``/``, or is an Azure location,
            which is not supported yet.
        ImportError: The ``[icechunk]`` extra is not installed.

    Examples:
        >>> virtual_container("s3://public-cogs/").url_prefix
        's3://public-cogs/'
    """
    ic = _icechunk()
    if not prefix.endswith("/"):
        raise ValueError(
            f"geocloud.icechunk.virtual_container: {redact(prefix)!r} must end in '/'."
        )
    local = local_path(prefix)
    if local is not None:
        path = Path(local).expanduser().absolute()
        store = ic.local_filesystem_store(str(path))
        return ic.VirtualChunkContainer(f"{path.as_uri()}/", store)
    loc = _locate(prefix)
    if loc.backend == "s3":
        store = ic.s3_store(**_s3_reach(_signing("s3", prefix)))
    elif loc.backend == "gcs":
        store = ic.gcs_store()
    elif loc.backend == "http":
        store = ic.http_store()
    else:
        raise ValueError(
            f"geocloud.icechunk.virtual_container: {redact(prefix)!r}: virtual "
            "chunks are supported under s3://, gs://, https:// and file://."
        )
    return ic.VirtualChunkContainer(prefix, store)


def open_repo(
    uri: str,
    *,
    virtual_prefixes: tuple[str, ...] = (),
    create: bool = False,
) -> icechunk.Repository:
    """Open an Icechunk repository with geocloud's credentials.

    The storage is built from the URI: ``s3://bucket/prefix``,
    ``gs://bucket/prefix``, ``az://account/container/prefix``, a local
    path (or ``file://``) and ``memory://<name>`` (one in-memory repository
    per name and process). Its credentials are the ones
    `geocloud.credentials` holds for the bucket, the same lookup
    `geocloud.store.get_obstore` makes; with none registered, Icechunk's
    default chain (environment, instance metadata) applies, as in obstore.

    Every prefix in ``virtual_prefixes`` is authorised for virtual chunk
    reads with the registered credentials of its own root. The container
    itself is declared in the repository's config by its writer; a read of
    a virtual chunk under a prefix not authorised here fails with
    Icechunk's ``InvalidInputError``.

    Local-filesystem storage is not safe for concurrent commits: use it for
    tests and single writers.

    Args:
        uri: The repository location (not an ``icechunk://`` URI; split
            one with `parse_uri` first).
        virtual_prefixes: URL prefixes of virtual chunk containers to
            authorise, e.g. ``("s3://public-cogs/",)``.
        create: Create the repository when it does not exist, with its
            root group committed, so that writers of disjoint groups can
            rebase onto each other.

    Returns:
        The ``icechunk.Repository``.

    Raises:
        ValueError: An unsupported location, an ``icechunk://`` URI, or
            registered options Icechunk cannot take (a credential provider).
        ImportError: The ``[icechunk]`` extra is not installed.

    Examples:
        >>> repo = open_repo("memory://open-repo-doc", create=True)
        >>> repo.list_branches()
        {'main'}
    """
    if uri.startswith(SCHEME):
        raise ValueError(
            f"geocloud.icechunk.open_repo: {redact(uri)!r} names a ref and a "
            "group; open its repository, `parse_uri(uri)[0].uri`."
        )
    ic = _icechunk()
    storage = _storage(uri)
    access = (
        {prefix: _container_credentials(prefix) for prefix in virtual_prefixes}
        if virtual_prefixes
        else None
    )
    if create and not ic.Repository.exists(storage):
        repo = ic.Repository.create(storage, authorize_virtual_chunk_access=access)
        _commit_root_group(repo)
        return repo
    return ic.Repository.open(storage, authorize_virtual_chunk_access=access)


def _commit_root_group(repo: icechunk.Repository) -> None:
    """Give a new repository its root group, in a commit of its own.

    A new Icechunk repository has no root group, so two writers that each
    add a group to it would both create the root and their commits could
    never rebase. With the root committed once, writers of disjoint groups
    rebase cleanly.
    """
    import zarr

    session = repo.writable_session(_DEFAULT_BRANCH)
    zarr.open_group(session.store, mode="a")
    session.commit("Create the root group")


def merge_resolver(repo: icechunk.Repository) -> Any:
    """The ``rebase_with`` argument that lets writers of disjoint groups both land.

    A commit whose branch moved since its session began is rebased onto the
    new tip, and the solver for that depends on the repository's spec
    version. Up to version 2 it is ``icechunk.ConflictDetector()``. From
    version 3 a rebase is a merge, which refuses the Icechunk 2 solvers and
    takes ``icechunk.BasicMergeConflictResolver()``. Both keep changes made
    on one side only, and fail the commit with
    ``icechunk.RebaseFailedError`` when the two sides changed the same thing
    differently.

    On spec version 2 a parent group that both writers create is such a
    conflict: commit ``scenes`` once before two jobs write ``scenes/a`` and
    ``scenes/b``.

    Args:
        repo: An open repository.

    Returns:
        An ``icechunk.ConflictSolver`` up to spec version 2, an
        ``icechunk.MergeConflictResolver`` from version 3.

    Raises:
        ImportError: The ``[icechunk]`` extra is not installed.

    Examples:
        >>> repo = open_repo("memory://merge-resolver-doc", create=True)
        >>> session = repo.writable_session("main")
        >>> snapshot_id = session.commit(
        ...     "an empty commit", rebase_with=merge_resolver(repo), allow_empty=True
        ... )
        >>> resolve(repo, "main") == snapshot_id
        True
    """
    ic = _icechunk()
    # Clients without the attribute predate spec version 3.
    if getattr(repo, "spec_version", 2) >= 3:
        return ic.BasicMergeConflictResolver()
    return ic.ConflictDetector()


def resolve(repo: icechunk.Repository, ref: str | None) -> str:
    """The snapshot id a branch, a tag or an id names, now.

    A branch is tried first, then a tag, then the string as a snapshot id.

    Args:
        repo: An open repository.
        ref: A branch, a tag or a snapshot id; ``None`` means ``"main"``.

    Returns:
        The snapshot id.

    Raises:
        KeyError: ``ref`` is none of the three.

    Examples:
        >>> repo = open_repo("memory://resolve-doc", create=True)
        >>> resolve(repo, "main") == resolve(repo, None)
        True
    """
    ic = _icechunk()
    name = _DEFAULT_BRANCH if ref is None else ref
    for lookup in (repo.lookup_branch, repo.lookup_tag):
        try:
            return lookup(name)
        except ic.RefNotFoundError:
            pass
    try:
        return repo.lookup_snapshot(name).id
    except (ic.SnapshotNotFoundError, ic.InvalidInputError):
        pass
    raise KeyError(
        f"geocloud.icechunk: {name!r} is not a branch, a tag or a snapshot id "
        "of this repository."
    )


def open_dataset(
    uri: str,
    ref: str | None = None,
    *,
    group: str | None = None,
    virtual_prefixes: tuple[str, ...] = (),
) -> tuple[xr.Dataset | xr.DataTree, str]:
    """Read a repository at a ref, and say which snapshot was read.

    ``ref`` is resolved to a snapshot id first and the read session opened
    at that id, so the id returned is exactly the state read, even if the
    branch moves meanwhile. Pass it to a training dataset as its
    ``store_version`` (``geopatcher.integrations.train.XarrayWindowDataset``)
    to pin the data in the dataset's hash.

    Args:
        uri: The repository location, or an ``icechunk://`` URI whose ref
            and group are used unless ``ref`` / ``group`` are given.
        ref: A branch, a tag or a snapshot id; ``None`` means ``"main"``.
        group: The group to read as a Dataset; ``None`` reads the whole
            repository as a DataTree.
        virtual_prefixes: Virtual chunk containers to authorise (see
            `open_repo`).

    Returns:
        ``(data, snapshot_id)``: a lazy ``xarray.Dataset`` of ``group``, or
        an ``xarray.DataTree`` when ``group`` is ``None``, on a read-only
        session.

    Raises:
        KeyError: ``ref`` names nothing in the repository.
        ImportError: The ``[icechunk]`` extra is not installed.

    Examples:
        >>> import numpy as np
        >>> import xarray as xr
        >>> repo = open_repo("memory://open-dataset-doc", create=True)
        >>> session = repo.writable_session("main")
        >>> xr.Dataset({"v": ("x", np.arange(3.0))}).to_zarr(
        ...     session.store, group="cubes/a", consolidated=False
        ... ) is not None
        True
        >>> written = session.commit("one cube")
        >>> ds, snapshot = open_dataset("memory://open-dataset-doc", group="cubes/a")
        >>> ds["v"].values.tolist(), snapshot == written
        ([0.0, 1.0, 2.0], True)
    """
    if uri.startswith(SCHEME):
        repo_ref, path = parse_uri(uri)
        uri = repo_ref.uri
        ref = repo_ref.ref if ref is None else ref
        if group is None and path:
            group = path
    xr = _xarray()
    repo = open_repo(uri, virtual_prefixes=virtual_prefixes)
    snapshot_id = resolve(repo, ref)
    session = repo.readonly_session(snapshot_id=snapshot_id)
    if group is None:
        return xr.open_datatree(session.store, engine="zarr", consolidated=False), (
            snapshot_id
        )
    return xr.open_zarr(session.store, group=group, consolidated=False), snapshot_id
