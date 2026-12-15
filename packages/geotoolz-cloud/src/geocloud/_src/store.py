"""Process-global ``obstore`` client pool — the one pool of the geotoolz stack.

`geocloud.cog` reads through it, geopatcher's `CogField` and geoproducts'
cloud byte reads take their clients from the public `geocloud.store`
module, and geotoolz-products' ``[obstore]`` extra installs it. A process
that talks to one bucket through them therefore builds one client and one
HTTP/2 connection pool for it, and
`clear_obstore_pool` empties it for every package.

Surfaces:

- `get_obstore` — the pooled ``ObjectStore`` for a URI.
- `object_key` — the key to request from that store for the same URI.
- `get_range_bytes` — async byte-range fetch through the pool.
- `clear_obstore_pool` — drop every pooled client (also runs after fork).
- `set_obstore_pool_maxsize` — LRU cap (default 64).
- `mount` / `unmount` — serve one bucket / container / host from a store
  you built (a ``MemoryStore`` in tests, a store with a custom credential
  provider); `get_obstore` returns it for every URI under that root.
- `local_path` — the filesystem path a location names, or ``None`` for a
  remote URI: the one rule the stack uses to tell the two apart.

Every pooled store is built **without a prefix**: a client is shared by
every object under its bucket / container, so baking the first object's
path into it would corrupt every later request. `object_key` therefore
always returns the full key within the bucket / container, and
``get_obstore(uri)`` + ``object_key(uri)`` always address ``uri``.

Supported URI forms (store → key):

- a local path (``str`` / ``Path``, ``C:\\data``, ``\\\\server\\share``) or a
  ``file://`` URI → ``LocalStore`` at the filesystem anchor (``/``,
  ``C:\\``), the absolute path below it. So every function on the pool
  (`geocloud.files`, `geocloud.cog`, `get_range_bytes`) reads local files
  the same way it reads buckets.
- ``s3://bucket/key`` (``s3a``), ``gs://bucket/key`` (``gcs``) →
  ``S3Store(bucket)`` / ``GCSStore(bucket)``, ``key``.
- ``az://account/container/key`` (``azure``),
  ``abfs[s]://container@account.dfs.core.windows.net/key`` and
  ``https://account.blob.core.windows.net/container/key`` →
  ``AzureStore(container_name=container, account_name=account)``, ``key``.
- ``http[s]://host/path[?query]`` → ``HTTPStore(origin[?query])``,
  ``path``.
- ``hf://[models/|datasets/|spaces/]org/repo[@revision]/path`` (Hugging
  Face Hub) → ``HTTPStore`` on ``$HF_ENDPOINT`` (default
  ``https://huggingface.co``, path prefix kept),
  ``[datasets/|spaces/]org/repo/resolve/<revision or main>/path``. The
  Hub token (``$HF_TOKEN``, else the one ``huggingface-cli login`` saved)
  is sent as a bearer token unless ``$HF_HUB_DISABLE_IMPLICIT_TOKEN`` is
  set; each token gets its own pooled client.

The query string of an ``http(s)`` URI (pre-signed S3 / GCS URLs, Azure
SAS tokens) lives in the store's base URL, because obstore
percent-encodes a ``?`` that appears in a request key; ``HTTPStore``
keeps its base URL's query on every request it makes. Each distinct
query therefore gets its own pooled client. An Azure ``https://`` URL
*with* a query is treated as a plain signed HTTP URL for the same
reason.

Adapted from the ``openEO-RuSTAC`` Rust pattern in
``crates/orbit-geo/src/async_download.rs:76-140``.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote, urlsplit
from urllib.request import url2pathname

from geocloud._src.redact import redact


if TYPE_CHECKING:
    from obstore.store import ObjectStore


def _r(location: object) -> str:
    """``repr`` of a URI with any signature or token masked."""
    return repr(redact(str(location)))


_S3_SCHEMES = frozenset({"s3", "s3a"})
_GCS_SCHEMES = frozenset({"gs", "gcs"})
_AZ_SCHEMES = frozenset({"az", "azure"})
_ABFS_SCHEMES = frozenset({"abfs", "abfss"})
_HTTP_SCHEMES = frozenset({"http", "https"})
_HF_SCHEMES = frozenset({"hf"})
_AZURE_HOST_SUFFIXES = (".blob.core.windows.net", ".dfs.core.windows.net")

SUPPORTED_SCHEMES: frozenset[str] = (
    _S3_SCHEMES
    | _GCS_SCHEMES
    | _AZ_SCHEMES
    | _ABFS_SCHEMES
    | _HTTP_SCHEMES
    | _HF_SCHEMES
)
"""Remote URI schemes the pool can build a client for.

Local paths and ``file://`` URIs are served too (see `local_path`); they
are not in this set, which names what counts as *remote*.
"""

#: A URI string, a local path string, or a ``Path``.
Location = str | os.PathLike[str]

_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*$")


def local_path(location: Location) -> Path | None:
    """The filesystem path ``location`` names; ``None`` for a remote URI.

    A ``Path``, a string without ``scheme://`` (``data/a.tif``,
    ``C:\\data\\a.tif``, ``\\\\server\\share\\a.tif``) and a ``file://``
    URI are local. A ``file://`` URI is percent-decoded
    (``file:///data/a%20b.tif`` → ``/data/a b.tif``), and a host other than
    ``localhost`` names a UNC share (``file://server/share/a.tif`` →
    ``//server/share/a.tif``). The path is returned as written (relative
    paths stay relative). Every other ``scheme://`` URI is remote.

    Args:
        location: A URI, a local path string, or a ``Path``.

    Returns:
        The ``Path``, or ``None`` when ``location`` is a remote URI.

    Examples:
        >>> local_path("file:///data/a%20b.tif").as_posix()
        '/data/a b.tif'
        >>> local_path("s3://bucket/a.tif") is None
        True
    """
    if isinstance(location, os.PathLike):
        return Path(location)
    text = str(location)
    head, sep, _ = text.partition("://")
    if not sep or _DRIVE.match(text) or not _SCHEME.match(head):
        return Path(text)
    if head.lower() != "file":
        return None
    parts = urlsplit(text)
    path = url2pathname(parts.path)
    if parts.netloc and parts.netloc.lower() != "localhost":
        path = f"//{parts.netloc}{path}"  # a UNC share; 3.14 refuses it above
    return Path(path)


def _absolute(path: Path) -> Path:
    """``path`` absolute, ``~`` expanded and ``..`` folded (a store key has none)."""
    return Path(os.path.abspath(path.expanduser()))


@dataclass(frozen=True)
class _Location:
    """A URI resolved into ``(backend, bucket, container/query, key)``.

    ``bucket`` is the S3 / GCS bucket, the Azure storage account, or the
    ``host[:port]`` of an HTTP origin. ``scope`` is the Azure container
    or the HTTP query string (``None`` otherwise).
    """

    backend: str  # "s3" | "gcs" | "azure" | "http" | "hf" | "local"
    scheme: str
    bucket: str
    scope: str | None
    key: str


def _azure_account_from_host(host: str, uri: str) -> str:
    account = host.split(".", 1)[0]
    if not account:
        raise ValueError(f"obstore client pool: no Azure account in {_r(uri)}.")
    return account


def _split_container(path: str, uri: str) -> tuple[str, str]:
    container, _, key = path.partition("/")
    if not container:
        raise ValueError(
            f"obstore client pool: no Azure container in {_r(uri)}; expected "
            "the container as the first path segment."
        )
    return container, key


#: Hub repo-type prefixes → the prefix of their ``resolve`` URL.
_HF_REPO_TYPES = {"models": "", "datasets": "datasets/", "spaces": "spaces/"}
#: Canonical prefixes whose download route the pool does not build.
_HF_UNSUPPORTED = frozenset({"kernels", "buckets"})
#: Singular spellings the HF URI grammar reserves (and forbids).
_HF_SINGULAR = frozenset({"model", "dataset", "space", "kernel", "bucket"})


def _locate_hf(uri: str) -> _Location:
    """``hf://`` → the Hub's ``resolve`` URL, served by an `HTTPStore`.

    The body after ``hf://`` is raw repository syntax, not a URL: a
    ``?`` or ``#`` belongs to the filename (obstore percent-encodes it
    in the request). An empty segment (``a//b``) is rejected rather
    than collapsed. The store's base URL is ``$HF_ENDPOINT`` with its
    path prefix (``http://host/hf`` stays ``/hf``), so the prefix is
    part of the pool key too.
    """
    parts = uri[uri.index("://") + 3 :].split("/")
    if "" in parts:
        raise ValueError(
            f"obstore client pool: {_r(uri)} has an empty path segment "
            "(`//`, or a leading / trailing `/`)."
        )
    if parts and parts[0] in _HF_SINGULAR:
        raise ValueError(
            f"obstore client pool: {_r(uri)} — `hf://{parts[0]}/` is not a repo "
            f"type; use the plural `{parts[0]}s/`."
        )
    if parts and parts[0] in _HF_UNSUPPORTED:
        raise ValueError(
            f"obstore client pool: {_r(uri)} — `hf://{parts[0]}/` URIs are not "
            "supported; use `models/`, `datasets/` or `spaces/`."
        )
    kind = _HF_REPO_TYPES[parts.pop(0)] if parts and parts[0] in _HF_REPO_TYPES else ""
    repo, at, revision = parts[1].partition("@") if len(parts) > 1 else ("", "", "")
    files = parts[2:]
    if at and not revision:
        raise ValueError(
            f"obstore client pool: {_r(uri)} has an empty revision after `@`; "
            "name the revision or drop the `@`."
        )
    # Special refs carry slashes: `@refs/pr/3/file`, `@refs/convert/parquet/…`.
    if revision == "refs" and len(files) >= 2 and files[0] in ("pr", "convert"):
        revision, files = f"refs/{files[0]}/{files[1]}", files[2:]
    if len(parts) < 2 or not files:
        raise ValueError(
            f"obstore client pool: {_r(uri)} must name `org/repo/path` (after an "
            "optional `models/`, `datasets/` or `spaces/`)."
        )
    org, rest = parts[0], "/".join(files)
    # Percent-encoded whole, like huggingface_hub's URL builder
    # (`refs/pr/3` → `refs%2Fpr%2F3`); an already-encoded ref is kept.
    revision = quote(unquote(revision or "main"), safe="")
    endpoint = urlsplit(os.environ.get("HF_ENDPOINT") or "https://huggingface.co")
    return _Location(
        "hf",
        endpoint.scheme or "https",
        endpoint.netloc + endpoint.path.rstrip("/"),
        None,
        f"{kind}{org}/{repo}/resolve/{revision}/{rest}",
    )


def _hf_token() -> str | None:
    """The Hub token ``huggingface_hub`` would send implicitly, or ``None``.

    ``$HF_TOKEN`` (or the legacy ``$HUGGING_FACE_HUB_TOKEN``), else the
    token file (``$HF_TOKEN_PATH``, else ``$HF_HOME/token``, else
    ``~/.cache/huggingface/token``; ``~`` and ``$VARS`` expanded); none
    when ``$HF_HUB_DISABLE_IMPLICIT_TOKEN`` is set.
    """
    if os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return None
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):  # the second is legacy
        if token := os.environ.get(name, "").strip():
            return token
    if path := os.environ.get("HF_TOKEN_PATH"):
        token_file = _expand(path)
    else:
        cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        home = os.environ.get("HF_HOME") or str(Path(_expand(cache)) / "huggingface")
        token_file = _expand(home) / "token"
    try:
        return token_file.read_text().strip() or None
    except OSError:
        return None


def _expand(path: str) -> Path:
    """``~`` and ``$VARS`` expanded, as huggingface_hub does for its paths."""
    return Path(os.path.expandvars(os.path.expanduser(path)))


def _locate(uri: Location) -> _Location:
    """Resolve ``uri`` to the backend, bucket / container and object key.

    A local path resolves to ``("local", anchor, key)``: the filesystem
    anchor (``/``, ``C:\\``) and the absolute path below it, ``/``-separated.
    """
    local = local_path(uri)
    if local is not None:
        path = _absolute(local)
        key = path.relative_to(path.anchor).as_posix()
        return _Location("local", "file", path.anchor, None, "" if key == "." else key)
    uri = str(uri)
    parsed = urlsplit(uri)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc
    path = parsed.path.lstrip("/")

    if scheme in _S3_SCHEMES:
        return _Location("s3", scheme, netloc, None, path)
    if scheme in _GCS_SCHEMES:
        return _Location("gcs", scheme, netloc, None, path)
    if scheme in _AZ_SCHEMES or scheme in _ABFS_SCHEMES:
        if "@" in netloc:
            # ``container@account.<dfs|blob>.core.windows.net/key``
            container, _, host = netloc.partition("@")
            if not container:
                raise ValueError(
                    f"obstore client pool: empty Azure container in {_r(uri)}."
                )
            return _Location(
                "azure", scheme, _azure_account_from_host(host, uri), container, path
            )
        if scheme in _ABFS_SCHEMES:
            raise ValueError(
                f"obstore client pool: {scheme}:// URIs must name the container "
                "and account as `container@account.dfs.core.windows.net`; got "
                f"{_r(uri)}."
            )
        # ``az://account/container/key``
        if not netloc:
            raise ValueError(f"obstore client pool: no Azure account in {_r(uri)}.")
        container, key = _split_container(path, uri)
        return _Location("azure", scheme, netloc, container, key)
    if scheme in _HF_SCHEMES:
        return _locate_hf(uri)
    if scheme in _HTTP_SCHEMES:
        host = (parsed.hostname or "").lower()
        if host.endswith(_AZURE_HOST_SUFFIXES) and not parsed.query:
            # ``https://account.blob.core.windows.net/container/key`` —
            # unsigned, so go through AzureStore and its credential chain.
            container, key = _split_container(path, uri)
            return _Location(
                "azure", scheme, _azure_account_from_host(host, uri), container, key
            )
        return _Location("http", scheme, netloc, parsed.query or None, path)
    raise ValueError(
        f"obstore client pool: unsupported scheme {scheme!r} for URI {_r(uri)}. "
        f"Supported: {', '.join(sorted(SUPPORTED_SCHEMES))}, or a local path."
    )


def _freeze(value: Any) -> Hashable:
    """Return a hashable, order-independent stand-in for ``value``."""
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, list | tuple | set | frozenset):
        items = [_freeze(v) for v in value]
        if isinstance(value, set | frozenset):
            items.sort(key=repr)
        return tuple(items)
    try:
        hash(value)
    except TypeError:
        # Unhashable custom object (e.g. a credential provider): pool by
        # identity — a different provider object is a different client.
        return ("<id>", id(value))
    return value


# Environment variables a backend reads for its endpoint. obstore takes
# the S3 endpoint from ``AWS_ENDPOINT`` as well as ``AWS_ENDPOINT_URL``;
# keying on all of them keeps two endpoints from sharing one client.
_ENDPOINT_VARS: dict[str, tuple[str, ...]] = {
    "s3": (
        "AWS_ENDPOINT",
        "AWS_ENDPOINT_URL",
        "AWS_ENDPOINT_URL_S3",
        "AWS_S3_ENDPOINT",
    ),
    "gcs": ("GOOGLE_SERVICE_ENDPOINT",),
    "azure": ("AZURE_STORAGE_ENDPOINT", "AZURE_ENDPOINT"),
}


def _env_region_endpoint(
    backend: str,
) -> tuple[str | None, str | None, str | None]:
    """Region, endpoint and profile the backend picks up from the environment.

    The endpoint is every set endpoint variable, joined (``None`` when
    none is set), so changing any of them changes the pool key.
    """
    endpoints = [
        f"{name}={value}"
        for name in _ENDPOINT_VARS.get(backend, ())
        if (value := os.environ.get(name))
    ]
    endpoint = ";".join(endpoints) or None
    if backend == "s3":
        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        return region, endpoint, os.environ.get("AWS_PROFILE")
    if backend == "hf" and (token := _hf_token()) is not None:
        # A fingerprint, not the token: pool keys show up in reprs and logs.
        return None, endpoint, "token:" + hashlib.sha256(token.encode()).hexdigest()
    return None, endpoint, None


_PoolKey = tuple[
    str, str, str | None, str | None, str | None, str | None, Hashable, str | None
]


def _pool_key(
    uri: Location, storage_options: Mapping[str, Any] | None = None
) -> _PoolKey:
    """Return ``(backend, bucket, scope, region, endpoint, profile, options, scheme)``.

    ``scope`` is the Azure container (two containers of one account are
    two clients) or the HTTP query string (each signed URL is its own
    client). Region, endpoint and (S3) profile come from the
    environment, so a process talking to two regions or two
    S3-compatible endpoints of one bucket name gets two entries. The frozen
    ``storage_options`` are part of the key: asking for the same bucket
    with different options returns a different client instead of
    silently reusing the first one's configuration. ``scheme`` is the
    transport (``http`` / ``https``) of HTTP and Hugging Face stores, so
    the two never share a client; ``None`` for the bucket stores.
    """
    loc = _locate(uri)
    region, endpoint, profile = _env_region_endpoint(loc.backend)
    return (
        loc.backend,
        loc.bucket,
        loc.scope,
        region,
        endpoint,
        profile,
        _freeze(dict(storage_options or {})),
        loc.scheme if loc.backend in ("http", "hf") else None,
    )


def _azure_options(loc: _Location, options: dict[str, Any]) -> dict[str, Any]:
    """Merge the URI's account / container into ``options``; reject conflicts."""
    if "prefix" in options:
        raise ValueError(
            "obstore client pool: `prefix` is not allowed in storage_options — "
            "pooled stores are shared across objects and must be prefix-free."
        )
    for name, value in (("account_name", loc.bucket), ("container_name", loc.scope)):
        given = options.pop(name, None)
        if given is not None and given != value:
            raise ValueError(
                f"obstore client pool: storage_options[{name!r}]={given!r} "
                f"conflicts with {value!r} from the URI."
            )
    return options


def _build_store(
    uri: Location, storage_options: Mapping[str, Any] | None
) -> ObjectStore:
    """Construct a fresh, prefix-free ``ObjectStore`` for ``uri``."""
    from obstore.store import AzureStore, GCSStore, HTTPStore, LocalStore, S3Store

    loc = _locate(uri)

    options = dict(storage_options or {})
    if loc.backend == "local":
        return LocalStore(loc.bucket, **options)
    if loc.backend == "s3":
        return S3Store(loc.bucket, **options)
    if loc.backend == "gcs":
        return GCSStore(loc.bucket, **options)
    if loc.backend == "azure":
        # Built explicitly: ``AzureStore.from_url("az://acct/cont/key")``
        # takes the netloc as the *container* and the whole path as the
        # store prefix, which is wrong for this URI convention.
        options = _azure_options(loc, options)
        return AzureStore(container_name=loc.scope, account_name=loc.bucket, **options)
    base = f"{loc.scheme}://{loc.bucket}"
    if loc.scope is not None:
        base = f"{base}/?{loc.scope}"
    if loc.backend == "hf" and (token := _hf_token()) is not None:
        client = dict(options.pop("client_options", None) or {})
        headers = dict(client.get("default_headers") or {})
        headers.setdefault("Authorization", f"Bearer {token}")
        options["client_options"] = {**client, "default_headers": headers}
    return HTTPStore.from_url(base, **options)


def object_key(uri: Location) -> str:
    """Return the key to request from ``get_obstore(uri)`` for ``uri``.

    The path inside the bucket / container, without a leading ``/``; for a
    local path, the absolute path below its filesystem anchor.
    For Azure the container is bound into the pooled store, so it is
    not part of the key (``az://acct/cont/a/b.tif`` → ``a/b.tif``). For
    ``http(s)`` the query string is carried by the pooled store, not the
    key.

    Raises:
        ValueError: unsupported scheme or malformed Azure URI.
    """
    return _locate(uri).key


_MountKey = tuple[str, str, str | None, str | None]


def _mount_key(uri: Location) -> _MountKey:
    """``(backend, bucket, scope, scheme)`` of the root ``uri`` lives under."""
    loc = _locate(uri)
    if loc.backend in ("http", "hf"):
        # An origin, whatever query (signature) a URL under it carries.
        return (loc.backend, loc.bucket, None, loc.scheme)
    return (loc.backend, loc.bucket, loc.scope, None)


# Stores the caller built and mounted; consulted before the pool and never
# evicted, cleared or rebuilt by it.
_MOUNTS: dict[_MountKey, Any] = {}


def mount(uri: Location, store: ObjectStore) -> None:
    """Serve every URI under the root ``uri`` from ``store``.

    `get_obstore` (and so `get_range_bytes`, `geocloud.files` and every
    package on the pool) returns ``store`` for any URI in the same bucket,
    Azure container or HTTP origin, whatever ``storage_options`` it is
    given. Use it for a ``MemoryStore`` / ``LocalStore`` stand-in in tests,
    or a store whose configuration the pool cannot express. ``store``
    must be laid out like the pooled one: rooted at the bucket /
    container, without a prefix. `clear_obstore_pool` leaves mounts in
    place, including in a forked child (where the pool is emptied because
    network clients are not fork-safe): mount network stores after
    forking. `unmount` removes one.

    Args:
        uri: The root to mount, with no object key: ``s3://bucket``,
            ``az://account/container``, ``https://host``.
        store: Any obstore ``ObjectStore``.

    Raises:
        ValueError: ``uri`` names an object rather than a root, or is
            not a supported URI.

    Examples:
        >>> from obstore.store import MemoryStore
        >>> mount("s3://test-bucket", MemoryStore())
        >>> type(get_obstore("s3://test-bucket/a/b.tif")).__name__
        'MemoryStore'
        >>> unmount("s3://test-bucket")
    """
    loc = _locate(uri)
    if loc.key:
        raise ValueError(
            f"mount: {_r(uri)} names an object ({loc.key!r}); mount the bucket, "
            "container or host it lives under."
        )
    with _POOL_LOCK:
        _MOUNTS[_mount_key(uri)] = store


def unmount(uri: Location) -> None:
    """Remove the store `mount` put at ``uri``'s root (no-op if none)."""
    with _POOL_LOCK:
        _MOUNTS.pop(_mount_key(uri), None)


# ``OrderedDict`` so LRU eviction needs no second structure — long-lived
# notebook sessions would otherwise leak one client per bucket they touch.
_POOL: OrderedDict[_PoolKey, Any] = OrderedDict()
_POOL_MAXSIZE = 64
_POOL_LOCK = threading.Lock()


def get_obstore(
    uri: Location,
    *,
    storage_options: Mapping[str, Any] | None = None,
) -> ObjectStore:
    """Return the pooled ``ObjectStore`` for ``uri``.

    The first call for a pool key builds the client; later calls with
    the same key return the same instance, so HTTP/2 connection pooling
    and TLS sessions survive across files. Request objects from it with
    `object_key`. A store `mount`-ed at the URI's root wins over the pool.

    Credentials registered for the URI's root with
    `geocloud.credentials.set_credentials` (or the credentials file) are merged
    under ``storage_options``: an option passed here wins over the
    registered one.

    Args:
        uri: A cloud URI or a local path (see the module docstring for the
            forms).
        storage_options: Keyword arguments for the obstore store
            constructor (``client_options``, ``retry_config``,
            credentials, ...), over the registered ones. They are part of
            the pool key, so
            different options give a different client. ``prefix`` is
            rejected, and Azure ``account_name`` / ``container_name``
            must agree with the URI.

    Raises:
        ValueError: unsupported scheme, malformed URI, or conflicting
            ``storage_options``.
    """
    from geocloud._src.credentials import registered_options

    registered = registered_options(uri)
    if registered:
        given = dict(storage_options or {})
        merged = {**registered, **given}
        # One level deeper for the HTTP client settings, so a call's
        # `timeout` keeps the registered `default_headers` (and vice versa).
        if isinstance(registered.get("client_options"), Mapping) and isinstance(
            given.get("client_options"), Mapping
        ):
            merged["client_options"] = {
                **registered["client_options"],
                **given["client_options"],
            }
        storage_options = merged
    key = _pool_key(uri, storage_options)
    with _POOL_LOCK:
        mounted = _MOUNTS.get(_mount_key(uri))
        if mounted is not None:
            return mounted
        existing = _POOL.get(key)
        if existing is not None:
            _POOL.move_to_end(key)
            return existing
        store = _build_store(uri, storage_options)
        _POOL[key] = store
        while len(_POOL) > _POOL_MAXSIZE:
            _POOL.popitem(last=False)
        return store


async def get_range_bytes(
    uri: Location,
    start: int,
    length: int,
    *,
    storage_options: Mapping[str, Any] | None = None,
    store: ObjectStore | None = None,
) -> bytes:
    """Fetch ``length`` bytes starting at ``start`` from ``uri``.

    Args:
        uri: Cloud URI or local path of the object.
        start: Byte offset of the read.
        length: Number of bytes.
        storage_options: Forwarded to `get_obstore`.
        store: A pre-built store to use instead of the pool (tests with
            ``LocalStore`` / ``MemoryStore``, or credential setups the
            pool key cannot express). It must be laid out like the pooled
            store: rooted at the bucket / container, without a prefix.

    Returns:
        The requested bytes.
    """
    if store is None:
        store = get_obstore(uri, storage_options=storage_options)
    from geocloud._src.retry import awith_bucket_retry

    key = object_key(uri)
    blob = await awith_bucket_retry(
        lambda: store.get_range_async(key, start=start, length=length)
    )
    return bytes(blob)


def clear_obstore_pool() -> None:
    """Drop every pooled client (stores put there by `mount` stay).

    Use after rotating credentials in a long-running process. Runs
    automatically in a forked child (reqwest connection pools are not
    fork-safe).
    """
    with _POOL_LOCK:
        _POOL.clear()


def set_obstore_pool_maxsize(maxsize: int) -> None:
    """Set the pool's LRU cap (default 64), evicting the oldest entries.

    Raises:
        ValueError: ``maxsize < 1``.
    """
    global _POOL_MAXSIZE
    if maxsize < 1:
        raise ValueError(f"maxsize must be >= 1, got {maxsize}")
    with _POOL_LOCK:
        _POOL_MAXSIZE = maxsize
        while len(_POOL) > _POOL_MAXSIZE:
            _POOL.popitem(last=False)


def _clear_after_fork() -> None:
    clear_obstore_pool()


# ``os.register_at_fork`` is POSIX-only; Windows (no fork) skips it.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_clear_after_fork)
