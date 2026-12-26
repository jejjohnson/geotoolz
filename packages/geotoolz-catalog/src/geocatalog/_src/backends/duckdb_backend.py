"""`DuckDBGeoCatalog` — SQL-backed catalog over GeoParquet.

The DuckDB backend swaps `InMemoryGeoCatalog`'s in-RAM `GeoDataFrame`
for a lazy SQL relation on top of a GeoParquet artifact (a single file,
a directory of shards, or a DuckDB-readable URI). The `GeoCatalog`
Protocol surface (``query`` / ``intersect`` / ``union`` /
``iter_slices``) is the same — loaders, `CatalogDomain` and
`geocatalog.patch.field_for` work against either backend without
branching.

Why DuckDB:

- **Predicate pushdown** via GeoParquet 1.1 bbox covering struct — a
  small-AOI query on a 10⁶-row catalog reads ~10⁵ rows of bbox metadata,
  not 10⁶ WKB geometries.
- **Parallel spatial joins** via the `spatial` extension's R-tree probe,
  beating `gpd.overlay` by 2-3 orders of magnitude at scale.
- **Portable artifact** — the catalog *is* the GeoParquet file; share,
  version, hash, sign.
- **Remote extensions** transparently read S3 / GCS / Azure / HuggingFace.
"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import cache, cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from weakref import WeakKeyDictionary

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely
import shapely.geometry
from loguru import logger as log


if TYPE_CHECKING:
    import duckdb as duckdb_mod

from geocatalog._src._deprecation import deprecated_alias, renamed_kwargs
from geocatalog._src._extras import missing_extra
from geocatalog._src._schema import (
    LEGACY_UNVERSIONED,
    CatalogKind,
    check_kind,
    check_schema_versions,
    coerce_state_columns,
    crs_config_string,
)
from geocatalog._src._stac_item import reproject_geometry
from geocatalog._src.backends.memory import (
    InMemoryGeoCatalog,
    _coerce_interval,
    _footprint_slices,
    _query_envelopes,
)
from geocatalog._src.base import (
    INTERNAL_COLUMNS,
    RESERVED_COLUMNS,
    CatalogClosedError,
    CatalogMetadataError,
    CatalogRow,
)
from geocatalog._src.geoslice import GeoSlice
from geocatalog._src.utils.retry import retry_transient_io
from geocatalog._src.utils.timeutil import naive_utc_datetimes, to_naive_utc
from geocatalog._src.utils.uri import DUCKDB_EXTENSIONS, parse_uri


# DuckDB is the optional dep for this backend. The lazy facade loader
# (`geocatalog._src._lazy`) raises a friendly ImportError if the
# `[duckdb]` extra is missing, so we don't need to repeat that message in
# every public function.
try:
    import duckdb
except ImportError:  # pragma: no cover - exercised via the [duckdb] extra
    duckdb = None  # type: ignore[assignment]


def _require_duckdb() -> Any:
    """Return the `duckdb` module or raise a friendly ImportError."""
    if duckdb is None:
        raise missing_extra("`DuckDBGeoCatalog`", "duckdb")
    return duckdb


@cache
def _closed_error() -> type[CatalogClosedError]:
    """`CatalogClosedError` that is also a ``duckdb.ConnectionException``.

    Built on first use so the module imports without ``duckdb``; the
    second base keeps ``except duckdb.ConnectionException`` (what the
    backend raised before `CatalogClosedError`) working.
    """
    dd = _require_duckdb()
    return type(
        _CLOSED_ERROR_NAME,
        (CatalogClosedError, dd.ConnectionException),
        {"__module__": __name__, "__qualname__": _CLOSED_ERROR_NAME},
    )


# Importable under its own name, so the error pickles across process
# boundaries (pickle stores classes by module + qualified name).
_CLOSED_ERROR_NAME = "DuckDBCatalogClosedError"


def __getattr__(name: str) -> Any:
    if name == _CLOSED_ERROR_NAME:
        return _closed_error()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _ensure_spatial(con: duckdb_mod.DuckDBPyConnection) -> bool:
    """Install + load the `spatial` extension on a connection.

    Idempotent — DuckDB no-ops on a second LOAD. If the extension cannot
    be installed (for example in an offline environment), opening a
    catalog still succeeds for non-spatial operations such as ``len()``
    and partition-column filters; later spatial SQL calls will raise the
    DuckDB error that names the missing extension.

    Returns:
        Whether the extension is loaded. `open_catalog(engine="auto")`
        falls back to the in-memory engine when it is not.
    """
    dd = _require_duckdb()
    try:
        con.execute("LOAD spatial")
    except dd.Error:
        try:
            con.execute("INSTALL spatial")
            con.execute("LOAD spatial")
        except dd.Error as exc:
            log.warning(
                "DuckDB spatial extension is unavailable; spatial SQL operations "
                "will fail until the extension can be installed and loaded "
                "(check network access and extension-directory permissions): {}",
                exc,
            )
            return False
    return True


# One re-entrant lock per DuckDB connection, shared by every catalog on
# it (owner, derivations, `from_memory` wrappers). A DuckDBPyConnection
# is not thread-safe, and starting any query on it closes a result that
# is still streaming, so every execution holds the connection's lock.
# Weak keys: a closed, dropped connection frees its lock.
_CON_LOCKS: WeakKeyDictionary[Any, threading.RLock] = WeakKeyDictionary()
_CON_LOCKS_GUARD = threading.Lock()
# Older DuckDB releases (the dependency floor is 1.1) have connections that
# can't be weakly referenced. Those share one process-wide lock: coarser,
# but safe, since no code path ever holds two connections' locks.
_FALLBACK_CON_LOCK = threading.RLock()


def _con_lock(con: Any) -> threading.RLock:
    """Return the lock serialising all work on ``con``."""
    with _CON_LOCKS_GUARD:
        try:
            lock = _CON_LOCKS.get(con)
            if lock is None:
                lock = _CON_LOCKS[con] = threading.RLock()
        except TypeError:
            return _FALLBACK_CON_LOCK
        return lock


def _scheme(source: str | Path) -> str | None:
    """Return the lowercase URI scheme for ``source``, or ``None`` for paths.

    Delegates to `parse_uri`: only ``<scheme>://`` strings are URIs, so
    shell-style ``s3:catalog.parquet`` and Windows ``C:/...`` are local
    paths and never trigger remote-extension installs.

    Examples:
        >>> _scheme("s3://bucket/cat.parquet")
        's3'
        >>> _scheme("s3:catalog.parquet")
        None
        >>> _scheme(Path("cat.parquet"))
        None
        >>> _scheme("C:/data/cat.parquet")
        None
    """
    return parse_uri(source).scheme or None


class DuckDBGeoCatalog:
    """Lazy, SQL-backed catalog over a GeoParquet artifact.

    Holds a DuckDB *relation* — a query plan, not materialised rows.
    `query` / `intersect` / `union` return new relations; nothing
    executes until ``iter_rows`` / ``materialize`` / ``gdf`` is touched.

    The class implements the same `GeoCatalog` Protocol as
    `InMemoryGeoCatalog`. Loaders that take ``catalog.gdf`` work but
    materialise the relation on access — explicit callers should prefer
    ``iter_rows`` for streaming.

    Connection ownership is explicit: catalogs returned by `open` own
    their DuckDB connection and close it from `close` or context-manager
    exit. Catalogs derived from `query` / `intersect` / `union` share
    their parent's connection and ``close()`` is a no-op for them. Even
    a no-filter `query` returns a non-owning wrapper so calling ``close``
    on the result cannot close the parent catalog.

    Derived catalogs additionally hold a strong reference back to the
    originating *owning* catalog via ``_owner``. This keeps the fluent
    chain ``DuckDBGeoCatalog.open(path).query(...)`` safe: the
    transitively-referenced owner stays alive (and its connection
    open) as long as any derived catalog in the chain is reachable.
    When a derived catalog is used as a context manager
    (``with cat.query(...) as out:``), its ``__exit__`` closes the
    owning catalog so the underlying connection is released on block
    exit. Calling ``close()`` directly on a derived catalog remains a
    no-op — only ``__exit__`` (or closing the owner directly) tears
    down the shared connection.

    Args:
        relation: A DuckDB relation whose columns include ``filepath``,
            ``geometry`` (WKB BLOB or GEOMETRY), ``start_time``,
            ``end_time``, optionally a ``bbox`` covering struct (GeoParquet
            1.1), plus any per-backend extras.
        con: The connection that owns ``relation``. Must outlive the
            catalog.
        crs: CRS of the ``geometry`` column. The catalog stores it once
            (canonical-CRS convention) — per-row CRS is not supported by
            this backend.
        kind: ``"raster"`` / ``"xarray"`` / ``"vector"``; drives
            loader dispatch.
        _owns_con: Whether this catalog is responsible for closing
            ``con``.

    Attributes:
        relation: The underlying DuckDB relation; escape hatch for SQL
            power users.
        con: The associated connection. Set to ``None`` after an owning
            catalog is closed.
        crs: ``pyproj.CRS`` for ``geometry``.
        kind: The kind of data indexed (loader dispatch tag).
    """

    backend = deprecated_alias("kind")

    @renamed_kwargs(backend="kind")
    def __init__(
        self,
        relation: duckdb_mod.DuckDBPyRelation,
        *,
        con: duckdb_mod.DuckDBPyConnection,
        crs: Any,
        kind: CatalogKind,
        _owns_con: bool = False,
    ) -> None:
        _require_duckdb()
        check_kind(kind, "DuckDBGeoCatalog")
        self.relation = relation
        self.con: duckdb_mod.DuckDBPyConnection | None = con
        self.crs = pyproj.CRS.from_user_input(crs)
        self.kind = kind
        self._owns_con = _owns_con
        self._lock = _con_lock(con)
        # True when every row carries a trustworthy GeoParquet 1.1 `bbox`
        # covering struct (a relation read by `open`, and filters of it).
        # `query` then adds bbox predicates the Parquet scan can prune
        # row groups with. Set by `open`; kept by `query` / `sql`; never
        # set for joins / unions, whose rows may lack a bbox.
        self._bbox_covering = False
        # False when `open` could not load DuckDB's spatial extension; spatial
        # queries will fail. `open_catalog(engine="auto")` checks it.
        self._spatial_available = True
        # Strong ref back to the *owning* catalog when this instance is a
        # derivation (`query` / `intersect` / `union` / `sql`). Keeps the
        # owner — and therefore the underlying DuckDB connection — alive
        # for the lifetime of any derived catalog in the chain, so the
        # fluent pattern `DuckDBGeoCatalog.open(p).query(...)` doesn't
        # drop the only reference to the owner mid-expression and leak
        # the connection in long-lived processes.
        self._owner: DuckDBGeoCatalog | None = None
        # Where `open` read the rows; `append` writes there. Derivations have
        # none, since their rows are not an archive's.
        self._source: str | Path | None = None

    def _require_open_con(self) -> duckdb_mod.DuckDBPyConnection:
        # Derived catalogs share the owner's connection — if the owner
        # was closed, our `self.con` still points at the (now-closed)
        # DuckDBPyConnection object, so check the owner first.
        con = self.con
        if con is None or (self._owner is not None and self._owner.con is None):
            raise _closed_error()(
                "DuckDBGeoCatalog connection has already been closed. Open a new "
                "catalog, or keep the parent catalog open when using derived catalogs."
            )
        return con

    @contextmanager
    def _locked(self) -> Iterator[duckdb_mod.DuckDBPyConnection]:
        """Hold the connection's lock and yield the open connection."""
        with self._lock:
            yield self._require_open_con()

    def _derive(
        self,
        relation: duckdb_mod.DuckDBPyRelation,
        *,
        keeps_rows: bool = False,
    ) -> DuckDBGeoCatalog:
        """Wrap ``relation`` as a catalog sharing this one's connection.

        ``keeps_rows`` marks a pure row filter of ``self.relation``, which
        may inherit the bbox-covering guarantee.
        """
        derived = DuckDBGeoCatalog(
            relation,
            con=self._require_open_con(),
            crs=self.crs,
            kind=self.kind,
        )
        derived._bbox_covering = keeps_rows and self._bbox_covering
        # Anchor the derivation chain at the originating owning catalog.
        # If `self` owns its connection, `self` is the owner; otherwise
        # `self` itself is a derivation and we inherit its owner. This
        # gives every derived instance a direct strong ref to the root
        # owner — `A.query().intersect()` keeps `A` reachable until the
        # outermost derived catalog is dropped.
        derived._owner = self if self._owns_con else self._owner
        return derived

    def close(self) -> None:
        """Close this catalog's DuckDB connection if it owns it.

        No-op for derived catalogs (from `query` / `intersect` / `union`
        / `sql`) — they share the owner's connection and closing them
        would invalidate sibling derivations. Use the *owning* catalog's
        ``close``, or a context manager on the owning instance, to tear
        down the connection. A derived catalog used as a context
        manager closes its owner on ``__exit__``.
        """
        with self._lock:
            if self._owns_con and self.con is not None:
                self.con.close()
                self.con = None

    def __enter__(self) -> DuckDBGeoCatalog:
        self._require_open_con()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> None:
        # On exit, close the owner if we have one — that's the fluent
        # `with DuckDBGeoCatalog.open(p).query(...) as cat:` pattern,
        # where the only handle the caller has is `cat` (a derivation),
        # and the underlying connection would otherwise leak. For an
        # owning catalog `_owner is None`, so we fall back to closing
        # ourselves. Direct `close()` calls on a derivation remain a
        # no-op so sibling derivations on the same owner stay valid.
        if self._owner is not None:
            self._owner.close()
        else:
            self.close()

    # ── factories ────────────────────────────────────────────────────────

    @classmethod
    @renamed_kwargs(backend="kind")
    def open(
        cls,
        source: str | Path,
        *,
        kind: CatalogKind | None = None,
        crs: Any | None = None,
        retries: int = 3,
        storage_options: dict[str, Any] | None = None,
        strict: bool = False,
    ) -> DuckDBGeoCatalog:
        """Open a GeoParquet file (or directory of shards) lazily.

        Reads the source via DuckDB's `read_parquet`; the relation
        carries the schema but no rows are materialised until queried.
        Local paths are supported directly. URI sources with ``s3://``
        (``s3a://``, ``s3n://``), ``gs://``, ``gcs://``, ``http://``,
        ``https://``, ``r2://`` or ``hf://`` auto-load DuckDB's `httpfs`
        extension; ``az://``, ``azure://`` and ``abfss://`` auto-load
        DuckDB's `azure` extension.

        CRS is recovered from the GeoParquet column metadata (PROJJSON)
        for **local files only** — the metadata reader uses
        `pyarrow.parquet.read_metadata` over a local `Path`. For URI
        sources (``s3://``, ``https://``, ``hf://``, …) the auto-detect
        cannot reach the remote object and silently falls back to the
        ``EPSG:4326`` default; a `UserWarning` is emitted in that case.
        Pass ``crs=`` explicitly for remote sources to avoid the
        fallback. (Remote GeoParquet CRS introspection would need an
        fsspec/pyarrow filesystem hookup and is tracked separately.)

        The kind is recovered from the reserved ``_backend``
        column written by `to_geoparquet`; ad-hoc parquet files lacking
        it default to ``"raster"`` unless overridden.

        Args:
            source: Path or URI. A directory or glob (``shards/*.parquet``)
                is read as one virtual table.
            kind: Kind override (loader dispatch). ``None`` reads the
                ``_backend`` column, falling back to ``"raster"``.
            crs: CRS override. ``None`` reads the GeoParquet PROJJSON
                metadata for local files; falls back to ``EPSG:4326`` if
                neither is present (noisy default rather than silent
                coercion). For URI sources, ``None`` always falls back
                to the default — pass ``crs=`` explicitly.
            retries: Number of retries for transient remote I/O failures.
                ``0`` disables retry/backoff.
            storage_options: Not supported by this backend — DuckDB reads
                URIs natively via its `httpfs` / `azure` extensions and
                does not accept an fsspec-style credential mapping. Pass
                ``None``; configure DuckDB secrets (or pre-set env vars)
                before calling `open`. Use ``engine='memory'`` if you need
                fsspec-backed reads.
            strict: If ``True``, raise `CatalogMetadataError` instead of
                falling back when the ``_backend`` column is missing /
                unreadable (and ``kind=`` was not passed) or the
                GeoParquet ``geo`` metadata is unreadable (and ``crs=``
                was not passed). Remote URIs cannot be introspected at
                all, so ``strict=True`` requires an explicit ``crs=``
                for them. Explicit ``kind=`` / ``crs=`` overrides
                bypass the corresponding check.

        Returns:
            A `DuckDBGeoCatalog` over the relation.
        """
        if storage_options is not None:
            raise ValueError(
                "DuckDBGeoCatalog does not support storage_options. Use "
                "open_catalog(source, engine='memory', storage_options=...) "
                "for fsspec-backed reads (loads the full catalog into memory), "
                "or configure DuckDB credentials directly."
            )
        if kind is not None:  # fail before a connection exists
            check_kind(kind, "DuckDBGeoCatalog")
        dd = _require_duckdb()
        con = dd.connect()
        try:
            spatial_ok = _ensure_spatial(con)
            source_str = _read_parquet_source(source)
            partitioned = _is_partitioned_source(source)
            scheme = _scheme(source)
            extension = DUCKDB_EXTENSIONS.get(scheme or "")
            if extension is not None:
                con.execute(f"INSTALL {extension}")
                con.execute(f"LOAD {extension}")
            if crs is None:
                if scheme is not None and strict:
                    raise CatalogMetadataError(
                        f"cannot auto-detect CRS from remote URI {source_str}: "
                        "GeoParquet metadata introspection only works for "
                        "local files. Pass crs= explicitly when strict=True."
                    )
                if scheme is not None:
                    warnings.warn(
                        f"DuckDBGeoCatalog.open({source_str!r}): cannot auto-detect "
                        "CRS from a remote URI; falling back to EPSG:4326. Pass "
                        "`crs=` explicitly for remote sources to avoid silent "
                        "default coercion.",
                        UserWarning,
                        stacklevel=2,
                    )
                crs = retry_transient_io(
                    _read_geoparquet_crs,
                    source,
                    default="EPSG:4326",
                    strict=strict,
                    retries=retries,
                )
            if kind is None:
                kind = retry_transient_io(
                    _read_backend_tag,
                    con,
                    source_str,
                    default="raster",
                    partitioned=partitioned,
                    strict=strict,
                    retries=retries,
                )
            retry_transient_io(
                _check_schema_version,
                con,
                source_str,
                partitioned=partitioned,
                retries=retries,
            )
            # `con.read_parquet` builds a lazy scan: nothing is read until a
            # query executes, and filters are pushed into the Parquet scan.
            # (`con.sql(..., params=...)` executes immediately and returns a
            # materialised relation — the whole artifact, remote included,
            # was pulled at open; #221.) The path is passed as a value, not
            # interpolated, so apostrophes and hostile input are safe.
            # `hive_partitioning` is conditional: enabling it on a single
            # file under a `key=value` directory would inject a synthetic
            # partition column into the schema.
            # `union_by_name` types each column over all the shards: from the
            # first alone, one that is all null there cannot hold the others'
            # values (#1048). It reads every footer, as the version check did.
            relation = retry_transient_io(
                con.read_parquet,
                source_str,
                hive_partitioning=partitioned,
                union_by_name=partitioned,
                retries=retries,
            )
            # Inside the cleanup block: a stored `_backend` the constructor
            # rejects must not leak the connection either.
            catalog = cls(relation, con=con, crs=crs, kind=kind, _owns_con=True)
            catalog._bbox_covering = _has_bbox_covering(relation)
            catalog._spatial_available = spatial_ok
            catalog._source = source
        except BaseException:
            # Setup failed (bad extension load, schema mismatch, IO error,
            # invalid kind); don't leak the freshly opened connection.
            con.close()
            raise
        return catalog

    @classmethod
    def from_memory(
        cls,
        catalog: InMemoryGeoCatalog,
        *,
        con: duckdb_mod.DuckDBPyConnection | None = None,
    ) -> DuckDBGeoCatalog:
        """Register an `InMemoryGeoCatalog` as a DuckDB relation.

        Useful for upgrading a small in-RAM catalog into the SQL surface
        (e.g. to spatial-join two in-memory catalogs in parallel) without
        going through a Parquet round-trip.

        Args:
            catalog: The in-memory catalog to wrap.
            con: Optional DuckDB connection to register into. A fresh
                in-memory connection is created if omitted; ownership
                of an externally supplied connection stays with the
                caller (close is a no-op for it).

        Returns:
            A `DuckDBGeoCatalog` over the same rows. The relation scans a
            WKB-encoded copy of the gdf, so later changes to the gdf are
            not seen.
        """
        dd = _require_duckdb()
        owns_con = con is None
        if con is None:
            con = dd.connect()
        try:
            df = _gdf_to_arrow_df(catalog.gdf)
            # Every statement on ``con`` — including the extension LOAD —
            # holds its lock: ``con`` may be shared with a catalog that is
            # executing in another thread (#224).
            with _con_lock(con):
                _ensure_spatial(con)
                # `from_df` scans the DataFrame object directly: no named
                # view or registration, so nothing another call can
                # overwrite (named views keyed on `id()` were rebound when
                # CPython reused an id; #222).
                relation = con.from_df(df).project(
                    "* EXCLUDE (geometry), ST_GeomFromWKB(geometry) AS geometry"
                )
        except BaseException:
            if owns_con:
                con.close()
            raise
        return cls(
            relation,
            con=con,
            crs=catalog.gdf.crs,
            kind=catalog.kind,
            _owns_con=owns_con,
        )

    # ── lazy ↔ eager bridges ─────────────────────────────────────────────

    @cached_property
    def gdf(self) -> gpd.GeoDataFrame:
        """Materialise the relation as a `gpd.GeoDataFrame`.

        Cached — the first access executes the query; subsequent
        accesses are O(1). This is the eager bridge that lets loaders
        written against the in-memory backend work unchanged. For
        streaming/scale callers, prefer `iter_rows`.
        """
        return self.materialize().gdf

    def materialize(self) -> InMemoryGeoCatalog:
        """Execute the relation and wrap the result as an `InMemoryGeoCatalog`.

        Decodes WKB to shapely geometries and rebuilds the
        ``IntervalIndex`` from ``start_time`` / ``end_time``. Useful for
        moving the result into operations that need the full pandas /
        geopandas surface (custom merges, plotting, debugging) but
        defeats the lazy story — call after a selective ``query``.

        Returns:
            An `InMemoryGeoCatalog` over the materialised rows, same
            CRS, same kind.
        """
        with self._locked():
            df = self.relation.df()
        return _df_to_inmemory(df, crs=self.crs, kind=self.kind)

    # ── Protocol surface ─────────────────────────────────────────────────

    def query(
        self,
        slice_: GeoSlice | None = None,
        *,
        bounds: tuple[float, float, float, float] | None = None,
        crs: Any | None = None,
        time: tuple[Any, Any] | pd.Interval | None = None,
    ) -> DuckDBGeoCatalog:
        """SQL spatial + temporal filter — lazy, returns a new relation.

        Builds a ``WHERE`` clause that DuckDB can push down to the
        Parquet reader (bbox-column predicates skip whole row-groups).
        Mirrors `InMemoryGeoCatalog.query`; AOI bounds in a different
        CRS are reprojected internally before being interpolated into
        the SQL.

        Args:
            slice_: A `GeoSlice` whose bbox + interval drive the filter.
                Mutually exclusive with the keyword args.
            bounds: ``(xmin, ymin, xmax, ymax)`` in ``crs`` units.
            crs: CRS of ``bounds``; defaults to the catalog CRS.
            time: Either a ``(start, end)`` pair (`pd.Timestamp`-like)
                or a `pd.Interval`. ``None`` skips the temporal filter.

        Returns:
            A new `DuckDBGeoCatalog` over the filtered relation. May be
            empty; ``len()`` triggers a count query.

        Raises:
            TypeError: If both ``slice_`` and any of (``bounds``,
                ``time``) are passed.
        """
        self._require_open_con()
        if slice_ is not None and (
            bounds is not None or time is not None or crs is not None
        ):
            raise TypeError(
                "query: pass either slice_ or (bounds + crs + time), not both; "
                "a GeoSlice carries its own crs"
            )
        if slice_ is not None:
            q_bounds = slice_.bounds
            q_crs = slice_.crs
            q_interval = slice_.interval
        else:
            if bounds is None and time is None:
                return self._derive(self.relation, keeps_rows=True)
            q_bounds = bounds
            q_crs = crs
            q_interval = _coerce_interval(time) if time is not None else None

        # The relation API's `.filter()` takes a SQL string, so these
        # predicates are interpolated rather than bound as parameters.
        # Every interpolated value is force-coerced to a safe literal
        # first (float / `pd.Timestamp.isoformat`) — never interpolate
        # a raw user string here.
        where: list[str] = []
        if q_bounds is not None:
            # One envelope, or two when the AOI crosses the antimeridian.
            # With a bbox covering column, a plain comparison on it comes
            # first: DuckDB pushes it into the Parquet scan (row-group
            # pruning), which it cannot do for ST_Intersects (#221).
            envelopes = _query_envelopes(q_bounds, q_crs, self.crs)
            terms = []
            for xmin, ymin, xmax, ymax in envelopes:
                st = (
                    f"ST_Intersects(geometry, "
                    f"ST_MakeEnvelope({xmin!r}, {ymin!r}, {xmax!r}, {ymax!r}))"
                )
                if self._bbox_covering:
                    st = (
                        f"bbox.xmax >= {xmin!r} AND bbox.xmin <= {xmax!r} AND "
                        f"bbox.ymax >= {ymin!r} AND bbox.ymin <= {ymax!r} AND {st}"
                    )
                terms.append(f"({st})")
            where.append(f"({' OR '.join(terms)})")
        if q_interval is not None:
            # Bounds are naive UTC (`_coerce_interval` / GeoSlice). Type the
            # literal to match the column so DuckDB never casts through the
            # session time zone: a TIMESTAMP literal compared with a
            # TIMESTAMPTZ column would be read in the host's zone.
            literal = self._time_literal
            suffix = "+00:00" if literal == "TIMESTAMPTZ" else ""
            t_lo = to_naive_utc(q_interval.left).isoformat() + suffix
            t_hi = to_naive_utc(q_interval.right).isoformat() + suffix
            where.append(f"end_time >= {literal} '{t_lo}'")
            where.append(f"start_time <= {literal} '{t_hi}'")

        if not where:
            return self._derive(self.relation, keeps_rows=True)
        clause = " AND ".join(where)
        with self._locked():
            filtered = self.relation.filter(clause)
        return self._derive(filtered, keeps_rows=True)

    def intersect(
        self,
        other: DuckDBGeoCatalog | InMemoryGeoCatalog,
        *,
        spatial_only: bool = False,
    ) -> DuckDBGeoCatalog:
        """Cross-catalog AND via SQL spatial join.

        Translates to ``SELECT ... FROM self JOIN other ON
        ST_Intersects(self.geometry, other.geometry) [AND interval-overlap]``.
        The DuckDB planner builds an R-tree on the smaller side and
        probes with the larger; cost scales as ``O(n log n + m log n)``
        versus `gpd.overlay`'s near-quadratic blow-up at scale.

        Args:
            other: Another catalog. An `InMemoryGeoCatalog` is registered
                via `from_memory` before joining. CRS is reprojected
                into ``self.crs`` if the two differ — done at registration
                time, not in SQL, so the join itself runs in one CRS.
            spatial_only: If True, drop the temporal predicate.

        Returns:
            A new `DuckDBGeoCatalog` over the joined relation. Footprints
            are clipped to ``ST_Intersection``; intervals to the
            tightest overlap of left and right (or the left interval
            when ``spatial_only=True``).
        """
        con = self._require_open_con()
        other_duck = _coerce_to_duckdb(other, con=con, target_crs=self.crs)

        temporal = (
            ""
            if spatial_only
            else (" AND L.end_time >= R.start_time AND L.start_time <= R.end_time")
        )
        time_select = (
            "L.start_time AS start_time, L.end_time AS end_time"
            if spatial_only
            else (
                "GREATEST(L.start_time, R.start_time) AS start_time, "
                "LEAST   (L.end_time,   R.end_time)   AS end_time"
            )
        )
        # GEOS intersection is not bit-symmetric under operand order for
        # near-degenerate sliver overlaps (geocatalog#40) — canonicalise each
        # pair's operand order by WKB bytes, mirroring the in-memory
        # engine's `_symmetric_intersection`, so `a.intersect(b)` and
        # `b.intersect(a)` compute identical geometry per row pair.
        # Relation-API join on aliased relations rather than SQL over
        # named views: the result holds both inputs by reference, so no
        # later `intersect` / `union` can rebind it (#222) and no views
        # accumulate on the connection. `other` was coerced above, before
        # taking our lock, so we never hold two connections' locks.
        with self._locked():
            joined = self._join(other_duck, temporal, time_select)
        return self._derive(joined)

    def _join(
        self, other_duck: DuckDBGeoCatalog, temporal: str, time_select: str
    ) -> duckdb_mod.DuckDBPyRelation:
        """Spatial(-temporal) join with the same output as `InMemoryGeoCatalog`.

        - Every left column is kept; right columns come back prefixed
          ``_right_`` (#225). The time columns come from ``time_select``;
          geometry and the file-level housekeeping columns are rebuilt.
        - The clip keeps only the left row's geometry family, like
          ``gpd.overlay(keep_geom_type=True)``: the polygon part of a
          GeometryCollection is kept, while a pure boundary touch (a
          LineString or Point clip of two polygons) drops the row.
          Single-part MULTI results are unwrapped to match InMemory.
        """
        skip = {"geometry", "start_time", "end_time", "bbox", *INTERNAL_COLUMNS}
        left_cols = [c for c in self.relation.columns if c not in skip]
        right_cols = [c for c in other_duck.relation.columns if c not in skip]
        # ST_GeometryType returns an enum; compare it as text.
        left_type = "CAST(ST_GeometryType(L.geometry) AS VARCHAR)"
        left_family = (
            f"CASE WHEN {left_type} IN ('POINT', 'MULTIPOINT') THEN 1 "
            f"WHEN {left_type} IN ('LINESTRING', 'MULTILINESTRING') "
            "THEN 2 ELSE 3 END"
        )
        clip_col = "__geocatalog_clip"

        # Repair invalid (e.g. self-intersecting) footprints before
        # clipping, like the in-memory engine's `_repair_invalid`: GEOS
        # raises a TopologyException on them otherwise.
        def _valid(g: str) -> str:
            return f"CASE WHEN ST_IsValid({g}) THEN {g} ELSE ST_MakeValid({g}) END"

        lg, rg = _valid("L.geometry"), _valid("R.geometry")
        stage1 = ", ".join(
            [
                *(f"L.{_quote_ident(c)} AS {_quote_ident(c)}" for c in left_cols),
                f"""ST_CollectionExtract(
                    CASE
                        WHEN ST_AsWKB(L.geometry) > ST_AsWKB(R.geometry)
                            THEN ST_Intersection({rg}, {lg})
                        ELSE ST_Intersection({lg}, {rg})
                    END,
                    {left_family}
                ) AS {clip_col}""",
                time_select,
                *(
                    f"R.{_quote_ident(c)} AS {_quote_ident('_right_' + c)}"
                    for c in right_cols
                ),
            ]
        )
        final = ", ".join(
            [
                *(_quote_ident(c) for c in left_cols),
                f"""CASE
                    WHEN CAST(ST_GeometryType({clip_col}) AS VARCHAR) LIKE 'MULTI%'
                         AND ST_NumGeometries({clip_col}) = 1
                        THEN ST_Dump({clip_col})[1].geom
                    ELSE {clip_col}
                END AS geometry""",
                "start_time",
                "end_time",
                *(_quote_ident("_right_" + c) for c in right_cols),
            ]
        )
        return (
            self.relation.set_alias("L")
            .join(
                other_duck.relation.set_alias("R"),
                f"ST_Intersects(L.geometry, R.geometry){temporal}",
                how="inner",
            )
            .project(stage1)
            .filter(f"NOT ST_IsEmpty({clip_col})")
            .project(final)
        )

    def union(self, other: DuckDBGeoCatalog | InMemoryGeoCatalog) -> DuckDBGeoCatalog:
        """Cross-catalog OR via SQL ``UNION ALL``.

        ``self``'s CRS and kind win. ``other`` is reprojected
        into ``self.crs`` if needed before the union. Schemas must be
        compatible for the columns both sides share; extra columns on
        one side become NULL on the other.

        Args:
            other: Catalog to concatenate. Reprojected if needed.

        Returns:
            A new `DuckDBGeoCatalog` over the union relation.
        """
        con = self._require_open_con()
        # Coerce before taking our lock (see `intersect`).
        other_duck = _coerce_to_duckdb(other, con=con, target_crs=self.crs)
        del con
        with self._locked():
            unioned = self._union_by_name(other_duck)
        return self._derive(unioned)

    def _union_by_name(
        self, other_duck: DuckDBGeoCatalog
    ) -> duckdb_mod.DuckDBPyRelation:
        # `UNION ALL BY NAME` semantics without named views (#222): both
        # sides are projected onto the same ordered column list, with a
        # typed NULL for columns only the other side has. That preserves
        # backend-specific columns (`time_var`, `data_vars`, `layer`)
        # instead of dropping them like a positional `UNION ALL` would.
        left, right = self.relation, other_duck.relation
        left_types = dict(zip(left.columns, left.types, strict=True))
        right_types = dict(zip(right.columns, right.types, strict=True))
        columns = [*left_types, *(c for c in right_types if c not in left_types)]

        def _aligned(types: dict[str, Any], fill: dict[str, Any]) -> str:
            return ", ".join(
                _quote_ident(c)
                if c in types
                else f"CAST(NULL AS {fill[c]}) AS {_quote_ident(c)}"
                for c in columns
            )

        return left.project(_aligned(left_types, right_types)).union(
            right.project(_aligned(right_types, left_types))
        )

    def iter_rows(self, *, batch_size: int = 1024) -> Iterator[CatalogRow]:
        """Stream rows as `CatalogRow` instances in Arrow batches.

        Streams the relation through DuckDB's Arrow record-batch reader,
        so time-to-first-row and peak memory are ``O(batch_size)`` —
        not ``O(len(catalog))`` as the previous ``.df()``-materialising
        implementation was. Geometry WKB is decoded one vectorised
        `shapely.from_wkb` call per batch.

        Args:
            batch_size: Rows per Arrow record batch. Bounds both the
                first-row latency and the peak memory of a full
                iteration.

        Yields:
            `CatalogRow` with ``geometry`` decoded from WKB.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1; got {batch_size}")
        # The lock is held for the whole iteration: any other query on the
        # connection would close this stream. Other threads using the same
        # catalog wait until the iteration finishes (or the generator is
        # closed); don't block inside the loop on such a thread.
        with self._locked():
            yield from self._iter_batches(batch_size)

    def _iter_batches(self, batch_size: int) -> Iterator[CatalogRow]:
        for batch in self._arrow_reader(batch_size):
            df = batch.to_pandas()
            if len(df) == 0:
                continue
            geoms = _decode_geometry_column(df["geometry"])
            # TIMESTAMPTZ columns arrive in the session time zone; convert
            # to the catalog's naive-UTC form so rows match InMemory's.
            starts = naive_utc_datetimes(pd.to_datetime(df["start_time"]))
            ends = naive_utc_datetimes(pd.to_datetime(df["end_time"]))
            # `_backend`, `_schema_version` and any other underscore-prefixed
            # column belong to the on-disk schema, not the user-visible row
            # metadata. Filtering them keeps `extras` clean for downstream
            # loaders that introspect it.
            extra_cols = [
                c
                for c in df.columns
                if c not in RESERVED_COLUMNS and not c.startswith("_")
            ]
            paths = df["filepath"] if "filepath" in df.columns else None
            for i in range(len(df)):
                extras = {c: df[c].iloc[i] for c in extra_cols}
                interval = pd.Interval(starts.iloc[i], ends.iloc[i], closed="both")
                # Same fallback as InMemory: no or null filepath -> the
                # row's interval (#225).
                path = paths.iloc[i] if paths is not None else None
                yield CatalogRow(
                    filepath=str(interval) if pd.isna(path) else str(path),
                    geometry=geoms[i],
                    interval=interval,
                    crs=self.crs,
                    extras=extras,
                )

    def _arrow_reader(self, batch_size: int) -> Any:
        """Record-batch reader over the relation, across DuckDB versions.

        ``to_arrow_reader`` is the current API; ``fetch_arrow_reader``
        is its deprecated pre-1.x-series spelling.
        """
        to_reader = getattr(self.relation, "to_arrow_reader", None)
        if to_reader is not None:
            return to_reader(batch_size)
        return self.relation.fetch_arrow_reader(batch_size)

    def iter_slices(self, *, resolution: tuple[float, float]) -> Iterator[GeoSlice]:
        """Yield one `GeoSlice` per row at the given target resolution.

        Lazy in shape but materialising in practice (delegates to
        `iter_rows`). For very large catalogs, prefer to ``query`` down
        first.

        Args:
            resolution: ``(x_res, y_res)`` in CRS units, baked into
                every emitted slice.

        Yields:
            `GeoSlice` instances in catalog row order.
        """
        # Same per-row rules as InMemory (degenerate axes widened to one
        # pixel, missing footprints skipped); see `_footprint_slices`.
        yield from _footprint_slices(
            ((row.geometry, row.interval) for row in self.iter_rows()),
            resolution,
            self.crs,
        )

    # ── properties + persistence ─────────────────────────────────────────

    @cached_property
    def total_bounds(self) -> tuple[float, float, float, float]:
        """Union bbox over the relation — one SQL aggregate, not a scan.

        Returns:
            ``(xmin, ymin, xmax, ymax)`` in catalog-CRS units. Four
            NaNs for an empty catalog.
        """
        with self._locked():
            df = self.relation.aggregate(
                "MIN(ST_XMin(geometry)) AS xmin, "
                "MIN(ST_YMin(geometry)) AS ymin, "
                "MAX(ST_XMax(geometry)) AS xmax, "
                "MAX(ST_YMax(geometry)) AS ymax"
            ).df()
        if pd.isna(df["xmin"].iloc[0]):
            return (np.nan, np.nan, np.nan, np.nan)
        return (
            float(df["xmin"].iloc[0]),
            float(df["ymin"].iloc[0]),
            float(df["xmax"].iloc[0]),
            float(df["ymax"].iloc[0]),
        )

    @cached_property
    def temporal_extent(self) -> pd.Interval | None:
        """Tightest interval over the relation — one SQL aggregate.

        Returns:
            ``pd.Interval(min(start_time), max(end_time), closed='both')``,
            or ``None`` for an empty catalog.
        """
        with self._locked():
            df = self.relation.aggregate(
                "MIN(start_time) AS tmin, MAX(end_time) AS tmax"
            ).df()
        if pd.isna(df["tmin"].iloc[0]):
            return None
        return pd.Interval(
            to_naive_utc(df["tmin"].iloc[0]),
            to_naive_utc(df["tmax"].iloc[0]),
            closed="both",
        )

    @cached_property
    def _time_literal(self) -> str:
        """SQL literal type matching ``end_time``: TIMESTAMPTZ or TIMESTAMP."""
        with self._locked():
            types = dict(zip(self.relation.columns, self.relation.types, strict=True))
        col_type = str(types.get("end_time", "")).upper()
        return "TIMESTAMPTZ" if "TIME ZONE" in col_type else "TIMESTAMP"

    def append(self, rows: Sequence[CatalogRow]) -> None:
        """Add rows to the partitioned archive this catalog was opened from.

        Wraps `geocatalog.build.append_files`: only new shards are written,
        and a row whose ``filepath`` is already indexed is skipped. This
        catalog keeps the rows it was opened with; open the archive again to
        read the new ones.

        Args:
            rows: Rows with the archive's extras, stored with its types; a
                missing one is null. A row in another CRS is reprojected to
                the archive's. Of two rows with one ``filepath`` the first
                is kept.

        Raises:
            ValueError: This catalog was not opened from a local directory
                with ``key=value`` partitions (a query result, one file, a
                glob or a URI), or a row has an extra the archive lacks.
                Nothing is written.
            TypeError: A value does not fit its column. Nothing is written.
        """
        from geocatalog._src.storage.streaming import (
            _archive_extras,
            _detect_partition_layout,
            append_files,
        )

        local = self._source is not None and _scheme(self._source) is None
        layout = _detect_partition_layout(Path(self._source)) if local else None  # type: ignore[arg-type]
        if layout is None:
            raise ValueError(
                "append needs a catalog opened from a local, partitioned "
                "GeoParquet directory; write one with to_geoparquet(..., "
                "partition_by=...)."
            )
        if not rows:
            return
        records: dict[str, dict[str, Any]] = {}
        for row in rows:
            records.setdefault(row.filepath, _row_record(row, self.crs))
        append_files(
            self._source,  # type: ignore[arg-type]
            list(records),
            lambda path: records[str(path)],
            crs=self.crs,
            kind=self.kind,
            partition_by=layout,
            schema=_archive_extras(Path(self._source)),  # type: ignore[arg-type]
        ).close()

    def to_geoparquet(
        self,
        path: str | Path,
        *,
        write_covering_bbox: bool = True,
    ) -> None:
        """Persist the relation as a GeoParquet file.

        Materialises the relation, then routes through the existing
        `geopandas` writer so the resulting Parquet carries proper
        GeoParquet metadata (column CRS, bbox covering struct in 1.1).
        DuckDB's native GeoParquet writer is newer and less battle-tested
        — going through geopandas avoids that adoption caveat (§10.2 of
        the design plan).

        Args:
            path: Destination path.
            write_covering_bbox: Emit the per-row bbox covering struct
                that GeoParquet 1.1 readers (DuckDB, geopandas) use for
                predicate pushdown. Default True.
        """
        from geocatalog._src.storage.parquet import to_geoparquet as _write

        _write(
            self.materialize(),
            path,
            write_covering_bbox=write_covering_bbox,
        )

    def sql(self, where: str) -> DuckDBGeoCatalog:
        """Apply an arbitrary SQL ``WHERE`` clause — escape hatch.

        Lets users write predicates the structured `query` API doesn't
        cover (``cloud_pct < 5 AND sensor = 'S2A'``). The result is
        still a `DuckDBGeoCatalog`, so further `query` / `intersect` /
        `union` calls chain off it.

        Warning:
            ``where`` is spliced into the SQL as written — it is not
            parameterised or escaped. Pass trusted input only; never
            build it from user-supplied strings.

        Args:
            where: The body of a SQL ``WHERE`` clause, *without* the
                ``WHERE`` keyword. Column names available are whatever
                the underlying relation has.

        Returns:
            A filtered `DuckDBGeoCatalog`.
        """
        with self._locked():
            filtered = self.relation.filter(where)
        return self._derive(filtered, keeps_rows=True)

    @cached_property
    def _row_count(self) -> int:
        """Cached row count from one COUNT(*) query."""
        with self._locked():
            df = self.relation.aggregate("COUNT(*) AS n").df()
        return int(df["n"].iloc[0])

    def __len__(self) -> int:
        """Number of rows — cached after one COUNT(*) query."""
        self._require_open_con()
        return self._row_count

    def __repr__(self) -> str:
        return f"DuckDBGeoCatalog(kind={self.kind!r}, crs={self.crs.to_string()!r})"

    def get_config(self) -> dict[str, Any]:
        """JSON-serialisable summary — kind, row count, CRS.

        Returns:
            ``{"kind": str, "len": int, "crs": str, "engine": "duckdb"}``
            (plus ``"backend"``, the deprecated name of ``"kind"``).
            ``len`` triggers a count query — comparable shape to
            `InMemoryGeoCatalog.get_config` but with a SQL hop.
        """
        return {
            "kind": self.kind,
            "len": len(self),
            "crs": crs_config_string(self.crs),
            "engine": "duckdb",
            "backend": self.kind,  # deprecated key, kept for one release
        }


# ── helpers ──────────────────────────────────────────────────────────────


def _row_record(row: CatalogRow, crs: pyproj.CRS) -> dict[str, Any]:
    """A `CatalogRow` as the record the Parquet writer takes, in ``crs``."""
    return {
        **row.extras,
        "filepath": row.filepath,
        "geometry": reproject_geometry(row.geometry, row.crs, crs),
        "start_time": row.interval.left,
        "end_time": row.interval.right,
    }


def _quote_ident(name: str) -> str:
    """Quote a column name as a DuckDB SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def _coerce_to_duckdb(
    other: DuckDBGeoCatalog | InMemoryGeoCatalog,
    *,
    con: duckdb_mod.DuckDBPyConnection,
    target_crs: pyproj.CRS,
) -> DuckDBGeoCatalog:
    """Pull ``other`` into a DuckDB relation on ``con`` in ``target_crs``.

    Relations are connection-scoped — a relation on one connection
    can't be joined with one from another. Always re-register onto ``con``
    when ``other`` carries a different connection (independently
    `open()`-ed catalogs hit this) by materialising and re-importing
    through `from_memory`.
    """
    if isinstance(other, DuckDBGeoCatalog):
        if other.con is con and other.crs == target_crs:
            return other
        # Either different connection or different CRS — materialise and
        # re-register onto our connection. Reprojection happens via
        # geopandas (PROJ-bound `ST_Transform` is slow per row).
        mem = other.materialize()
        if mem.gdf.crs != target_crs:
            mem = InMemoryGeoCatalog(mem.gdf.to_crs(target_crs), kind=mem.kind)
        return DuckDBGeoCatalog.from_memory(mem, con=con)
    if other.gdf.crs != target_crs:
        other = InMemoryGeoCatalog(other.gdf.to_crs(target_crs), kind=other.kind)
    return DuckDBGeoCatalog.from_memory(other, con=con)


def _gdf_to_arrow_df(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Project a GeoDataFrame to a vanilla DataFrame with WKB geometry.

    DuckDB's `register` consumes a `pd.DataFrame` or a `pyarrow.Table`;
    feeding it a `GeoDataFrame` works but the geometry column becomes a
    Python object column. Encoding to WKB makes the round-trip
    explicit and avoids the slow per-row WKT serialise that DuckDB
    falls back to otherwise.
    """
    # The active geometry column may have any name (`rename_geometry`);
    # the relation always calls it `geometry`.
    df = pd.DataFrame(gdf.drop(columns=[gdf.geometry.name]))
    df["geometry"] = gpd.GeoSeries(gdf.geometry).to_wkb()
    if isinstance(gdf.index, pd.IntervalIndex):
        df["start_time"] = gdf.index.left
        df["end_time"] = gdf.index.right
    return df


def _read_geoparquet_crs(
    source: str | Path, *, default: str, strict: bool = False
) -> Any:
    """Pull the catalog CRS out of a GeoParquet file's column metadata.

    GeoParquet stores CRS as PROJJSON inside the ``geo`` key of the
    Parquet file metadata (`pyarrow` exposes it as raw bytes). This
    helper decodes it via `pyproj.CRS.from_user_input` so the DuckDB
    backend can carry the catalog CRS even though DuckDB itself ignores
    the GeoParquet column metadata.

    Directory sources are special-cased: we walk ``rglob("*.parquet")``
    and inspect the first shard found. All shards written by
    `StreamingParquetWriter` carry the same CRS, so one is
    representative. A directory with no ``.parquet`` files raises
    `FileNotFoundError` rather than silently falling back to the
    default (mistyped path == data-loss bug otherwise).

    Local glob *strings* (``"shards/*.parquet"``) are expanded the same
    way and the first match (sorted) is inspected; a glob with no match
    raises `FileNotFoundError`. Previously they silently fell back to
    the default CRS even when the shards carried another one (#225).
    """
    import glob
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(source)
    if path.is_dir():
        first_shard = next(path.rglob("*.parquet"), None)
        if first_shard is None:
            raise FileNotFoundError(f"No .parquet files found in directory: {path}")
        path = first_shard
    elif (
        isinstance(source, str)
        and _scheme(source) is None
        and any(ch in source for ch in "*?[")
    ):
        matches = sorted(glob.glob(source, recursive=True))
        if not matches:
            raise FileNotFoundError(f"No files match glob: {source}")
        path = Path(matches[0])
    if not path.is_file():
        return default
    try:
        md = pq.read_metadata(path).metadata or {}
    except (OSError, pa.ArrowInvalid) as exc:
        # A corrupt or unreadable shard shouldn't silently masquerade as
        # EPSG:4326 without a trace — surface the reason at WARNING so
        # operators can tell "no geo metadata" apart from "broken file".
        if strict:
            raise CatalogMetadataError(
                f"could not read Parquet metadata from {path}: {exc}. "
                "Pass crs=... explicitly, or fix the source."
            ) from exc
        log.warning(
            "duckdb backend: could not read Parquet metadata from {!r} "
            "({}); falling back to {}",
            str(path),
            exc,
            default,
        )
        return default
    geo = md.get(b"geo")
    if geo is None:
        return default
    try:
        geo_meta = json.loads(geo.decode())
        primary = geo_meta.get("primary_column", "geometry")
        crs_val = geo_meta.get("columns", {}).get(primary, {}).get("crs")
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        # ValueError covers json.JSONDecodeError and UnicodeDecodeError;
        # AttributeError/TypeError cover structurally valid JSON whose
        # `columns` / primary-column entries aren't mappings.
        if strict:
            raise CatalogMetadataError(
                f"malformed GeoParquet 'geo' metadata in {path}: {exc}. "
                "Pass crs=... explicitly, or fix the source."
            ) from exc
        log.warning(
            "duckdb backend: malformed GeoParquet 'geo' metadata in {!r} "
            "({}); falling back to {}",
            str(path),
            exc,
            default,
        )
        return default
    if crs_val is None:
        return default
    try:
        return pyproj.CRS.from_user_input(crs_val)
    except pyproj.exceptions.CRSError as exc:
        if strict:
            raise CatalogMetadataError(
                f"unparseable CRS in GeoParquet 'geo' metadata of {path}: "
                f"{exc}. Pass crs=... explicitly, or fix the source."
            ) from exc
        log.warning(
            "duckdb backend: unparseable CRS in GeoParquet 'geo' metadata "
            "of {!r} ({}); falling back to {}",
            str(path),
            exc,
            default,
        )
        return default


def _check_schema_version(
    con: duckdb_mod.DuckDBPyConnection, source: str, *, partitioned: bool = False
) -> None:
    """Raise `CatalogSchemaError` if the artifact's `_schema_version` is unsupported.

    Aggregates the reserved ``_schema_version`` column across *every*
    shard in the source — `DuckDBGeoCatalog.open` supports directories
    / globs, so a multi-file source could legitimately mix versions
    if the user concatenated shards from different library releases.
    `LIMIT 1` would sample one row and miss the conflict (codex P1).

    Three rejection cases:

    1. ``max(version) > SCHEMA_VERSION_CURRENT`` — the artifact is
       newer than the reader. User should upgrade `geocatalog`.
    2. ``min(version) < SCHEMA_VERSION_CURRENT`` and the migrations
       would change it — the artifact is older than the reader. The
       DuckDB backend doesn't materialise the relation through pandas
       just to migrate; the user should run ``geocatalog migrate`` on
       the affected file(s). An older artifact the migrations leave
       unchanged (`migration_is_noop`: a v0 file without state columns)
       opens as is.
    3. ``min(version) != max(version)`` — mixed-version shards. We
       can't pick which is canonical; the user has to migrate each
       shard separately or rewrite into one file.

    Files without the column are treated as the legacy unversioned
    schema (``LEGACY_UNVERSIONED``), exactly as `from_geoparquet` does,
    so both engines agree on when a legacy artifact needs migrating.
    """
    dd = _require_duckdb()
    try:
        df = con.sql(
            "SELECT MIN(_schema_version) AS lo, MAX(_schema_version) AS hi "
            "FROM read_parquet($src, hive_partitioning = $hive)",
            params={"src": source, "hive": partitioned},
        ).df()
    except dd.BinderException:
        # Missing `_schema_version` column: a legacy or externally produced
        # artifact. Same rule as the in-memory reader (#225).
        df = None
    except dd.IOException:
        # Unreadable parquet path; caller will hit a clearer error
        # on the next read.
        return
    if df is None:
        lo = hi = LEGACY_UNVERSIONED
    elif len(df) == 0 or pd.isna(df["lo"].iloc[0]) or pd.isna(df["hi"].iloc[0]):
        return
    else:
        lo = int(df["lo"].iloc[0])
        hi = int(df["hi"].iloc[0])
    from geocatalog._src.storage.parquet import SCHEMA_VERSION_CURRENT

    columns = None
    if hi < SCHEMA_VERSION_CURRENT:
        # An older artifact the migrations would not change (no state
        # columns, for v0 → v1) opens as is: no rewrite needed.
        columns = con.sql(
            "SELECT * FROM read_parquet($src, hive_partitioning = $hive) LIMIT 0",
            params={"src": source, "hive": partitioned},
        ).columns
    check_schema_versions(
        source,
        lo,
        hi,
        reader=SCHEMA_VERSION_CURRENT,
        can_migrate=False,
        columns=columns,
    )


def _read_backend_tag(
    con: duckdb_mod.DuckDBPyConnection,
    source: str,
    *,
    default: CatalogKind,
    partitioned: bool = False,
    strict: bool = False,
) -> CatalogKind:
    """Recover the ``_backend`` column written by `to_geoparquet`.

    Returns the default for ad-hoc parquet files lacking the column;
    that's the case when an externally produced GeoParquet (e.g. one
    built by DuckDB or GDAL directly) is opened with this factory.

    Uses parameter binding for ``source`` so paths with apostrophes
    don't break the lookup, and narrowed exception handling so genuine
    SQL parse errors aren't silently swallowed as a missing column.
    """
    dd = _require_duckdb()
    try:
        df = con.sql(
            "SELECT _backend FROM read_parquet($src, hive_partitioning = $hive) "
            "LIMIT 1",
            params={"src": source, "hive": partitioned},
        ).df()
    except dd.BinderException:
        # Missing `_backend` column — externally produced parquet.
        if strict:
            raise CatalogMetadataError(
                f"{source} is missing the reserved '_backend' column. "
                "Pass kind=... explicitly, or write the catalog via "
                "geocatalog's to_geoparquet first."
            ) from None
        log.warning(
            "opened {!r}: no _backend column found; defaulting to "
            "kind={!r}. Pass kind=... explicitly to silence.",
            source,
            default,
        )
        return default
    except dd.IOException as exc:
        # Unreadable parquet path; caller will hit a clearer error
        # on the next read.
        if strict:
            raise CatalogMetadataError(
                f"could not read '_backend' column from {source}: {exc}. "
                "Pass kind=... explicitly, or fix the source."
            ) from exc
        log.warning(
            "opened {!r}: could not read _backend column ({}); defaulting "
            "to kind={!r}. Pass kind=... explicitly to silence.",
            source,
            exc,
            default,
        )
        return default
    if len(df) == 0 or pd.isna(df["_backend"].iloc[0]):
        if strict:
            raise CatalogMetadataError(
                f"{source} has a '_backend' column but no readable value "
                "(empty artifact or null tag). Pass kind=... explicitly, "
                "or fix the source."
            )
        log.warning(
            "opened {!r}: _backend column present but empty/null; defaulting "
            "to kind={!r}. Pass kind=... explicitly to silence.",
            source,
            default,
        )
        return default
    tag = str(df["_backend"].iloc[0])
    if tag in ("raster", "xarray", "vector"):
        return cast(CatalogKind, tag)
    if strict:
        raise CatalogMetadataError(
            f"{source} carries an unrecognised _backend tag {tag!r}; expected "
            "'raster', 'xarray', or 'vector'. Pass kind=... explicitly, "
            "or fix the source."
        )
    log.warning(
        "opened {!r}: unrecognised _backend tag {!r}; defaulting to "
        "kind={!r}. Pass kind=... explicitly to silence.",
        source,
        tag,
        default,
    )
    return default


def _has_bbox_covering(relation: duckdb_mod.DuckDBPyRelation) -> bool:
    """True if ``relation`` has a GeoParquet 1.1 ``bbox`` STRUCT (xmin..ymax)."""
    types = dict(zip(relation.columns, relation.types, strict=True))
    bbox_type = str(types.get("bbox", "")).upper()
    return bbox_type.startswith("STRUCT") and all(
        f in bbox_type for f in ("XMIN", "YMIN", "XMAX", "YMAX")
    )


def _read_parquet_source(source: str | Path) -> str:
    """Return a DuckDB `read_parquet` source for files or partitioned dirs."""
    path = Path(source)
    if path.is_dir():
        return str(path / "**" / "*.parquet")
    return str(source)


def _is_partitioned_source(source: str | Path) -> bool:
    """True for directories/globs, False for single-file paths.

    Hive partitioning must only be enabled when DuckDB is scanning a
    tree of shards (or a glob) — turning it on for a single-file
    source that happens to sit under a ``key=value`` directory injects
    synthetic partition columns (e.g. ``year``) that the catalog
    schema shouldn't carry.
    """
    if isinstance(source, str) and ("*" in source or "?" in source):
        return True
    try:
        return Path(source).is_dir()
    except (TypeError, ValueError):
        return False


def _df_to_inmemory(
    df: pd.DataFrame,
    *,
    crs: pyproj.CRS,
    kind: CatalogKind,
) -> InMemoryGeoCatalog:
    """Build an `InMemoryGeoCatalog` from a DuckDB-materialised DataFrame.

    Mirrors `from_geoparquet`: the writer-managed columns (``_backend``,
    ``_schema_version``) and the GeoParquet 1.1 ``bbox`` covering struct
    are dropped, since they describe the file rather than the rows and
    `to_geoparquet` re-emits its own. Empty frames keep every other
    column.
    """
    geom = _decode_geometry_column(df["geometry"])
    starts = pd.to_datetime(df["start_time"])
    ends = pd.to_datetime(df["end_time"])
    housekeeping = [c for c in (*INTERNAL_COLUMNS, "bbox") if c in df.columns]
    out = df.drop(columns=["geometry", "start_time", "end_time", *housekeeping]).copy()
    out["geometry"] = geom
    # Same state-column types as `from_geoparquet` (DuckDB hands lists
    # back as numpy arrays).
    gdf = coerce_state_columns(gpd.GeoDataFrame(out, geometry="geometry", crs=crs))
    idx = pd.IntervalIndex.from_arrays(starts, ends, closed="both", name="datetime")
    gdf = gdf.set_index(idx)
    return InMemoryGeoCatalog(gdf, kind=kind)


def _decode_geometry_column(col: pd.Series) -> list[Any]:
    """Decode a DuckDB-returned geometry column into shapely geometries.

    DuckDB's spatial extension hands `GEOMETRY` columns back to Python
    as WKB bytes (`bytes` / `bytearray`), `memoryview`, or — when the
    column was loaded from a vanilla Parquet BLOB column — `bytes`
    again. Anything already a shapely geometry passes through (the
    materialise path from `from_memory` already decoded via
    `ST_GeomFromWKB`, then DuckDB hands the result back as a WKB blob
    too — we re-decode).
    """
    values = col.to_numpy() if hasattr(col, "to_numpy") else list(col)
    # Fast path: a homogeneous WKB column decodes in one vectorised
    # shapely call (~50x faster than per-row `shapely.from_wkb`).
    if len(values) > 0 and all(
        isinstance(v, (bytes, bytearray, memoryview)) for v in values
    ):
        wkb = np.empty(len(values), dtype=object)
        wkb[:] = [bytes(v) for v in values]
        return list(shapely.from_wkb(wkb))
    out: list[Any] = []
    for val in values:
        if val is None:
            out.append(None)
            continue
        if hasattr(val, "is_empty") and hasattr(val, "geom_type"):
            out.append(val)
            continue
        if isinstance(val, (bytes, bytearray, memoryview)):
            out.append(shapely.from_wkb(bytes(val)))
            continue
        if isinstance(val, str):
            # WKT fallback for older DuckDB versions.
            out.append(shapely.from_wkt(val))
            continue
        # Last-ditch: try shapely's parser.
        out.append(shapely.from_wkb(val))
    return out
