"""`to_geoparquet` / `from_geoparquet` — catalog ↔ portable artifact.

Round-trips an `InMemoryGeoCatalog` through GeoParquet 1.1 (geopandas
writes the bbox covering struct when ``write_covering_bbox=True``). The
artifact is then queryable from pandas / DuckDB / GDAL without
ceremony — no pickle-version fragility.

`DuckDBGeoCatalog` reads the *same* GeoParquet file, so
``to_geoparquet`` writes the canonical interchange format for both
backends.
"""

from __future__ import annotations

import contextlib
import os
import re
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
from loguru import logger as log

from geocatalog._src._deprecation import renamed_kwargs
from geocatalog._src._schema import (
    LEGACY_UNVERSIONED,
    SCHEMA_VERSION_CURRENT,
    CatalogKind,
    check_schema_versions,
    coerce_state_columns,
)
from geocatalog._src.backends.memory import InMemoryGeoCatalog
from geocatalog._src.base import CatalogMetadataError, CatalogSchemaError
from geocatalog._src.utils.paths import _close_resolved_uri, _resolve_uri
from geocatalog._src.utils.retry import retry_transient_io


# Forward migrations keyed by *source* version. `_MIGRATIONS[k]` takes a
# v_k gdf and returns a v_(k+1) gdf. The chain
# ``_MIGRATIONS[v_artifact] ∘ … ∘ _MIGRATIONS[v_current - 1]`` brings an
# old artifact up to the current version.
#
# Input shape contract for migration authors: migrations run inside
# `from_geoparquet` AFTER the internal `_backend` / `_schema_version`
# columns are dropped and BEFORE the (start_time, end_time)
# IntervalIndex is rebuilt — a migration sees plain `start_time` /
# `end_time` columns, never the interval index.
def _v0_to_v1(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """v0 → v1: reserve the state columns (`STATE_COLUMNS`).

    A v0 catalog without a ``run_time`` column is unchanged, whatever
    other extras it has (an ordinary ``kind`` stays as it is). One whose
    extras were filled by hand before v1 gets all five, typed:
    ``run_time`` as ``datetime64[us]``, ``member`` as text, the missing
    ones as nulls.
    """
    return coerce_state_columns(gdf)


_MIGRATIONS: dict[int, Callable[[gpd.GeoDataFrame], gpd.GeoDataFrame]] = {
    0: _v0_to_v1,
}


def _staging_name(path: Path) -> Path:
    """Hidden sibling temp path for an atomic write of ``path``."""
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


@contextlib.contextmanager
def _staged_path(path: Path) -> Iterator[Path]:
    """Yield a hidden sibling temp path, then ``os.replace`` it onto ``path``.

    The temp name does not end in ``.parquet``, so a reader globbing the
    directory never picks up a half-written file. On error the temp file
    is removed and ``path`` (any existing artifact) is left untouched;
    on success the swap is a single rename(2), atomic on one filesystem.
    """
    tmp = _staging_name(path)
    try:
        yield tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)


def _read_schema_version(
    path: str | Path,
    *,
    storage_options: dict[str, Any] | None = None,
) -> int:
    """Return the `_schema_version` recorded in ``path``, without loading rows.

    Reads only the `_schema_version` column from the parquet file
    via pyarrow's selective-column reader — avoids loading the
    geometry / time columns just to inspect the version. Used by
    `migrate_geoparquet` to cheaply decide whether a rewrite is
    necessary, and importable for tests.

    Returns:
        - The unique value in the column when present and consistent
          across all rows.
        - `LEGACY_UNVERSIONED` (0) when the column is absent (file
          predates the column's introduction).

    Raises:
        CatalogSchemaError: If the column exists but holds null/NaN,
            or holds different versions across rows (mixed-shard
            artifact — the reader can't decide which is canonical).
    """
    # `_schema_version` may not exist in pre-versioning artifacts.
    # pyarrow raises either ArrowInvalid (selective read) or KeyError
    # (column lookup) — catch both so the absence is transparently
    # treated as "legacy v0".
    import pyarrow

    try:
        resolved = _resolve_uri(path, storage_options=storage_options)
        try:
            table = pq.read_table(resolved, columns=["_schema_version"])
        finally:
            _close_resolved_uri(resolved)
        version_series = pd.Series(table.column("_schema_version").to_pandas())
    except (KeyError, pyarrow.lib.ArrowInvalid):
        return LEGACY_UNVERSIONED
    if len(version_series) == 0:
        return LEGACY_UNVERSIONED
    if version_series.isna().any():
        raise CatalogSchemaError(
            f"artifact {path} has null values in `_schema_version`; "
            "the column must be populated on every row."
        )
    versions = [int(v) for v in version_series.unique()]
    check_schema_versions(
        path,
        min(versions),
        max(versions),
        reader=SCHEMA_VERSION_CURRENT,
        can_migrate=True,
    )
    return versions[0]


def _read_shards(directory: str | Path) -> gpd.GeoDataFrame:
    """Every GeoParquet shard under ``directory`` as one frame.

    One at a time: ``gpd.read_parquet(directory)`` wants the ``geo`` metadata on
    the dataset's schema, and the streaming writer adds it to a shard's footer
    when it closes the shard, once it knows the bounds. The writer keeps the
    partition columns in the directory names alone, so they come from there.
    """
    root = Path(directory)
    shards = sorted(root.rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet files found in directory: {directory}")
    frames = [
        gpd.read_parquet(shard).assign(**_partition_keys(shard.relative_to(root)))
        for shard in shards
    ]
    # a column all null in one shard comes back as objects; the others type it
    gdf = pd.concat(frames, ignore_index=True).infer_objects()
    for name in _partition_keys(shards[0].relative_to(root)):
        # year=2024 is a number, as in the DuckDB engine; tile=01 is a name, and so
        # is what may not fit in an int64
        whole = "0|-?[1-9][0-9]{0,17}"
        if all(re.fullmatch(whole, str(value)) for value in gdf[name].unique()):
            gdf[name] = gdf[name].astype("int64")
    return gdf


def _partition_keys(shard: Path) -> dict[str, str]:
    """The Hive partition columns in a shard's path, ``year=2024/part-0.parquet``."""
    pairs = (part.partition("=") for part in shard.parent.parts)
    return {name: unquote(value) for name, sep, value in pairs if sep}


def _apply_migrations(gdf: gpd.GeoDataFrame, *, from_version: int) -> gpd.GeoDataFrame:
    """Chain forward migrations from `from_version` to `SCHEMA_VERSION_CURRENT`.

    Raises:
        CatalogSchemaError: If a migration is missing for any version in
            the chain — that's a library bug (someone bumped
            `SCHEMA_VERSION_CURRENT` without registering the migration).
    """
    for v in range(from_version, SCHEMA_VERSION_CURRENT):
        migration = _MIGRATIONS.get(v)
        if migration is None:
            raise CatalogSchemaError(
                f"missing migration v{v} -> v{v + 1}; this is a library bug — "
                "`SCHEMA_VERSION_CURRENT` was bumped without registering "
                "the corresponding entry in `_MIGRATIONS`."
            )
        gdf = migration(gdf)
    return gdf


@renamed_kwargs(path="out_path")
def to_geoparquet(
    catalog: InMemoryGeoCatalog,
    out_path: str | Path,
    *,
    schema_version: int = SCHEMA_VERSION_CURRENT,
    write_covering_bbox: bool = True,
    partition_by: tuple[str, ...] | None = None,
) -> None:
    """Persist ``catalog`` as a GeoParquet file on disk.

    The result is a single Parquet file readable by any GeoParquet-aware
    tool (DuckDB, GDAL, pandas, geopandas) — not a pickle, so it
    survives version bumps and crosses Python / language boundaries.
    ``DuckDBGeoCatalog`` reads the *same* artifact, so this
    is the canonical interchange format for both backends.

    Two columns are added on write and stripped on load:

    - ``_backend``: round-trips the catalog `kind` so `from_geoparquet`
      restores the right loader dispatch.
    - ``_schema_version``: reserved for forward-compat (§10.4 of the
      design plan); bump on first substantive schema change.

    The row-level ``pd.IntervalIndex`` is unpacked into ``start_time`` /
    ``end_time`` columns (Parquet has no native IntervalIndex type);
    `from_geoparquet` rebuilds the index from those columns.

    Args:
        catalog: An `InMemoryGeoCatalog` to serialise. The catalog's
            ``gdf.crs`` is written into the GeoParquet metadata.
        out_path: Destination path. The ``.parquet`` extension is
            conventional. Any parent directory must exist. The file is
            written to a hidden sibling and renamed into place, so a
            failed write never leaves a partial file or clobbers an
            existing one.
        schema_version: Value written to the reserved
            ``_schema_version`` column. Defaults to
            `SCHEMA_VERSION_CURRENT` (today: 1).
        write_covering_bbox: Emit the per-row ``bbox`` covering struct
            that GeoParquet 1.1 readers (DuckDB, geopandas ≥0.14) use
            for predicate pushdown. Default True; turn off only if a
            downstream consumer chokes on 1.1.
        partition_by: Optional Hive partition columns for directory
            output. Built-in ``"year"``, ``"month"``, and ``"day"`` are
            derived from ``start_time``. Rows are streamed via
            `gdf.itertuples` (much faster than `iterrows` on large
            catalogs) and routed through `write_partitioned_rows`; an
            existing directory keeps every entry the writer does not
            own (see `write_partitioned_rows`).
    """
    gdf = catalog.gdf.copy()
    if gdf.geometry.name != "geometry":
        # `geometry` is the catalog schema's reserved name; the DuckDB
        # backend and every reader look for it.
        gdf = gdf.rename_geometry("geometry")
    if isinstance(gdf.index, pd.IntervalIndex):
        gdf["start_time"] = gdf.index.left
        gdf["end_time"] = gdf.index.right
        gdf = gdf.reset_index(drop=True)
    if partition_by is not None:
        from geocatalog._src.storage.streaming import write_partitioned_rows

        # `itertuples(index=False)` is ~10-50x faster than `iterrows()` on
        # wide catalogs (`iterrows` materialises a `pd.Series` per row).
        # Access columns by positional index — attribute access via
        # `row.<colname>` chokes on names like ``eo:cloud_cover`` that
        # aren't valid Python identifiers (pandas would silently rename
        # them to ``_0``/etc.).
        columns = list(gdf.columns)
        rows = (
            dict(zip(columns, tup, strict=True))
            for tup in gdf.itertuples(index=False, name=None)
        )
        write_partitioned_rows(
            rows,
            out_path=out_path,
            crs=gdf.crs,
            kind=catalog.kind,
            partition_by=partition_by,
            schema_version=schema_version,
            write_bbox=write_covering_bbox,
            replace=True,
        )
        return
    gdf["_backend"] = catalog.kind
    gdf["_schema_version"] = schema_version
    with _staged_path(Path(out_path)) as tmp:
        gdf.to_parquet(tmp, write_covering_bbox=write_covering_bbox)


@renamed_kwargs(path="source", backend="kind")
def from_geoparquet(
    source: str | Path,
    *,
    kind: CatalogKind | None = None,
    strict: bool = False,
    retries: int = 3,
    storage_options: dict[str, Any] | None = None,
) -> InMemoryGeoCatalog:
    """Load a GeoParquet file, or a directory of them, into an `InMemoryGeoCatalog`.

    Inverse of `to_geoparquet`: rebuilds the `IntervalIndex` from
    ``start_time`` / ``end_time`` columns and recovers the `kind` from
    the reserved ``_backend`` column. Externally produced files (no
    ``_backend`` column) default to kind ``"raster"`` — adjust
    on the returned catalog if that's wrong.

    The reserved ``_schema_version`` column drives forward migration
    (see `SCHEMA_VERSION_CURRENT` and `_MIGRATIONS`):

    - ``v_artifact == v_current``: load directly.
    - ``v_artifact <  v_current``: chain forward migrations transparently.
    - ``v_artifact >  v_current``: raise `CatalogSchemaError` — the
      reader is older than the writer and needs upgrading.

    Args:
        source: Path to a GeoParquet file produced by `to_geoparquet`,
            DuckDB's ``COPY ... TO``, or any GeoParquet 1.x writer. A local
            directory (``to_geoparquet(..., partition_by=...)``) is read as
            all the shards under it.
        kind: Kind override (loader dispatch). ``None`` reads the
            reserved ``_backend`` column; an explicit value skips tag
            recovery entirely (no warning, no strict raise).
        strict: If ``True`` and neither ``kind=`` nor a ``_backend``
            column is available, raise `CatalogMetadataError` instead of
            defaulting to ``"raster"`` with a warning.
        retries: Number of retries for transient remote I/O failures.
            ``0`` disables retry/backoff.
        storage_options: obstore store options for cloud/HTTP URIs
            (e.g. ``{"skip_signature": True}`` for a public bucket), over
            the credentials registered in `geocloud.credentials`. Remote
            reads go through `geocloud.fs` (the ``[cloud]`` extra).

    Returns:
        An `InMemoryGeoCatalog` with the same rows, CRS, and (where
        recoverable) kind as the source.

    Raises:
        FileNotFoundError: ``source`` is a directory without ``.parquet`` files.
        CatalogSchemaError: If the artifact's `_schema_version` exceeds
            `SCHEMA_VERSION_CURRENT`.
        CatalogMetadataError: ``strict=True`` and the artifact has no
            ``_backend`` column (and no ``kind=`` override).
    """
    # Read the version *first* via a column-selective parquet load so
    # we can reject a v_future / multi-version artifact before paying
    # for the full read.
    v_artifact = retry_transient_io(
        _read_schema_version,
        source,
        storage_options=storage_options,
        retries=retries,
    )
    resolved = _resolve_uri(source, storage_options=storage_options)
    read = (
        _read_shards
        if isinstance(resolved, str | Path) and Path(resolved).is_dir()
        else gpd.read_parquet
    )
    try:
        gdf = retry_transient_io(read, resolved, retries=retries)
    finally:
        _close_resolved_uri(resolved)
    backend_col = gdf.pop("_backend") if "_backend" in gdf.columns else None
    if "_schema_version" in gdf.columns:
        gdf = gdf.drop(columns=["_schema_version"])
    check_schema_versions(
        Path(source),
        v_artifact,
        v_artifact,
        reader=SCHEMA_VERSION_CURRENT,
        can_migrate=True,
    )
    if v_artifact < SCHEMA_VERSION_CURRENT:
        gdf = _apply_migrations(gdf, from_version=v_artifact)
    # Parquet hands `list<string>` back as numpy arrays; the state columns
    # get the same Python types every builder writes.
    gdf = coerce_state_columns(gdf)
    if "start_time" in gdf.columns and "end_time" in gdf.columns:
        idx = pd.IntervalIndex.from_arrays(
            gdf.pop("start_time"),
            gdf.pop("end_time"),
            closed="both",
            name="datetime",
        )
        gdf = gdf.set_index(idx)
    if kind is None:
        if backend_col is not None and len(backend_col) > 0:
            kind = backend_col.iloc[0]
        elif strict:
            raise CatalogMetadataError(
                f"{Path(source)} is missing the reserved '_backend' column. "
                "Pass kind=... explicitly, or write the catalog via "
                "geocatalog's to_geoparquet first."
            )
        else:
            log.warning(
                "opened {!r}: no _backend column found; defaulting to "
                "kind='raster'. Pass kind=... explicitly to silence.",
                str(source),
            )
            kind = "raster"
    return InMemoryGeoCatalog(gdf, kind=kind)


def migrate_geoparquet(source: str | Path, *, to_version: int) -> int:
    """Read ``source``, migrate it to ``to_version``, write back in-place.

    A thin file-level wrapper over `from_geoparquet` + `to_geoparquet`
    used by the ``geocatalog migrate`` CLI. The new version is written
    to a sibling temp file and renamed over ``source``, so a crash
    mid-migration leaves the original intact. The artifact is rewritten
    only if the migration actually changed the version, so calling
    twice is idempotent.

    Args:
        source: GeoParquet file to migrate. Rewritten in-place.
        to_version: Target version. Must equal `SCHEMA_VERSION_CURRENT`
            today (forward-only migrations); kept as an explicit
            parameter so future versions can target a pinned schema.

    Returns:
        The artifact's `_schema_version` *before* the migration. Equal
        to ``to_version`` for already-current files.

    Raises:
        CatalogSchemaError: If ``to_version`` differs from
            `SCHEMA_VERSION_CURRENT`.
    """
    if to_version != SCHEMA_VERSION_CURRENT:
        raise CatalogSchemaError(
            f"migrate target v{to_version} differs from reader "
            f"v{SCHEMA_VERSION_CURRENT}; only forward migrations to the "
            "current version are supported."
        )
    path = Path(source)
    # Cheap version probe via column-selective parquet read — avoids
    # materialising the full gdf just to decide we don't need to.
    from_version = _read_schema_version(path)
    if from_version == to_version:
        return from_version
    cat = from_geoparquet(path)
    to_geoparquet(cat, path, schema_version=to_version)
    return from_version
