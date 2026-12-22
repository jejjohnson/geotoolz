"""`GeoCatalog` Protocol — the catalog contract.

A *geocatalog* is a queryable spatiotemporal index over geospatial
files. Each row records the file's bbox, time interval, CRS, and path.
Given a query like "files overlapping AOI X between dates Y and Z," the
catalog returns the matching rows fast without opening any file.

This Protocol is what downstream callers depend on. Three backends
implement it (`InMemoryGeoCatalog`, `DuckDBGeoCatalog` and
`IcechunkGeoCatalog`); new backends can join without touching consumers.
"""

from __future__ import annotations

import dataclasses
import datetime
import inspect
import warnings
from collections.abc import Iterator, Mapping, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import pandas as pd

from geocatalog._src._schema import (
    INTERNAL_COLUMNS as INTERNAL_COLUMNS,
    RESERVED_COLUMNS as RESERVED_COLUMNS,
    CatalogKind,
    is_state_frame,
    state_parents,
    state_text,
)
from geocatalog._src.utils.timeutil import to_naive_utc


if TYPE_CHECKING:
    import geoarray
    import geopandas as gpd
    import pyproj
    import shapely.geometry.base
    import xarray as xr

    from geocatalog._src.geoslice import GeoSlice


class GeoCatalogError(Exception):
    """Base class of the errors about a catalog's state or its artifacts.

    A closed catalog, unreadable metadata, an unsupported schema version.
    Invalid *arguments* (an unknown ``kind`` or ``engine``, malformed
    ``bounds``) raise the builtin `ValueError` / `TypeError`, and an
    unparsable CRS raises ``pyproj.exceptions.CRSError``, so catch those
    as well when you want every failure. Each subclass also derives from
    the builtin a caller would have caught before the hierarchy existed
    (`ValueError`, `RuntimeError`), so ``except ValueError`` keeps working.
    """


class CatalogClosedError(GeoCatalogError, RuntimeError):
    """A catalog was used after its connection was closed.

    Raised by `DuckDBGeoCatalog` (and every catalog derived from it by
    ``query`` / ``filter``) after ``close()``. The DuckDB backend raises
    a subclass that also derives from ``duckdb.ConnectionException``,
    which is what it raised before this class existed.
    """


class CatalogMetadataError(GeoCatalogError, ValueError):
    """A catalog artifact's metadata could not be read or is missing.

    Raised by the `strict=True` mode of the catalog `open` entry points
    when a GeoParquet artifact lacks the reserved ``_backend`` column,
    carries unreadable/malformed ``geo`` metadata, or its CRS cannot be
    parsed — instead of the default behaviour of logging a warning and
    falling back (``kind="raster"`` / ``crs="EPSG:4326"``).
    """


class CatalogSchemaError(GeoCatalogError, ValueError):
    """A GeoParquet artifact has a `_schema_version` the reader can't load.

    Raised when ``_schema_version`` exceeds `SCHEMA_VERSION_CURRENT` (the
    reader is older than the writer), or when a forward migration is
    missing for an older artifact. The message identifies the artifact's
    version and the reader's version so the user can decide whether to
    upgrade the library or run ``geocatalog migrate``.
    """


class CatalogConflictError(GeoCatalogError, RuntimeError):
    """A write lost to another one: the same key, or the same group, twice.

    Raised by a `CatalogTransaction`. Nothing of the losing transaction is
    written.
    """


@dataclasses.dataclass(frozen=True)
class CatalogRow:
    """Backend-neutral view of a single catalog row.

    Yielded by `GeoCatalog.iter_rows`; consumed by loaders and the
    `geopatcher` bridge. The dataclass exists so streaming code
    (DuckDB cursors, on-disk shards) can hand rows downstream without
    callers caring whether the row came from a `gpd.GeoDataFrame` or a
    SQL relation.

    Attributes:
        filepath: Path or URI of the indexed file. The loader resolves
            this with the configured reader class.
        geometry: Footprint polygon (or multipolygon) in ``crs`` units.
            Already decoded from WKB for DuckDB-backed catalogs.
        interval: Time window for the row, ``closed='both'``.
        crs: Coordinate reference of ``geometry``.
        extras: Backend-specific metadata (``layer``, ``data_vars``,
            ``time_var``, …). Empty dict for rows that carry no extras.
    """

    filepath: str
    geometry: shapely.geometry.base.BaseGeometry
    interval: pd.Interval
    crs: pyproj.CRS
    extras: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def state(self) -> StateFields | None:
        """The row's model-state fields, typed; ``None`` for a non-state row.

        A row is a state row when it has a ``run_time`` extra
        (`is_state_frame`). Reads the reserved state columns out of
        ``extras``, with nulls as ``None`` whatever the backend returned
        (``NaN``, ``NaT``, a numpy array for ``parents``).
        """
        if not is_state_frame(self.extras):
            return None
        get = self.extras.get
        run_time = get("run_time")
        run_ts = (
            None if run_time is None or pd.isna(run_time) else pd.Timestamp(run_time)
        )
        return StateFields(
            kind=state_text(get("kind")),
            run_time=None if run_ts is None else to_naive_utc(run_ts),
            member=state_text(get("member")),
            producer=state_text(get("producer")),
            parents=tuple(state_parents(get("parents")) or ()),
        )


@dataclasses.dataclass(frozen=True)
class StateFields:
    """The model-state fields of one catalog row (`CatalogRow.state`).

    Attributes:
        kind: ``"analysis"``, ``"forecast"`` or ``"reanalysis"``, or
            ``None`` when the file did not say.
        run_time: The run's initialisation time (naive UTC), or ``None``.
        member: The ensemble member as text (``"0"``, ``"r1i1p1f1"``), or
            ``None`` for a deterministic run.
        producer: What made the state (a pipeline hash, a model id), or
            ``None``.
        parents: URIs of the states this one was computed from; empty
            when none are recorded.

    Example:
        >>> row = next(catalog.iter_rows())
        >>> row.state.run_time, row.state.member
        (Timestamp('2026-01-02 00:00:00'), '0')
    """

    kind: str | None
    run_time: pd.Timestamp | None
    member: str | None
    producer: str | None
    parents: tuple[str, ...] = ()


class _GeoCatalogMeta(type(Protocol)):  # type: ignore[misc]
    """Runtime check that still accepts a catalog spelling ``kind`` as ``backend``.

    Third-party catalogs written against the previous protocol expose
    ``backend``; for one minor release they still pass
    ``isinstance(obj, GeoCatalog)``, with a `DeprecationWarning`.
    """

    def __instancecheck__(cls, instance: Any) -> bool:
        if super().__instancecheck__(instance):
            return True

        # Static lookups, like the protocol check itself: `hasattr` would
        # run properties (a lazy `gdf` could materialise the catalog).
        def present(name: str) -> bool:
            try:
                inspect.getattr_static(instance, name)
            except AttributeError:
                return False
            return True

        if cls.__name__ != "GeoCatalog" or not present("backend"):
            return False
        required = set(getattr(cls, "__protocol_attrs__", ())) - {"kind"}
        if not all(present(name) for name in required):
            return False
        warnings.warn(
            f"{type(instance).__name__}: a GeoCatalog exposing `backend` instead "
            "of `kind` is deprecated; rename the attribute to `kind`. The old "
            "name will be removed in the next minor release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return True


@runtime_checkable
class GeoCatalog(Protocol, metaclass=_GeoCatalogMeta):
    """A queryable spatiotemporal index over geospatial files.

    Implementations carry a backend-specific store (in-memory
    GeoDataFrame; DuckDB+GeoParquet; future others) but expose the same
    query / intersect / union / iter-slices surface. Downstream code
    (loaders, the patch bridge, training loops) targets this Protocol,
    not a concrete class, so swapping the backend never touches the
    consumer.

    Attributes:
        gdf: A `geopandas.GeoDataFrame` view of the catalog rows. For
            in-memory backends this is the canonical store; for
            out-of-core backends it's a materialised view of the rows
            most recently queried. Always non-None; may be empty. The
            geometry column is in CRS units; the row index is a
            ``pd.IntervalIndex`` (``closed='both'``) over the time axis.
        kind: One of ``"raster"``, ``"xarray"``, ``"vector"`` — the
            kind of data indexed. Drives the dispatching choice in the
            loaders (`load_raster`, `load_xarray`, `load_vector`).
        crs: The catalog CRS as a ``pyproj.CRS``. Footprints and
            ``total_bounds`` are in its units. Reading it never
            materialises rows.
    """

    gdf: gpd.GeoDataFrame
    kind: CatalogKind
    crs: pyproj.CRS

    def query(
        self,
        slice_: GeoSlice | None = None,
        *,
        bounds: tuple[float, float, float, float] | None = None,
        crs: Any | None = None,
        time: tuple[Any, Any] | pd.Interval | None = None,
    ) -> GeoCatalog:
        """Spatial + temporal filter — return rows overlapping the query.

        Two call shapes are supported: pass a `GeoSlice` (carries bounds,
        time, and CRS together), or pass the parts. Bounds in a non-
        catalog CRS are reprojected internally so an AOI in the wrong
        CRS doesn't silently match zero rows.

        Args:
            slice_: A `GeoSlice` whose bbox + interval drive the filter.
                Mutually exclusive with the keyword args.
            bounds: ``(xmin, ymin, xmax, ymax)`` in ``crs`` units.
            crs: CRS of ``bounds``; defaults to the catalog CRS if
                ``None``.
            time: Either a ``(start, end)`` pair (`pd.Timestamp`-like)
                or a `pd.Interval`. ``None`` skips the temporal filter.

        Returns:
            A new catalog of the same backend tag containing only the
            matching rows. May be empty.

        Raises:
            TypeError: If both ``slice_`` and any of (``bounds``,
                ``time``) are passed.
        """
        ...

    def intersect(self, other: GeoCatalog, *, spatial_only: bool = False) -> GeoCatalog:
        """Cross-catalog AND — pair rows by spatial (+ temporal) overlap.

        For each pair of rows whose footprints intersect, the result
        contains one row with the clipped intersection footprint and the
        intersected time interval. Pairs with disjoint intervals are
        dropped unless ``spatial_only=True``.

        Args:
            other: The catalog to pair against. May use a different
                backend; reprojection to ``self``'s CRS happens
                internally if needed.
            spatial_only: If True, ignore the temporal axis. The right
                tool for pairing imagery with static labels (DEMs,
                land-cover maps) that have no meaningful time interval.

        Returns:
            A new catalog with ``self``'s backend tag — the result
            indexes the same kind of file as ``self``, just constrained
            to footprints where ``other`` agrees. May be empty.
        """
        ...

    def union(self, other: GeoCatalog) -> GeoCatalog:
        """Cross-catalog OR — concatenate rows.

        Useful when you want to treat two sensors as one virtual dataset
        (Landsat 7 + Landsat 8 for a long time series; S2A + S2B for
        better revisit). ``other`` is reprojected into ``self.crs`` if
        the CRSs differ; the result's backend tag is ``self``'s.
        Backend tags are *not* checked — unioning a raster catalog with
        a vector one will not raise, but the downstream loader you
        eventually call will reject the mismatch.

        Args:
            other: Catalog to concatenate. CRS is auto-reprojected.

        Returns:
            A new catalog containing every row of ``self`` followed by
            every (possibly reprojected) row of ``other``. No dedup is
            performed — call `query` afterwards if you want to filter.
        """
        ...

    def iter_rows(self, *, batch_size: int = 1024) -> Iterator[CatalogRow]:
        """Yield rows as backend-neutral `CatalogRow` instances.

        Consumed by loaders, the sampler, and the `geopatcher`
        bridge. Backends should stream — for the DuckDB backend this
        fetches in batches of ``batch_size``; the in-memory backend
        ignores ``batch_size`` and iterates the underlying gdf.

        Args:
            batch_size: Rows per fetch for streaming backends. Default
                1024. In-memory backends ignore this.

        Yields:
            `CatalogRow` instances in catalog order. Order is stable for
            in-memory backends; out-of-core backends should document
            their ordering explicitly.
        """
        ...

    def iter_slices(self, *, resolution: tuple[float, float]) -> Iterator[GeoSlice]:
        """Yield one `GeoSlice` per catalog row at the given resolution.

        Each row's footprint becomes the slice's bbox; the row's
        IntervalIndex entry becomes its interval. The slices are the
        unit of work consumed by loaders and the `CatalogDomain` bridge
        — emit them lazily so callers can short-circuit.

        Args:
            resolution: Target ``(x_res, y_res)`` in CRS units, baked
                into every emitted slice. Drives the pixel shape a
                loader will produce.

        Yields:
            `GeoSlice` instances in row order. Order is stable for
            in-memory backends; out-of-core backends should document
            their ordering explicitly.
        """
        ...

    @property
    def total_bounds(self) -> tuple[float, float, float, float]:
        """Union bbox over all rows.

        Returns:
            ``(xmin, ymin, xmax, ymax)`` in catalog-CRS units, or four
            NaNs if the catalog is empty.
        """
        ...

    @property
    def temporal_extent(self) -> pd.Interval | None:
        """Tightest interval that contains every row's time window.

        Returns:
            A ``pd.Interval(closed='both')`` from ``min(start_times)``
            to ``max(end_times)``, or ``None`` for an empty catalog.
        """
        ...

    def __len__(self) -> int:
        """Number of rows in the catalog."""
        ...

    def get_config(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary — for logging / reproducibility audits.

        The exact shape is backend-specific but always includes the
        backend tag, the row count, and the catalog CRS so two catalogs
        can be compared at a glance.
        """
        ...


@runtime_checkable
class GeoCatalogWriter(Protocol):
    """A catalog that takes new rows for files that already exist.

    `DuckDBGeoCatalog` implements it for a partitioned GeoParquet archive. It
    promises nothing about the files themselves; a backend that stores the
    data too offers a `CatalogTransaction` instead.
    """

    def append(self, rows: Sequence[CatalogRow]) -> None:
        """Add rows. One whose ``filepath`` is already indexed is skipped."""
        ...


@runtime_checkable
class CatalogTransaction(Protocol):
    """Carriers and their rows, visible together after one commit.

    From `IcechunkGeoCatalog.transaction`, the one backend that can make a
    write atomic. Leaving the ``with`` block commits; an exception inside it
    discards everything, and the branch stays where it was.
    """

    @property
    def snapshot(self) -> str | None:
        """The snapshot the commit made; ``None`` before it."""
        ...

    def put(
        self,
        key: str,
        carrier: geoarray.GeoArray,
        row: Mapping[str, Any],
        *,
        stamp: Mapping[str, str] | None = None,
    ) -> str:
        """Write one carrier and its row.

        The footprint, the native CRS and the lookup cells are computed from
        the carrier. If the write fails, the group is removed again.

        Args:
            key: The new group's path, under ``scenes/``, ``products/`` or
                ``cubes/``: ``"products/mf/S2A_20260603"``.
            carrier: The array, on its own grid.
            row: ``kind``, ``start_time`` and ``end_time`` (required),
                ``parent`` (the source row's ``filepath``) and any extras.
            stamp: What produced the carrier, as flat attributes such as
                ``pipekit:pipeline_hash``; stored with the extras.

        Returns:
            The key, for `uri`.

        Raises:
            CatalogConflictError: The key exists on the branch.
            CollectionSchemaError: The row does not fit the schema.
            ValueError: The key is not under one of the three groups, or is
                inside another row's group.
        """
        ...

    def put_virtual(
        self,
        key: str,
        dataset: xr.Dataset,
        row: Mapping[str, Any],
        *,
        modified: datetime.datetime,
        stamp: Mapping[str, str] | None = None,
    ) -> str:
        """Write one row on references to a file's tiles, as `put` does on pixels.

        `geocatalog.build.ingest_virtual` makes the dataset from a file and
        calls this; use it directly for a format VirtualiZarr reads and that
        does not.

        Args:
            key: As in `put`.
            dataset: From ``virtualizarr.open_virtual_dataset``, with a
                georeference ``GeoArray.from_xarray`` reads. The repository's
                config needs a container for its files.
            row: As in `put`.
            modified: When the file was last modified. A read fails if the
                file is newer.
            stamp: As in `put`.

        Returns:
            The key, for `uri`.

        Raises:
            CatalogConflictError: The key exists on the branch.
            CollectionSchemaError: The row does not fit the schema, or the
                dataset has no array on a grid.
        """
        ...

    def uri(self, key: str) -> str:
        """The ``filepath`` of the row at ``key``, once committed."""
        ...

    def commit(self) -> str:
        """Commit now, and return the snapshot id.

        With nothing to write there is no new snapshot, and the branch's is
        returned.

        Raises:
            CatalogConflictError: Another writer committed one of these keys,
                or created one of their parent groups, since the transaction
                began.
        """
        ...

    def __enter__(self) -> CatalogTransaction: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...
