"""`IcechunkGeoCatalog` — the rows of an Icechunk collection at one snapshot."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import pandas as pd
import pyproj

from geocatalog._src._extras import require_extra
from geocatalog._src._schema import CatalogKind
from geocatalog._src.backends.icechunk.index import RowIndex, WalkRowIndex
from geocatalog._src.backends.icechunk.pinned import PinnedQuery
from geocatalog._src.backends.icechunk.schema import (
    SCHEMA_ATTR,
    CollectionSchema,
    CollectionSchemaError,
)
from geocatalog._src.backends.icechunk.selection import Selection, rows_frame
from geocatalog._src.backends.icechunk.transaction import IcechunkTransaction
from geocatalog._src.backends.memory import InMemoryGeoCatalog
from geocatalog._src.base import CatalogRow, CatalogTransaction, GeoCatalog
from geocatalog._src.geoslice import GeoSlice


if TYPE_CHECKING:
    import geopandas as gpd
    import icechunk


_FEATURE = "An Icechunk catalog"


@dataclasses.dataclass(frozen=True, eq=False)
class IcechunkGeoCatalog:
    """An Icechunk collection read at one snapshot.

    An Icechunk repository is a versioned Zarr store: every commit makes a
    snapshot that never changes. Each group of the collection carries its own
    catalog row, so a catalog opened at a snapshot returns the same rows, and
    the rows name the same bytes, however much is added later.

    Open one with `geocatalog.open_catalog` or `IcechunkGeoCatalog.open`; the
    constructor is for this package. Footprints are in EPSG:4326, and a row's
    own CRS is its ``native_crs`` extra. Rows are read on first use and come
    in the order of their group paths.

    Attributes:
        repo: The open ``icechunk.Repository``.
        uri: Where the repository is.
        snapshot: The snapshot id every row is read at and names.
        schema: The collection's cell size, longest interval and fields.
        selections: The queries applied so far, all of which a row satisfies.

    Examples:
        >>> from geocatalog.build import CollectionSchema, create_collection
        >>> repo = create_collection(
        ...     "memory://icechunk-catalog-doc", CollectionSchema(cell_degrees=1.0)
        ... )
        >>> catalog = IcechunkGeoCatalog.open("memory://icechunk-catalog-doc")
        >>> len(catalog), catalog.snapshot == repo.lookup_branch("main")
        (0, True)
    """

    repo: icechunk.Repository
    uri: str
    snapshot: str
    schema: CollectionSchema
    selections: tuple[Selection, ...] = ()
    _index: RowIndex = dataclasses.field(kw_only=True, repr=False)

    kind: ClassVar[CatalogKind] = "raster"

    @classmethod
    def open(cls, uri: str, ref: str | None = None) -> IcechunkGeoCatalog:
        """Open a collection at a branch, a tag or a snapshot id.

        Args:
            uri: The repository's location (``s3://``, ``gs://``, ``az://``, a
                local path or ``memory://<name>``), read with the credentials
                `geocloud.credentials` holds; or ``icechunk://<location>@<ref>``.
            ref: What to read; ``None`` means the URI's ref, else ``main``. A
                branch is resolved to its snapshot now, once.

        Raises:
            KeyError: ``ref`` names nothing in the repository.
            ValueError: ``uri`` names a group, or has an ``@`` in the location.
            CollectionSchemaError: The repository is not a collection.
            ImportError: The ``[icechunk]`` extra is not installed.
        """
        require_extra("icechunk", "icechunk", feature=_FEATURE)
        cloud = require_extra("geocloud.icechunk", "icechunk", feature=_FEATURE)
        if uri.startswith("icechunk://"):
            named, group = cloud.parse_uri(uri)
            if group:
                raise ValueError(
                    f"{uri} names a group; open the collection, "
                    f"icechunk://{named.uri}@{named.ref}"
                )
            uri, ref = named.uri, ref or named.ref
        if "@" in uri:
            raise ValueError(
                f"{uri}: a collection's location cannot contain '@', which "
                "separates the ref in its rows' icechunk:// URIs"
            )
        return cls._at(cloud.open_repo(uri), uri, ref)

    @classmethod
    def _at(
        cls,
        repo: icechunk.Repository,
        uri: str,
        ref: str | None,
        selections: tuple[Selection, ...] = (),
    ) -> IcechunkGeoCatalog:
        zarr = require_extra("zarr", "icechunk", feature=_FEATURE)
        cloud = require_extra("geocloud.icechunk", "icechunk", feature=_FEATURE)
        snapshot = cloud.resolve(repo, ref)
        store = repo.readonly_session(snapshot_id=snapshot).store
        try:
            attrs = zarr.open_group(store, mode="r").attrs[SCHEMA_ATTR]
        except (FileNotFoundError, KeyError) as exc:
            raise CollectionSchemaError(
                f"{uri} at {snapshot} has no {SCHEMA_ATTR}: it is not a "
                "collection. Make one with geocatalog.build.create_collection."
            ) from exc
        return cls(
            repo,
            uri,
            snapshot,
            CollectionSchema.from_attrs(attrs),
            selections,
            _index=WalkRowIndex(repo, uri, snapshot),
        )

    def at(self, ref: str) -> IcechunkGeoCatalog:
        """The same collection and queries at another branch, tag or snapshot id.

        Raises:
            KeyError: ``ref`` names nothing in the repository.
        """
        return self._at(self.repo, self.uri, ref, self.selections)

    def transaction(self, *, branch: str = "main", message: str) -> CatalogTransaction:
        """Write carriers and their rows, visible together after one commit.

        Args:
            branch: The branch to commit to. A new name makes the branch, at
                this catalog's snapshot; a transaction always writes on top of
                the branch's head. The new branch stays if the transaction
                is discarded.
            message: The commit message.

        Returns:
            A `CatalogTransaction`, to use in a ``with`` block. This catalog
            stays at its snapshot; read the result with ``at``.

        Examples:
            >>> import numpy as np
            >>> from geoarray import GeoArray
            >>> from geocatalog.build import CollectionSchema, create_collection
            >>> uri = "memory://icechunk-transaction-doc"
            >>> repo = create_collection(uri, CollectionSchema(cell_degrees=1.0))
            >>> catalog = IcechunkGeoCatalog.open(uri)
            >>> grid = (20.0, 0.0, 600000.0, 0.0, -20.0, 3550000.0)
            >>> scene = GeoArray(np.zeros((1, 8, 8)), grid, 32613, dims="band y x")
            >>> june_3 = "2026-06-03T17:45:21"
            >>> with catalog.transaction(message="One scene") as txn:
            ...     key = txn.put(
            ...         "scenes/S2A_20260603",
            ...         scene,
            ...         {"kind": "scene", "start_time": june_3, "end_time": june_3},
            ...     )
            >>> len(catalog), len(catalog.at(txn.snapshot))
            (0, 1)
        """
        if branch not in self.repo.list_branches():
            self.repo.create_branch(branch, self.snapshot)
        return IcechunkTransaction(
            self.repo, self.uri, self.schema, branch=branch, message=message
        )

    def tag(self, name: str, snapshot_id: str) -> None:
        """Give a snapshot a permanent name, to open or cite it by.

        Raises:
            icechunk.AlreadyExistsError: The name was used before; a tag never
                moves.
        """
        self.repo.create_tag(name, snapshot_id)

    def query(
        self,
        slice_: GeoSlice | None = None,
        *,
        bounds: tuple[float, float, float, float] | None = None,
        crs: Any | None = None,
        time: tuple[Any, Any] | pd.Interval | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> IcechunkGeoCatalog:
        """The rows that overlap a box and an interval and match field filters.

        Args:
            slice_: A `GeoSlice` with the box, its CRS and the interval; or
                pass those as ``bounds``, ``crs`` and ``time``.
            bounds: ``(xmin, ymin, xmax, ymax)`` in ``crs`` units.
            crs: CRS of ``bounds``; EPSG:4326 when ``None``.
            time: A ``(start, end)`` pair or a `pd.Interval`, closed.
            where: Filters on ``kind`` and the fields the schema declares:
                ``{"algo": "mf"}`` for a value, ``{"eo:cloud_cover": (None,
                20.0)}`` for a range lo ≤ v < hi, ``None`` leaving an end
                open. A row without the field does not match.

        Returns:
            A catalog at the same snapshot. Queries chain: each narrows the
            last.

        Raises:
            TypeError: Both ``slice_`` and any of its parts are given.
            CollectionSchemaError: ``where`` names an undeclared field, or a
                value of the wrong type.

        Examples:
            >>> from geocatalog.build import CollectionSchema, create_collection
            >>> repo = create_collection(
            ...     "memory://icechunk-query-doc",
            ...     CollectionSchema(cell_degrees=1.0, fields={"algo": "string"}),
            ... )
            >>> catalog = IcechunkGeoCatalog.open("memory://icechunk-query-doc")
            >>> permian = (-104.5, 30.5, -101.0, 33.5)
            >>> len(catalog.query(bounds=permian, where={"algo": "mf"}))
            0
        """
        selection = Selection.of(
            slice_, bounds=bounds, crs=crs, time=time, where=where, schema=self.schema
        )
        return dataclasses.replace(self, selections=(*self.selections, selection))

    def pin(
        self, slice_: GeoSlice | None = None, *, where: Mapping[str, Any] | None = None
    ) -> PinnedQuery:
        """These queries and this snapshot, as the definition of a dataset.

        ``slice_`` and ``where`` narrow it as in `query`, whose other
        arguments go there: ``catalog.query(bounds=…).pin()``.

        Raises:
            CollectionSchemaError: ``where`` does not fit the schema.
        """
        catalog = self
        if slice_ is not None or where:
            catalog = self.query(slice_, where=where)
        return PinnedQuery(self.uri, self.snapshot, catalog.selections)

    @functools.cached_property
    def _rows(self) -> list[CatalogRow]:
        first, *rest = self.selections or (Selection(),)
        rows = first.refine(self._index.candidates(first))
        for selection in rest:
            rows = selection.refine(rows)
        return rows

    @functools.cached_property
    def gdf(self) -> gpd.GeoDataFrame:
        """The rows as a GeoDataFrame, as the in-memory backend holds them.

        A field some rows lack is NaN there, so an integer one becomes
        float64; `iter_rows` gives every value as it was written.
        """
        return rows_frame(
            self._rows, columns=("kind", "native_crs", *self.schema.fields)
        )

    def materialize(self) -> InMemoryGeoCatalog:
        """The rows as an `InMemoryGeoCatalog`."""
        return InMemoryGeoCatalog(self.gdf, kind=self.kind)

    def iter_rows(self, *, batch_size: int = 1024) -> Iterator[CatalogRow]:
        """Yield the rows, each ``filepath`` naming its group at the snapshot."""
        del batch_size
        yield from self._rows

    def iter_slices(self, *, resolution: tuple[float, float]) -> Iterator[GeoSlice]:
        """One EPSG:4326 `GeoSlice` per row; see `GeoCatalog.iter_slices`."""
        return self.materialize().iter_slices(resolution=resolution)

    def intersect(
        self, other: GeoCatalog, *, spatial_only: bool = False
    ) -> InMemoryGeoCatalog:
        """Pair rows by overlap; see `GeoCatalog.intersect`. Held in memory."""
        return self.materialize().intersect(other, spatial_only=spatial_only)  # type: ignore[arg-type]

    def union(self, other: GeoCatalog) -> InMemoryGeoCatalog:
        """Concatenate rows; see `GeoCatalog.union`. Held in memory.

        Each row keeps the snapshot in its ``filepath``, so rows of two
        snapshots or two repositories stay apart.
        """
        return self.materialize().union(other)  # type: ignore[arg-type]

    def to_geoparquet(self, path: str | Path) -> None:
        """Export the rows as GeoParquet; see `geocatalog.storage.to_geoparquet`."""
        from geocatalog._src.storage.parquet import to_geoparquet

        to_geoparquet(self.materialize(), path)

    @property
    def crs(self) -> pyproj.CRS:
        """EPSG:4326, the CRS of every footprint."""
        return pyproj.CRS.from_epsg(4326)

    @property
    def total_bounds(self) -> tuple[float, float, float, float]:
        """Union bbox over the rows, in degrees; NaNs when there are none."""
        return self.materialize().total_bounds

    @property
    def temporal_extent(self) -> pd.Interval | None:
        """The tightest interval over the rows; ``None`` when there are none."""
        return self.materialize().temporal_extent

    def __len__(self) -> int:
        """Number of rows kept."""
        return len(self._rows)

    def get_config(self) -> dict[str, Any]:
        """JSON summary: kind, row count, CRS, engine, location and snapshot."""
        return {
            "kind": self.kind,
            "len": len(self),
            "crs": "EPSG:4326",
            "engine": "icechunk",
            "uri": self.uri,
            "snapshot": self.snapshot,
        }


__all__ = ["IcechunkGeoCatalog"]
