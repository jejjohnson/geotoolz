"""Writing carriers and their rows into an Icechunk collection, in one commit."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import TYPE_CHECKING, Any

import geoarray
import numpy as np
import pyproj
import shapely

from geocatalog._src._antimeridian import lonlat_polygon, wrap_to_lonlat
from geocatalog._src._extras import require_extra
from geocatalog._src._plane import horizontal_plane
from geocatalog._src.backends.icechunk.row import encode_row, row_uri
from geocatalog._src.backends.icechunk.schema import (
    ROOTS,
    ROW_ATTR,
    CollectionSchema,
    CollectionSchemaError,
)
from geocatalog._src.base import CatalogConflictError


if TYPE_CHECKING:
    import icechunk
    import xarray as xr
    from shapely.geometry.base import BaseGeometry


_FEATURE = "Writing to an Icechunk catalog"


class IcechunkTransaction:
    """A `CatalogTransaction` on one branch of a collection.

    Everything goes into one Icechunk session. Committing it moves the branch
    in one step; if another writer moved it first, the session is rebased onto
    the new head, which works whenever the two wrote different groups.

    Args:
        repo: The open repository.
        uri: Its location.
        schema: The collection's schema, which every row is checked against.
        branch: An existing branch.
        message: The commit message.
    """

    def __init__(
        self,
        repo: icechunk.Repository,
        uri: str,
        schema: CollectionSchema,
        *,
        branch: str,
        message: str,
    ) -> None:
        zarr = require_extra("zarr", "icechunk", feature=_FEATURE)
        self._cloud = require_extra("geocloud.icechunk", "icechunk", feature=_FEATURE)
        self._repo = repo
        self._uri = uri
        self._schema = schema
        self._branch = branch
        self._message = message
        self._session = repo.writable_session(branch)
        self._root = zarr.open_group(self._session.store, mode="a")
        self._keys: list[str] = []
        self._closed = False
        self._snapshot: str | None = None

    @property
    def snapshot(self) -> str | None:
        """The snapshot the commit made; ``None`` before it."""
        return self._snapshot

    def put(
        self,
        key: str,
        carrier: geoarray.GeoArray,
        row: Mapping[str, Any],
        *,
        stamp: Mapping[str, str] | None = None,
    ) -> str:
        """Write one carrier and its row; see `CatalogTransaction.put`."""
        io = require_extra("geoops.io", "icechunk", feature=_FEATURE)
        return self._put(
            key,
            lambda: _grid_place(carrier),
            _stamped(row, stamp),
            lambda key: io.WriteZarr(store=self._session.store, group=key)(carrier),
        )

    def put_virtual(
        self,
        key: str,
        dataset: xr.Dataset,
        row: Mapping[str, Any],
        *,
        modified: datetime.datetime,
        stamp: Mapping[str, str] | None = None,
    ) -> str:
        """Reference a file's tiles, with its row; see `CatalogTransaction`."""
        # An object's time has a fraction of a second, which Icechunk drops:
        # round up, or the file would look newer than its own reference.
        checksum = modified.replace(microsecond=0) + datetime.timedelta(seconds=1)
        return self._put(
            key,
            lambda: _place(dataset),
            _stamped(row, stamp),
            lambda key: dataset.vz.to_icechunk(
                self._session.store, group=key, last_updated_at=checksum
            ),
        )

    def _put(
        self,
        key: str,
        place: Callable[[], tuple[BaseGeometry, pyproj.CRS]],
        fields: Mapping[str, Any],
        write: Callable[[str], object],
    ) -> str:
        """Write a group and its row; ``place`` gives the footprint and CRS."""
        key = self._new_key(key)
        footprint, crs = place()
        encoded = encode_row(fields, footprint=footprint, crs=crs, schema=self._schema)
        parts = key.split("/")
        prefixes = ("/".join(parts[:n]) for n in range(1, len(parts) + 1))
        first_new = next(path for path in prefixes if path not in self._root)
        try:
            write(key)
            self._root[key].attrs[ROW_ATTR] = encoded
        except BaseException:
            # A caller may catch this and go on: leave no half-written group,
            # nor the parents made for it.
            if first_new in self._root:
                del self._root[first_new]
            raise
        self._keys.append(key)
        return key

    def attrs(self, key: str) -> Mapping[str, Any]:
        """The attributes of the group at ``key``, empty if there is none."""
        key = key.strip("/")
        return dict(self._root[key].attrs) if key in self._root else {}

    def uri(self, key: str) -> str:
        """The ``filepath`` of the row at ``key``, once committed.

        Raises:
            RuntimeError: Before the commit, when the snapshot has no id yet.
            KeyError: This transaction put no row at ``key``.
        """
        if self._snapshot is None:
            raise RuntimeError("a row's URI names its snapshot; commit first")
        key = key.strip("/")
        if key not in self._keys:
            raise KeyError(f"this transaction put no row at {key!r}")
        return row_uri(self._uri, self._snapshot, key)

    def commit(self) -> str:
        """Commit everything put so far; see `CatalogTransaction.commit`."""
        self._require_open()
        icechunk = require_extra("icechunk", "icechunk", feature=_FEATURE)
        if not self._session.has_uncommitted_changes:
            self._snapshot = self._session.snapshot_id
        else:
            try:
                self._snapshot = self._session.commit(
                    self._message,
                    rebase_with=self._cloud.merge_resolver(self._repo),
                    rebase_tries=1000,
                )
            except icechunk.ConflictError as exc:
                # The same session would conflict again, whatever is added.
                self._session.discard_changes()
                self._closed = True
                raise self._conflict(exc) from exc
        self._closed = True
        return self._snapshot

    def __enter__(self) -> IcechunkTransaction:
        self._require_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is not None and not self._closed:
            self._session.discard_changes()
            self._closed = True
        elif not self._closed:
            self.commit()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("this transaction is over; start another")

    def _new_key(self, key: str) -> str:
        """``key`` without outer slashes, if a row can be written there."""
        self._require_open()
        parts = key.strip("/").split("/")
        if len(parts) < 2 or parts[0] not in ROOTS or {"", ".", ".."} & {*parts}:
            raise ValueError(
                f"key {key!r}: name a group under {', '.join(f'{r}/' for r in ROOTS)}"
            )
        for depth in range(2, len(parts)):
            parent = "/".join(parts[:depth])
            if parent not in self._root:
                break
            if ROW_ATTR in self._root[parent].attrs:
                raise ValueError(f"key {key!r}: {parent} is itself a row's group")
        key = "/".join(parts)
        if key in self._root:
            raise CatalogConflictError(
                f"{key} already exists on branch {self._branch!r} of {self._uri}"
            )
        return key

    def _conflict(self, exc: Exception) -> CatalogConflictError:
        """Name the keys, or the shared parent, that two writers both made."""
        paths = [str(c.path).strip("/") for c in getattr(exc, "conflicts", None) or ()]
        where = f"branch {self._branch!r} of {self._uri}"
        keys = [
            key
            for key in self._keys
            if any(path == key or path.startswith(f"{key}/") for path in paths)
        ]
        if keys:
            return CatalogConflictError(
                f"another writer committed {', '.join(keys)} to {where}; "
                "nothing of this transaction was written"
            )
        return CatalogConflictError(
            f"another writer changed {', '.join(paths) or 'the same groups'} on "
            f"{where}; nothing of this transaction was written. If that is a "
            "parent group both writers created, run the transaction again: it "
            "exists now."
        )


def _grid_place(
    carrier: geoarray.GeoArray,
) -> tuple[BaseGeometry, pyproj.CRS]:
    """A grid's lon/lat footprint and its CRS."""
    if carrier.crs is None:
        raise CollectionSchemaError("crs: the carrier has none")
    outline = geoarray.footprint(carrier, "EPSG:4326")
    return lonlat_polygon(shapely.get_coordinates(outline).tolist()), carrier.crs


def _place(dataset: xr.Dataset) -> tuple[BaseGeometry, pyproj.CRS]:
    """A dataset's lon/lat footprint and its CRS, from its swath or its grid."""
    swath = horizontal_plane(dataset, "swath")
    if swath is None:
        return _grid_place(grid_of(dataset))
    carrier = geoarray.GeoSwath.from_xarray(swath)
    return swath_footprint(carrier.lat, carrier.lon), carrier.crs


def swath_footprint(lat: np.ndarray, lon: np.ndarray) -> BaseGeometry:
    """The convex hull of a swath's pixels in lon/lat.

    It holds every pixel, so a query never misses the swath. Pixels without
    a place (NaN, or a fill value) are left out.

    Raises:
        CollectionSchemaError: No pixel has a place, or the swath spans more
            than 180° of longitude, as one over a pole does.
    """
    placed = (np.abs(lat) <= 90) & (np.abs(lon) <= 360)
    if not placed.any():
        raise CollectionSchemaError("footprint: no pixel has a latitude and longitude")
    lat, lon = lat[placed].astype(float), lon[placed].astype(float)
    # Within 180° of the first pixel, so that a swath over 180° E is in one piece.
    lon = lon[0] + (lon - lon[0] + 180) % 360 - 180
    if np.ptp(lon) > 180:
        raise CollectionSchemaError(
            "footprint: the swath spans more than 180° of longitude"
        )
    hull = shapely.convex_hull(shapely.multipoints(np.stack([lon, lat], axis=-1)))
    return wrap_to_lonlat(hull)


def grid_of(dataset: xr.Dataset) -> geoarray.GeoArray:
    """A carrier on the dataset's grid, for its footprint; it holds no pixels.

    Raises:
        CollectionSchemaError: No variable is on a grid.
        ValueError: The grid's coordinates are irregular or contradict its
            transform.
    """
    plane = horizontal_plane(dataset)
    if plane is None:
        raise CollectionSchemaError("grid: no variable is on a y x grid")
    return geoarray.GeoArray.from_xarray(plane)


def _stamped(row: Mapping[str, Any], stamp: Mapping[str, str] | None) -> dict[str, Any]:
    clash = sorted(set(row) & set(stamp or {}))
    if clash:
        raise CollectionSchemaError(f"{clash[0]}: given by both the row and the stamp")
    return {**row, **(stamp or {})}


__all__ = ["IcechunkTransaction", "grid_of"]
