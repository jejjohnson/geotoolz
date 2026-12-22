"""Groups with rows, written straight into a repository (no transaction)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from geocatalog._src.backends.icechunk.row import encode_row
from geocatalog._src.backends.icechunk.schema import ROW_ATTR
from geocatalog.build import CollectionSchema


def commit_rows(
    repo: Any,
    schema: CollectionSchema,
    rows: Mapping[str, tuple[Any, dict[str, Any]]],
    *,
    message: str = "rows",
) -> str:
    """Commit one group per ``path: (footprint, row)`` and return the snapshot."""
    import zarr

    session = repo.writable_session("main")
    for path, (footprint, row) in rows.items():
        group = zarr.open_group(session.store, path=path, mode="a")
        group.create_array("band_data", shape=(2, 2), dtype="f4")
        group.attrs[ROW_ATTR] = encode_row(
            row, footprint=footprint, crs="EPSG:32613", schema=schema
        )
    return session.commit(message)
