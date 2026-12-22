"""How the rows of an Icechunk collection are found at a snapshot.

A strategy returns candidate rows, a superset of the ones a selection keeps;
`Selection.refine` then tests them exactly, whatever the strategy (D16, D22
of ``docs/catalog/design/icechunk3-collections.md``).
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from geocatalog._src._extras import require_extra
from geocatalog._src.backends.icechunk.row import decode_row
from geocatalog._src.backends.icechunk.schema import ROW_ATTR
from geocatalog._src.backends.icechunk.selection import Selection
from geocatalog._src.base import CatalogRow


if TYPE_CHECKING:
    import icechunk


ROOTS = ("scenes", "products", "cubes")
"""The top-level groups whose descendants may carry a row."""


class RowIndex(Protocol):
    """Finds the candidate rows of a selection at one snapshot."""

    def candidates(self, selection: Selection) -> Sequence[CatalogRow]:
        """Every row ``selection`` keeps, and possibly some it does not."""
        ...


class WalkRowIndex:
    """Reads every group's row once and offers all of them (Icechunk 2).

    A snapshot never changes, so the rows are kept after the first read. That
    read visits every node: about 1.5 s for 1 000 groups of three arrays.

    Args:
        repo: The open repository.
        uri: Its location, which the rows' ``filepath`` repeats.
        snapshot: The snapshot id to read.
    """

    def __init__(self, repo: icechunk.Repository, uri: str, snapshot: str) -> None:
        self._repo = repo
        self._uri = uri
        self._snapshot = snapshot

    def candidates(self, selection: Selection) -> Sequence[CatalogRow]:
        """Every row of the snapshot, whatever the selection."""
        del selection
        return self._rows

    @functools.cached_property
    def _rows(self) -> list[CatalogRow]:
        zarr = require_extra("zarr", "icechunk", feature="An Icechunk catalog")
        session = self._repo.readonly_session(snapshot_id=self._snapshot)
        root = zarr.open_group(session.store, mode="r")
        attrs = {
            f"{top}/{path}": node.attrs[ROW_ATTR]
            for top in ROOTS
            if top in root
            for path, node in root[top].members(max_depth=None)
            if isinstance(node, zarr.Group) and ROW_ATTR in node.attrs
        }
        return [
            decode_row(
                attrs[path],
                filepath=f"icechunk://{self._uri}@{self._snapshot}/{path}",
            )
            for path in sorted(attrs)
        ]


__all__ = ["ROOTS", "RowIndex", "WalkRowIndex"]
