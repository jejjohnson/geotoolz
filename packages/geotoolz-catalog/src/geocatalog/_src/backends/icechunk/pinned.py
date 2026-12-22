"""A query of an Icechunk collection fixed to one snapshot, and its version."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any

from geocatalog._src._extras import require_extra
from geocatalog._src._schema import crs_config_string
from geocatalog._src.backends.icechunk.selection import Selection


@dataclasses.dataclass(frozen=True)
class PinnedQuery:
    """The rows a query keeps at one snapshot, as the definition of a dataset.

    A snapshot never changes, so (snapshot, selections) names the same groups
    for good, whatever is committed later. Get one from
    `IcechunkGeoCatalog.pin`. It holds no open store, so it can be pickled to
    a worker.

    Attributes:
        uri: Where the collection is.
        snapshot: The snapshot id σ.
        selections: The queries S, all of which a row satisfies.

    Examples:
        >>> from geocatalog.backends import IcechunkGeoCatalog
        >>> from geocatalog.build import CollectionSchema, create_collection
        >>> uri = "memory://icechunk-pinned-doc"
        >>> repo = create_collection(uri, CollectionSchema(cell_degrees=1.0))
        >>> products = IcechunkGeoCatalog.open(uri).pin(where={"kind": "product"})
        >>> products.paths(), len(products.fingerprint())
        ([], 64)
    """

    uri: str
    snapshot: str
    selections: tuple[Selection, ...] = ()

    def paths(self) -> list[str]:
        """The group path of every kept row, sorted.

        Opens the collection at the snapshot, so the answer is the same at any
        later time.
        """
        from geocatalog._src.backends.icechunk.catalog import IcechunkGeoCatalog

        cloud = require_extra("geocloud.icechunk", "icechunk", feature="A pinned query")
        catalog = dataclasses.replace(
            IcechunkGeoCatalog.open(self.uri, self.snapshot),
            selections=self.selections,
        )
        return [cloud.parse_uri(row.filepath)[1] for row in catalog.iter_rows()]

    def fingerprint(self) -> str:
        """SHA256(σ ∥ J(S)), the version of the dataset this query defines.

        J(S) is the canonical JSON of the selections as they were asked for:
        it changes when a box, its CRS, the interval or a filter does, even if
        the same rows are kept. The order of chained queries and the location
        of the repository do not enter. Pass it as the ``store_version`` of a
        geopatcher dataset.
        """
        asked = sorted({_canonical(s) for s in self.selections if s != Selection()})
        version = json.dumps([self.snapshot, *asked])
        return hashlib.sha256(version.encode()).hexdigest()


def _canonical(selection: Selection) -> str:
    """The selection as JSON, one text for each way of writing the same query."""
    box: Any = None
    if selection.bounds is not None:
        crs = "EPSG:4326" if selection.crs is None else selection.crs
        # Adding 0.0 turns -0.0 into 0.0.
        bounds = [float(edge) + 0.0 for edge in selection.bounds]
        box = [bounds, crs_config_string(crs)]
    interval = selection.interval
    return json.dumps(
        {
            "box": box,
            "interval": interval
            and [interval.left.isoformat(), interval.right.isoformat()],
            "where": {
                # A range is a list, so it cannot equal a value.
                name: list(wanted) if isinstance(wanted, tuple) else wanted
                for name, wanted in selection.where.items()
            },
        },
        sort_keys=True,
        allow_nan=False,
    )


__all__ = ["PinnedQuery"]
