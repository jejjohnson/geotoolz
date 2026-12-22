"""`geocatalog.backends` — the catalog implementations and their errors.

Every backend satisfies the `geocatalog.GeoCatalog` protocol, so code
written against one runs on the others:

- `InMemoryGeoCatalog` — a GeoDataFrame in memory; the default.
- `DuckDBGeoCatalog` — DuckDB-spatial over GeoParquet, for catalogs
  larger than memory (``[duckdb]`` extra; loads lazily).
- `IcechunkGeoCatalog` — an Icechunk collection at one snapshot, its rows
  stored on the groups they describe (``[icechunk]`` extra). Its ``pin``
  gives a `PinnedQuery`, a dataset named by a snapshot and a query.

`CatalogRow` is the row ``iter_rows`` yields, and `GeoCatalogError`
(with `CatalogMetadataError`, `CatalogSchemaError`,
`CatalogClosedError`, `CatalogConflictError`, `CollectionSchemaError`) is
what they raise.

Two protocols cover writing: `GeoCatalogWriter` appends rows for files that
exist (`DuckDBGeoCatalog`), and `CatalogTransaction` writes arrays and their
rows in one commit (`IcechunkGeoCatalog.transaction`).

`geocatalog.open_catalog` picks a backend from the file for you.

```python
from geocatalog import open_catalog
from geocatalog.backends import CatalogRow, InMemoryGeoCatalog

catalog = open_catalog("scenes.parquet", engine="memory")
assert isinstance(catalog, InMemoryGeoCatalog)
row: CatalogRow = next(catalog.iter_rows())
```
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from geocatalog._src._lazy import lazy_getattr
from geocatalog._src.backends.icechunk.catalog import IcechunkGeoCatalog
from geocatalog._src.backends.icechunk.pinned import PinnedQuery
from geocatalog._src.backends.icechunk.schema import CollectionSchemaError
from geocatalog._src.backends.memory import InMemoryGeoCatalog
from geocatalog._src.base import (
    CatalogClosedError,
    CatalogConflictError,
    CatalogMetadataError,
    CatalogRow,
    CatalogSchemaError,
    CatalogTransaction,
    GeoCatalogError,
    GeoCatalogWriter,
)


if TYPE_CHECKING:
    from geocatalog._src.backends.duckdb_backend import DuckDBGeoCatalog


__all__ = [
    "CatalogClosedError",
    "CatalogConflictError",
    "CatalogMetadataError",
    "CatalogRow",
    "CatalogSchemaError",
    "CatalogTransaction",
    "CollectionSchemaError",
    "DuckDBGeoCatalog",
    "GeoCatalogError",
    "GeoCatalogWriter",
    "IcechunkGeoCatalog",
    "InMemoryGeoCatalog",
    "PinnedQuery",
]


# Extras-gated names resolve lazily (`geocatalog._src._lazy.LAZY`).
__getattr__ = lazy_getattr(
    globals(),
    [
        "DuckDBGeoCatalog",
    ],
)
