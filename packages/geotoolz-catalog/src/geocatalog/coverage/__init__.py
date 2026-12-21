"""`geocatalog.coverage` — how often a sensor sees a place, from metadata.

- `counts` — per UTC day, H3 cell and sensor, the scenes covering the cell
  and the likely clear ones (scene cloud cover under a threshold).
- `aggregate` — sum a table of counts onto coarser cells.

No pixel is read: the rows come from any `geocatalog.sources` adapter.
Needs the ``[coverage]`` extra (h3).

```python
import pyarrow as pa
import pyarrow.parquet as pq

from geocatalog.coverage import aggregate, counts
from geocatalog.sources import CMRSource

permian = (-104.5, 30.5, -101.0, 33.5)
rows = CMRSource().query(permian, june, collection="EMITL2ARFL")
fine: pa.Table = counts(rows, res=7)          # day, cell, sensor, scenes, likely_clear
coarse: pa.Table = aggregate(fine, res=3)     # the same totals, on bigger cells
pq.write_table(fine, "coverage.parquet")
```
"""

from __future__ import annotations

from geocatalog._src.coverage import aggregate, counts


__all__ = ["aggregate", "counts"]
