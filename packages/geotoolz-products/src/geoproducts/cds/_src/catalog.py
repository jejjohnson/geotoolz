"""Curated catalog of Climate Data Store products.

Assembled from per-family preset modules under
:mod:`geoproducts.cds._src.presets`. Each family keeps its own
module so the catalog stays legible — add new products to the
appropriate preset file, not here.
"""

from __future__ import annotations

from geoproducts._src.archive import DatasetInfo
from geoproducts.cds._src.presets.insitu import INSITU_DATASETS
from geoproducts.cds._src.presets.reanalysis import REANALYSIS_DATASETS


CDS_DATASETS: dict[str, DatasetInfo] = {
    **REANALYSIS_DATASETS,
    **INSITU_DATASETS,
}
