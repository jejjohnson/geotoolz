"""Curated catalog of Copernicus Marine products.

Assembled from per-family preset modules under
:mod:`geoproducts.cmems._src.presets`. Each family keeps its own
module so the catalog stays legible — add new products to the
appropriate preset file, not here.
"""

from __future__ import annotations

from geoproducts._src.archive import DatasetInfo
from geoproducts.cmems._src.presets.bgc import BGC_DATASETS
from geoproducts.cmems._src.presets.insitu import INSITU_DATASETS
from geoproducts.cmems._src.presets.oc import OC_DATASETS
from geoproducts.cmems._src.presets.phy import PHY_DATASETS
from geoproducts.cmems._src.presets.ssh import SSH_DATASETS
from geoproducts.cmems._src.presets.sss import SSS_DATASETS
from geoproducts.cmems._src.presets.sst import SST_DATASETS


CMEMS_DATASETS: dict[str, DatasetInfo] = {
    **PHY_DATASETS,
    **SSH_DATASETS,
    **SST_DATASETS,
    **SSS_DATASETS,
    **OC_DATASETS,
    **INSITU_DATASETS,
    **BGC_DATASETS,
}
