"""CMEMS physics reanalysis presets (GLORYS)."""

from __future__ import annotations

from geocontracts import (
    SO,
    SSH,
    THETAO,
    UO,
    VO,
    BBox,
    Level,
    Stage,
)

from geoproducts._src.archive import DatasetInfo, DatasetKind


PHY_DATASETS: dict[str, DatasetInfo] = {
    "cmems_mod_glo_phy_my_0.083deg_P1D-m": DatasetInfo(
        dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m",
        source="cmems",
        title="GLORYS12 — Global ocean physics reanalysis, 1/12°, daily mean",
        level=Level.L4,
        stage=Stage.REANALYSIS,
        kind=DatasetKind.GRIDDED,
        variables=(THETAO, SSH, UO, VO, SO),
        spatial_coverage=BBox.global_(),
        temporal_coverage=("1993-01-01", "present"),
        license="Copernicus Marine Service",
    ),
}
