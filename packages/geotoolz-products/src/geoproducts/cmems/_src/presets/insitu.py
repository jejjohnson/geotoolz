"""CMEMS in-situ observation presets (CORA T/S profiles, drifters).

In-situ products are not gridded — the client returns a collection of
trajectories / profiles. :attr:`DatasetInfo.kind` is set accordingly so
downstream code can branch on it.
"""

from __future__ import annotations

from dataclasses import replace

from geocontracts import (
    SO,
    SST,
    UO,
    VO,
    BBox,
    Level,
)

from geoproducts._src.archive import DatasetInfo, DatasetKind


INSITU_DATASETS: dict[str, DatasetInfo] = {
    "cmems_obs-ins_glo_phy-temp-sal_my_cora_irr": DatasetInfo(
        dataset_id="cmems_obs-ins_glo_phy-temp-sal_my_cora_irr",
        source="cmems",
        title=(
            "CORA — Global in-situ T/S discrete profiles (Argo + CTD + "
            "XBT + gliders + WOD)"
        ),
        level=Level.L2,
        kind=DatasetKind.PROFILES,
        variables=(SST, SO),
        spatial_coverage=BBox.global_(),
        temporal_coverage=("1950-01-01", "2021-12-31"),
        license="Copernicus Marine Service",
        notes=(
            "Non-gridded — output is a collection of vertical profiles at "
            "scattered lat/lon/time. The returned container is a Dataset "
            "with a trajectory-style layout, not a regular cube."
        ),
    ),
    "cmems_obs-ins_glo_phy-temp-sal_my_easycora_irr": DatasetInfo(
        dataset_id="cmems_obs-ins_glo_phy-temp-sal_my_easycora_irr",
        source="cmems",
        title="EasyCORA — Simplified global in-situ T/S profiles",
        level=Level.L2,
        kind=DatasetKind.PROFILES,
        variables=(SST, SO),
        spatial_coverage=BBox.global_(),
        temporal_coverage=("1950-01-01", "2021-12-31"),
        license="Copernicus Marine Service",
        notes="Non-gridded — see CORA notes.",
    ),
    "cmems_obs-ins_glo_phy-cur_my_drifter_PT1H": DatasetInfo(
        dataset_id="cmems_obs-ins_glo_phy-cur_my_drifter_PT1H",
        source="cmems",
        title="Global delayed-mode drifter positions and near-surface currents, hourly",
        level=Level.L2,
        kind=DatasetKind.TRAJECTORY,
        variables=(
            replace(UO, aliases={"cmems": "EWCT"}),
            replace(VO, aliases={"cmems": "NSCT"}),
        ),
        spatial_coverage=BBox.global_(),
        temporal_coverage=("1979-12-11", "present"),
        doi="10.17882/86236",
        license="Copernicus Marine Service",
        notes=(
            "Non-gridded: one NetCDF file per drifter, with the currents as EWCT "
            "and NSCT and the state of the drogue as DROGUE_TEST. Download the "
            "files with copernicusmarine.get(dataset_part='history', filter=...) "
            "and read them with xrops.lagrangian.from_cmems_drifter."
        ),
    ),
}
