"""Copernicus Marine (CMEMS) adapter built on ``copernicusmarine``.

The underlying client is imported lazily so ``geoproducts`` can be
imported without the optional ``copernicusmarine`` dependency.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from geocontracts import (
    REGISTRY,
    BBox,
    DepthRange,
    PressureLevels,
    TimeRange,
    Variable,
)

from geoproducts._src.archive import DatasetInfo, DataSource
from geoproducts.cmems._src.catalog import CMEMS_DATASETS
from geoproducts.cmems._src.credentials import CMEMSCredentials, load_cmems


if TYPE_CHECKING:
    import xarray as xr


class CMEMSSource(DataSource):
    """Adapter around the ``copernicusmarine`` Python client.

    Args:
        credentials: Explicit :class:`CMEMSCredentials`. When ``None``,
            credentials are resolved from env vars / ``~/.cmems``.
        client: Optional pre-built client (``copernicusmarine`` module
            or test double). Useful for tests; production code leaves
            this ``None``.
    """

    source_id = "cmems"

    def __init__(
        self,
        credentials: CMEMSCredentials | None = None,
        client: Any | None = None,
    ) -> None:
        self.credentials = credentials or load_cmems()
        self._client = client

    # ---- client handling --------------------------------------------------

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import copernicusmarine
        except ImportError as exc:  # pragma: no cover - defensive
            raise ImportError(
                "CMEMSSource requires the 'copernicusmarine' package. "
                "Install with: pip install 'geotoolz-products[cmems]'"
            ) from exc
        self._client = copernicusmarine
        return self._client

    def _auth_kwargs(self) -> dict[str, str]:
        if self.credentials is None:
            return {}
        return {
            "username": self.credentials.username,
            "password": self.credentials.password,
        }

    # ---- DataSource API ---------------------------------------------------

    def list_datasets(self) -> list[DatasetInfo]:
        return list(CMEMS_DATASETS.values())

    def describe(self, dataset_id: str) -> DatasetInfo:
        if dataset_id in CMEMS_DATASETS:
            return CMEMS_DATASETS[dataset_id]
        return DatasetInfo(
            dataset_id=dataset_id,
            source=self.source_id,
            title=dataset_id,
        )

    def download(
        self,
        dataset_id: str,
        output: Path,
        *,
        variables: list[str | Variable] | None = None,
        bbox: BBox | None = None,
        time: TimeRange | None = None,
        depth: DepthRange | None = None,
        levels: PressureLevels | None = None,
        **extras: Any,
    ) -> Path:
        """Download a subset to a NetCDF file at ``output``."""
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        kwargs = self._subset_kwargs(
            dataset_id=dataset_id,
            variables=variables,
            bbox=bbox,
            time=time,
            depth=depth,
            extras=extras,
        )
        self._get_client().subset(
            **kwargs,
            output_filename=output.name,
            output_directory=str(output.parent),
            **self._auth_kwargs(),
        )
        return output

    def open(
        self,
        dataset_id: str,
        *,
        variables: list[str | Variable] | None = None,
        bbox: BBox | None = None,
        time: TimeRange | None = None,
        depth: DepthRange | None = None,
        levels: PressureLevels | None = None,
        **extras: Any,
    ) -> xr.Dataset:
        """Open a lazy dataset via ``copernicusmarine.open_dataset``."""
        kwargs = self._subset_kwargs(
            dataset_id=dataset_id,
            variables=variables,
            bbox=bbox,
            time=time,
            depth=depth,
            extras=extras,
        )
        return self._get_client().open_dataset(**kwargs, **self._auth_kwargs())

    # ---- payload construction --------------------------------------------

    def _subset_kwargs(
        self,
        dataset_id: str,
        variables: list[str | Variable] | None,
        bbox: BBox | None,
        time: TimeRange | None,
        depth: DepthRange | None,
        extras: dict[str, Any],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"dataset_id": dataset_id}
        if variables:
            payload["variables"] = self._encode_variables(
                self._as_dataset_names(dataset_id, variables)
            )
        if bbox is not None:
            payload.update(bbox.as_cmems())
        if time is not None:
            payload.update(time.as_cmems())
        if depth is not None:
            payload.update(depth.as_cmems())
        payload.update(extras)
        return payload

    def _as_dataset_names(
        self, dataset_id: str, variables: list[str | Variable]
    ) -> list[str | Variable]:
        """Swap registry variables for the ones the dataset lists.

        A quantity has different names in different products: sea level is
        ``sla`` in the DUACS maps and ``sla_filtered`` along the tracks. A
        `Variable` the caller made keeps its own alias.
        """
        listed = {v.name: v for v in self.describe(dataset_id).variables}
        return [
            listed.get(v, v)
            if isinstance(v, str)
            else listed.get(v.name, v)
            if v == REGISTRY.get(v.name)
            else v
            for v in variables
        ]
