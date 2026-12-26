"""Abstract base classes for data sources and dataset descriptors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from geocontracts import (
    BBox,
    Contract,
    DepthRange,
    Level,
    PressureLevels,
    Shape,
    Stage,
    TimeRange,
    Variable,
    resolve,
)

from geoproducts._src.contracts import ProductContract


if TYPE_CHECKING:
    import xarray as xr


class DatasetKind(StrEnum):
    """Discriminator for how a dataset is laid out once materialized.

    - ``gridded`` — regular lon/lat (+time) cube, the common case.
    - ``alongtrack`` — 1-D samples along a satellite ground track.
    - ``profiles`` — collection of vertical profiles at scattered
      locations (Argo floats, CTD casts, gliders).
    - ``trajectory`` — drifters / moving platforms.
    - ``stations`` — fixed points, one time-series per station.
      Maps to CF's ``featureType = "timeSeries"`` (CF 9.3) with dims
      ``(station, time)`` and per-station coords.
    - ``swath`` — satellite L2 swath on ``(time, scanline, ground_pixel)``
      with 2-D lon/lat coordinates (TROPOMI).
    - ``scene`` — single L2 scene / plume raster on ``(y, x)`` with 2-D
      lon/lat coordinates (EMIT, GHGSat).

    Downstream code (regridding, masking, plotting) branches on this;
    e.g. antimeridian BBox wrapping is meaningless for profiles.
    """

    GRIDDED = "gridded"
    ALONGTRACK = "alongtrack"
    PROFILES = "profiles"
    TRAJECTORY = "trajectory"
    STATIONS = "stations"
    SWATH = "swath"
    SCENE = "scene"


_SHAPES = {
    DatasetKind.GRIDDED: Shape.FIELD,
    DatasetKind.ALONGTRACK: Shape.COLLECTION,
    DatasetKind.PROFILES: Shape.COLLECTION,
    DatasetKind.TRAJECTORY: Shape.COLLECTION,
    DatasetKind.STATIONS: Shape.COLLECTION,
    DatasetKind.SWATH: Shape.SCENE,
    DatasetKind.SCENE: Shape.SCENE,
}


@dataclass(frozen=True)
class DatasetInfo:
    """Static description of a remote dataset.

    Adapters return these from :meth:`DataSource.describe` and the
    catalog stores them alongside default request parameters.

    ``level`` says what the data holds and ``stage`` which observations an L4
    estimate uses (`geocontracts.Level`, `geocontracts.Stage`).
    ``provider_level`` is the provider's own label, which may differ:
    along-track sea level is sold as L3, and it is one value per measurement,
    so L2.
    """

    dataset_id: str
    source: str
    title: str
    kind: DatasetKind = DatasetKind.GRIDDED
    variables: tuple[Variable, ...] = ()
    spatial_coverage: BBox | None = None
    temporal_coverage: tuple[str, str] | None = None
    doi: str | None = None
    license: str | None = None
    notes: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    # Adapter-specific hook for form construction. Currently used only
    # by the CDS adapter (see :mod:`geoproducts.cds._src.profiles`);
    # ignored by other sources. Kept as ``Any`` here so ``base.py``
    # stays free of per-adapter imports.
    form_profile: Any = None
    level: Level | None = None
    stage: Stage | None = None
    provider_level: str | None = None

    @property
    def contract(self) -> ProductContract:
        """One contract for each of ``variables``, with the provider's level.

        Raises:
            NotImplementedError: The dataset has no ``level`` or no
                ``variables``.
        """
        if self.level is None or not self.variables:
            raise NotImplementedError(f"{self.dataset_id} declares no contract")
        shape = _SHAPES[self.kind]
        return ProductContract(
            tuple(
                Contract(self.level, v, shape, stage=self.stage) for v in self.variables
            ),
            self.provider_level,
        )


class DataSource(ABC):
    """Abstract interface implemented by every adapter."""

    source_id: str
    """Short slug used to look up per-source aliases in :class:`Variable`."""

    @abstractmethod
    def list_datasets(self) -> list[DatasetInfo]:  # pragma: no cover - interface
        """Return known datasets exposed by this source."""

    @abstractmethod
    def describe(self, dataset_id: str) -> DatasetInfo:  # pragma: no cover - interface
        """Return a :class:`DatasetInfo` for ``dataset_id``."""

    @abstractmethod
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
    ) -> Path:  # pragma: no cover - interface
        """Download ``dataset_id`` to ``output`` and return the path."""

    @abstractmethod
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
    ) -> xr.Dataset:  # pragma: no cover - interface
        """Open ``dataset_id`` lazily as an :class:`xarray.Dataset`."""

    # ---- helpers --------------------------------------------------------

    def _resolve_variables(
        self, variables: list[str | Variable] | None
    ) -> list[Variable]:
        """Translate a heterogeneous variable list into :class:`Variable`."""
        if variables is None:
            return []
        return [resolve(v) for v in variables]

    def _encode_variables(self, variables: list[str | Variable] | None) -> list[str]:
        """Return source-specific identifiers for ``variables``.

        Registry names and :class:`Variable` instances are translated to the
        source's alias; a plain string that isn't in the registry is treated
        as an already-native service name (e.g. CMEMS ``"thetao"`` or a
        pressure-level variable) and passed through unchanged rather than
        rejected.
        """
        if variables is None:
            return []
        encoded: list[str] = []
        for v in variables:
            if isinstance(v, Variable):
                encoded.append(v.for_source(self.source_id))
                continue
            try:
                encoded.append(resolve(v).for_source(self.source_id))
            except KeyError:
                encoded.append(v)
        return encoded
