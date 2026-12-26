"""Minimal toy reference reader skeleton used by the readers framework tests."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from affine import Affine
from geoarray import PixelWindow
from geocontracts import Contract, Variable

from geoproducts._src.base import ProductReader, Track, resolve_fill_value
from geoproducts._src.carrier import reject_georeader
from geoproducts._src.constants import band_values
from geoproducts._src.contracts import ProductContract
from geoproducts.toy_sensor import constants


__all__ = ["Reader"]

_DEFAULT_NUM_BANDS = 4

#: The toy bands: values with no unit, from either reader.
CONTRACT = ProductContract(
    (
        Contract(
            "L1",
            Variable("toy_signal", long_name="Toy sensor signal"),
            "scene",
            requires=("wavelengths",),
        ),
    )
)


class Reader(ProductReader):
    """Toy reference reader implementing the sensor-reader contract.

    Args:
        path: Scene path recorded for auditability.
        data: Optional in-memory array in ``(band, y, x)`` order.
        transform: Affine transform for the synthetic grid.
        crs: Coordinate reference system.
        fill_value: Fill value used for boundless reads. ``None``
            (default) picks ``NaN`` for floating-point data and ``0`` for
            integer / boolean data.
        time: The timezone-aware acquisition time, which `read_scene` needs.

    Raises:
        TypeError: ``data`` is a georeader ``GeoTensor`` (pass
            ``np.asarray(gt)``, or keep its georeferencing with
            ``transform=`` / ``crs=``).
        ValueError: If ``fill_value`` is not exactly representable
            in the data dtype (e.g. ``NaN`` or ``1.5`` with integer data,
            or a value outside the integer range).

    Examples:
        >>> import numpy as np
        >>> from geoproducts.toy_sensor import Reader
        >>> reader = Reader("scene", data=np.zeros((4, 8, 8), dtype="float32"))
        >>> reader.load().shape  # (C, H, W)
        (4, 8, 8)
    """

    def __init__(
        self,
        path: str | Path,
        *,
        data: np.ndarray | None = None,
        transform: Affine | None = None,
        crs: Any = "EPSG:4326",
        fill_value: float | None = None,
        time: datetime | None = None,
    ) -> None:
        reject_georeader(data, "toy_sensor.Reader(data=...)")
        self.path = Path(path)
        self.time = time
        self._data = (
            np.zeros((_DEFAULT_NUM_BANDS, 1, 1), dtype=np.float32)
            if data is None
            else np.asarray(data)
        )
        if self._data.ndim != 3:
            raise ValueError(
                "toy_sensor.Reader expects ``data`` with shape (bands, y, x); "
                f"got ndim={self._data.ndim} (shape={self._data.shape})."
            )
        if self._data.shape[0] != _DEFAULT_NUM_BANDS:
            raise ValueError(
                "toy_sensor.Reader has a fixed 4-band layout "
                "(blue, green, red, nir); "
                f"got {self._data.shape[0]} bands (shape={self._data.shape})."
            )
        self._reader_transform = Affine.identity() if transform is None else transform
        self._reader_crs = crs
        self._reader_fill = resolve_fill_value(
            fill_value, self._data.dtype, owner="toy_sensor.Reader"
        )

    @property
    def contract(self) -> ProductContract:
        """What the reads are (see `ProductContract`)."""
        return CONTRACT

    def _provenance(self) -> tuple[str, datetime | None, str]:
        return self.path.stem, self.time, "toy_sensor"

    @property
    def _crs(self) -> Any:
        return self._reader_crs

    @property
    def _transform(self) -> Affine:
        return self._reader_transform

    @property
    def _shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def _dtype(self) -> Any:
        return self._data.dtype

    @property
    def _bands(self) -> tuple[str, ...]:
        return (
            constants.BAND_BLUE,
            constants.BAND_GREEN,
            constants.BAND_RED,
            constants.BAND_NIR,
        )

    @property
    def _fill_value(self) -> float | int | bool:
        return self._reader_fill

    def _band_attrs(self) -> dict[str, Any]:
        # centre wavelengths (nm) from the band table, in band order
        return {
            "wavelengths": band_values(constants.BANDS, self._bands, "wavelength_nm")
        }

    @property
    def _track(self) -> Track:
        return "A"

    def _read_window(self, window: PixelWindow) -> np.ndarray:
        return self._read_boundless(
            window, lambda rows, cols: self._data[..., rows, cols]
        )
