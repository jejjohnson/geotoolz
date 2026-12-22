"""Settings of geoops operators for the toy sensor, as data.

A preset is a read-only mapping of keyword arguments for one geoops
Operator: ``gz.indices.NDVI(**toy_sensor.presets.NDVI)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from geoproducts.toy_sensor import constants


__all__ = ["NDVI"]


NDVI: Mapping[str, Any] = MappingProxyType(
    {"red": constants.BAND_RED, "nir": constants.BAND_NIR}
)
"""For ``geoops.indices.NDVI``: the toy sensor's red and near-infrared bands."""
