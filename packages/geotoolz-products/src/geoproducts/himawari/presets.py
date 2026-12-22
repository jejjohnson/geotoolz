"""Settings of geoops operators for Himawari AHI, as data.

Each preset is a read-only mapping of keyword arguments for one geoops
Operator, with AHI band names (``"B01"`` … ``"B16"``, the ``band_names``
of :class:`geoproducts.himawari.Reader` outputs and of the L2 cloud-mask
variables) filled in. Build the operator yourself, and override a setting
by merging::

    gz.indices.NDVI(**himawari.presets.NDVI)
    gz.spectral.BandMath(**himawari.presets.hybrid_green(nir_fraction=0.1))

The RGB composites are in :mod:`geoproducts.himawari.recipes`
(``gz.viz.RGBRecipe(**himawari.recipes.TRUE_COLOR.kwargs)``).

The multi-band presets expect the bands on one grid: readers put
together with :func:`geoproducts.stack` (B03 is at 0.5 km, B01 / B02 /
B04 at 1 km, the rest at 2 km).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from geoproducts.himawari import constants


__all__ = [
    "HYBRID_GREEN",
    "MASK_CLOUDS",
    "MASK_CLOUDS_CONSERVATIVE",
    "NDVI",
    "PARALLAX",
    "hybrid_green",
]


def hybrid_green(
    *, nir_fraction: float = constants.HYBRID_GREEN_NIR_FRACTION
) -> Mapping[str, Any]:
    """For ``geoops.spectral.BandMath``: the hybrid green, ``(1 - f) · B02 + f · B04``.

    AHI's green band (0.51 µm) sits below the vegetation reflectance peak,
    so vegetation looks too dark in true colour; mixing in a little
    near-infrared restores it. The operator's output is one band,
    ``(1, H, W)``.

    Args:
        nir_fraction: Share ``f`` of the 0.86 µm band. Default ``0.07``.

    Returns:
        Read-only keyword arguments.

    Raises:
        ValueError: ``nir_fraction`` is outside ``[0, 1]``.

    Examples:
        >>> hybrid_green(nir_fraction=0.25)["expression"]
        '0.75 * B02 + 0.25 * B04'
    """
    if not 0.0 <= nir_fraction <= 1.0:
        raise ValueError(f"nir_fraction must be in [0, 1]; got {nir_fraction}.")
    return MappingProxyType(
        {"expression": f"{1.0 - nir_fraction:g} * B02 + {nir_fraction:g} * B04"}
    )


NDVI: Mapping[str, Any] = MappingProxyType({"red": "B03", "nir": "B04"})
"""For ``geoops.indices.NDVI``: red B03, near-infrared B04."""

HYBRID_GREEN: Mapping[str, Any] = hybrid_green()
"""For ``geoops.spectral.BandMath``: :func:`hybrid_green` at its default share."""

MASK_CLOUDS: Mapping[str, Any] = MappingProxyType(
    {"qa_band": "CloudMaskBinary", "values": (constants.CLOUD_MASK_BINARY_CLOUDY,)}
)
"""For ``geoops.qa.MaskClouds``: ``True`` where the NOAA L2 cloud mask is cloudy.

Reads the ``CloudMaskBinary`` band of a ``himawari.L2Reader`` CMSK read.
Pair with ``gz.mask.ApplyMask`` once the mask is on the data's grid.
"""

MASK_CLOUDS_CONSERVATIVE: Mapping[str, Any] = MappingProxyType(
    {
        "qa_band": "CloudMask",
        "values": (
            constants.CLOUD_MASK_PROBABLY_CLEAR,
            constants.CLOUD_MASK_PROBABLY_CLOUDY,
            constants.CLOUD_MASK_CLOUDY,
        ),
    }
)
"""For ``geoops.qa.MaskClouds``: as :data:`MASK_CLOUDS`, but *probably clear*
pixels are flagged too. Reads the four-level ``CloudMask`` band.
"""

PARALLAX: Mapping[str, Any] = MappingProxyType(
    {
        "satellite_lon_deg": constants.HIMAWARI_LON_DEG,
        "satellite_height_m": constants.SATELLITE_HEIGHT_M,
        "method": "bilinear",
    }
)
"""For ``geoops.geom.GeostationaryParallaxCorrect``: the view from 140.7°E.

Add ``target_height_m``, the height of the observed feature (metres; a
same-grid cloud-top height moves clouds to where they are). The operator's
input must be on an EPSG:4326 grid.
"""
