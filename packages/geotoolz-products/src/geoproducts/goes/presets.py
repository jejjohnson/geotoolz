"""Settings of geoops operators for GOES-R ABI, as data.

Each preset is a read-only mapping of keyword arguments for one geoops
Operator, named in the comment above it, with ABI channel names (``"C01"``
… ``"C16"``, the ``band_names`` of :class:`geoproducts.goes.Reader` and
:class:`geoproducts.goes.L2Reader` outputs) filled in. Build the operator
yourself, and override a setting by merging::

    gz.indices.NDVI(**goes.presets.NDVI)
    gz.geom.GeostationaryParallaxCorrect(
        **{**goes.presets.PARALLAX, "satellite_lon_deg": reader.satellite_lon_deg},
        target_height_m=cloud_top_height,
    )

The RGB composites are in :mod:`geoproducts.goes.recipes`
(``gz.viz.RGBRecipe(**goes.recipes.TRUE_COLOR.kwargs)``).

The multi-channel presets expect the channels on one grid: an MCMIP file
(all 16 channels at 2 km), or L1b readers put together with
:func:`geoproducts.stack`.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from geoproducts.goes import constants


__all__ = [
    "MASK_CLOUDS",
    "MASK_CLOUDS_CONSERVATIVE",
    "NDVI",
    "PARALLAX",
    "SYNTHETIC_GREEN",
]


NDVI: Mapping[str, Any] = MappingProxyType({"red": "C02", "nir": "C03"})
"""For ``geoops.indices.NDVI``: red C02, near-infrared C03."""

SYNTHETIC_GREEN: Mapping[str, Any] = MappingProxyType(
    {
        "expression": " + ".join(
            f"{weight} * {channel}"
            for channel, weight in constants.SYNTHETIC_GREEN_WEIGHTS.items()
        )
    }
)
"""For ``geoops.spectral.BandMath``: the CIMSS synthetic green,
``0.45 C02 + 0.10 C03 + 0.45 C01``.

ABI has no green channel; this linear mix of red, "veggie" near-IR and
blue reflectance stands in for it in true-colour imagery. The operator's
output is one band, ``(1, H, W)``.
"""

MASK_CLOUDS: Mapping[str, Any] = MappingProxyType(
    {"qa_band": "BCM", "values": (constants.BCM_CLOUDY,)}
)
"""For ``geoops.qa.MaskClouds``: ``True`` where the L2 clear sky mask is cloudy.

Reads the ``BCM`` band of a ``goes.L2Reader`` ACM read (cloudy or probably
cloudy). Pair with ``gz.mask.ApplyMask`` once the mask is on the data's
grid (``geoproducts.stack`` resamples it with ``mode``).
"""

MASK_CLOUDS_CONSERVATIVE: Mapping[str, Any] = MappingProxyType(
    {
        "qa_band": "ACM",
        "values": (
            constants.ACM_PROBABLY_CLEAR,
            constants.ACM_PROBABLY_CLOUDY,
            constants.ACM_CLOUDY,
        ),
    }
)
"""For ``geoops.qa.MaskClouds``: as :data:`MASK_CLOUDS`, but *probably clear*
pixels are flagged too, for analyses that need confidently clear sky.

Reads the four-level ``ACM`` band.
"""

PARALLAX: Mapping[str, Any] = MappingProxyType(
    {
        "satellite_lon_deg": constants.GOES_EAST_LON_DEG,
        "satellite_height_m": constants.SATELLITE_HEIGHT_M,
        "method": "bilinear",
    }
)
"""For ``geoops.geom.GeostationaryParallaxCorrect``: the view from GOES-East.

Add ``target_height_m``, the height of the observed feature (metres; the
ACHA cloud-top height moves clouds to where they are). For another
satellite override ``satellite_lon_deg`` with ``reader.satellite_lon_deg``
or ``constants.GOES_WEST_LON_DEG``. The operator's input must be on an
EPSG:4326 grid.
"""
