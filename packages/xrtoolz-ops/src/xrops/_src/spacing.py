"""The median along-track spacing, shared by the wavelet and PSD drivers."""

from __future__ import annotations

import numpy as np
from geophysix.earth import great_circle_distance
from numpy.typing import NDArray


def median_spacing_km(lon: NDArray[np.floating], lat: NDArray[np.floating]) -> float:
    """Median great-circle spacing of consecutive points, in kilometres.

    The distances are on the IUGG mean sphere (`geophysix.earth`), so they
    differ from the WGS-84 geodesic by up to about 0.5 %. The trigonometry
    is 2π-periodic in longitude, so a dateline crossing (179° → -179°)
    reports the shortest arc. Zero and non-finite segments are dropped.

    Args:
        lon: 1-D longitudes in degrees.
        lat: 1-D latitudes in degrees, same shape as ``lon``.

    Returns:
        The median segment length, km.

    Raises:
        ValueError: If no segment has a positive finite length.
    """
    dx = great_circle_distance(lon[:-1], lat[:-1], lon[1:], lat[1:]) / 1000.0
    dx = dx[np.isfinite(dx) & (dx > 0.0)]
    if dx.size == 0:
        raise ValueError("could not infer positive along-track spacing.")
    return float(np.median(dx))
