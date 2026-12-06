"""Geoid undulations from PROJ's geoid grids, for `ToEllipsoidal` (#864).

A height above a geoid (orthometric, H) and a height above the WGS84
ellipsoid (h) differ by the geoid undulation N_g(λ, φ), the geoid's height
above the ellipsoid: h = H + N_g. PROJ holds the undulation of each geoid
model as a grid (EGM2008: ``us_nga_egm08_25.tif``, 2.5′), and its vertical
transformation from the geoid's compound CRS to WGS 84 3-D (EPSG:4979)
interpolates it. Without the grid PROJ falls back to a "ballpark"
transformation that returns the height unchanged, so this module checks the
grid is there and raises instead of returning H as h.
"""

from __future__ import annotations

import warnings

import numpy as np
from jaxtyping import Float
from pyproj.transformer import TransformerGroup


__all__ = ["ELLIPSOID_DATUM", "GEOID_CRS", "geoid_undulation"]

#: The vertical CRS of each geoid model, by its ``Vertical.datum`` label.
GEOID_CRS: dict[str, str] = {"EGM2008": "EPSG:3855", "EGM96": "EPSG:5773"}

#: The ``Vertical.datum`` label of heights above the WGS84 ellipsoid.
ELLIPSOID_DATUM = "WGS84"

_GRID_HINT = (
    "install it with `projsync --file <name>`, put it in a PROJ data directory "
    "(`pyproj.datadir.append_data_dir`), or turn on PROJ's network access "
    "(`PROJ_NETWORK=ON` or `pyproj.network.set_network_enabled(True)`)"
)


def geoid_undulation(
    lon: Float[np.ndarray, "*shape"], lat: Float[np.ndarray, "*shape"], geoid: str
) -> Float[np.ndarray, "*shape"]:
    """N_g(λ, φ): the geoid's height above the WGS84 ellipsoid, in metres.

    It is the ellipsoidal height of a point at orthometric height 0, from
    PROJ's transformation of ``EPSG:4326 + <geoid CRS>`` to EPSG:4979.

    Args:
        lon: Longitudes λ (degrees east).
        lat: Latitudes φ (degrees north), the shape of ``lon``.
        geoid: A key of `GEOID_CRS` (``"EGM2008"``, ``"EGM96"``).

    Returns:
        N_g at each point, float64, the shape of ``lon``; NaN where ``lon``
        or ``lat`` is not finite.

    Raises:
        ValueError: ``geoid`` is unknown, or a finite point is outside the
            geoid grid.
        RuntimeError: PROJ does not have the geoid grid.

    Example:
        >>> import numpy as np
        >>> n = geoid_undulation(np.array([12.0]), np.array([55.0]), "EGM2008")
        >>> round(float(n[0]), 4)  # doctest: +SKIP
        37.8257
    """
    if geoid not in GEOID_CRS:
        raise ValueError(
            f"geoid_undulation: geoid is one of {sorted(GEOID_CRS)}, got {geoid!r}"
        )
    with warnings.catch_warnings():
        # pyproj warns that the best transformation is missing; we raise below
        warnings.simplefilter("ignore", UserWarning)
        group = TransformerGroup(
            f"EPSG:4326+{GEOID_CRS[geoid].removeprefix('EPSG:')}",
            "EPSG:4979",
            always_xy=True,
        )
    if not group.best_available or not group.transformers:
        grids = sorted(
            grid.short_name
            for operation in group.unavailable_operations
            for grid in operation.grids
            if not grid.available
        )
        raise RuntimeError(
            f"geoid_undulation: PROJ does not have the {geoid} geoid grid "
            f"({', '.join(grids) or 'unknown'}); {_GRID_HINT}. Without it PROJ "
            "would return the heights unchanged."
        )
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    finite = np.isfinite(lon) & np.isfinite(lat)
    undulation = np.full(lon.shape, np.nan)
    if finite.any():
        # h = 0 + N_g: the ellipsoidal height of the geoid itself
        _, _, h = group.transformers[0].transform(
            lon[finite], lat[finite], np.zeros(int(finite.sum()))
        )
        h = np.asarray(h, dtype=np.float64)
        if not np.isfinite(h).all():
            raise ValueError(
                f"geoid_undulation: {int((~np.isfinite(h)).sum())} point(s) fall "
                f"outside the {geoid} geoid grid PROJ found"
            )
        if np.all(h == 0.0):
            # the ballpark transformation leaked through: H came back as h
            raise RuntimeError(
                f"geoid_undulation: PROJ returned the heights unchanged, so it "
                f"did not apply the {geoid} geoid grid; {_GRID_HINT}"
            )
        undulation[finite] = h
    return undulation
