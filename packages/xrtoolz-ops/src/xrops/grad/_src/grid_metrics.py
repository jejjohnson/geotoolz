"""Grid-metrics helpers — derive cell widths / volumes from coordinates.

V4.4. Budget operators in :mod:`xrops.budgets` take grid metrics as
explicit constructor arguments rather than guessing them from
coordinates. This module ships :func:`grid_metrics_from_coords`, the
*opt-in* helper that turns a Dataset's lon/lat (and optional depth)
coordinates into the two metric Datasets the budgets API consumes:

- ``volume_metrics`` carrying ``dx``, ``dy``, ``dz``, ``cell_area``,
  ``cell_volume``.
- ``face_metrics`` carrying ``dx_e``, ``dy_n``, ``dz_top``,
  ``area_e``, ``area_n``, ``area_top``.

The helper is the *only* place in the xrtoolz stack that derives metrics from
coordinates. Anywhere downstream — budget primitives, residuals,
control-volume integrals — accepts pre-computed metric Datasets.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from xrops.grad._src.cartesian import _require_1d_coord
from xrops.grad._src.constants import EARTH_RADIUS


def _bounds_of(ds: xr.Dataset, coord: xr.DataArray) -> np.ndarray | None:
    """The CF bounds of a 1-D coordinate, or None if it names none.

    Raises:
        ValueError: If the named variable is missing, is not ``(n, 2)`` along
            the coordinate, or its cells do not follow each other.
    """
    # decode_coords="all" moves the attribute to the encoding
    name = coord.attrs.get("bounds", coord.encoding.get("bounds"))
    if name is None:
        return None
    what = f"Bounds variable {name!r} of coordinate {coord.name!r}"
    if name not in ds.variables:
        raise ValueError(f"{what} is not in the Dataset; pass use_bounds=False.")
    bounds = ds[name]
    n = coord.size
    if bounds.shape != (n, 2) or bounds.dims[0] != coord.dims[0]:
        raise ValueError(
            f"{what} must have shape ({n}, 2) along {coord.dims[0]!r}; got "
            f"dims {bounds.dims!r} and shape {bounds.shape!r}."
        )
    values = np.asarray(bounds.values, dtype=float)  # (n, 2)
    # a cell may list its edges in either order; the cells follow the axis
    low, high = values.min(axis=1), values.max(axis=1)
    step = np.diff(values.mean(axis=1))
    if not (np.all(high > low) and (np.all(step > 0) or np.all(step < 0))):
        raise ValueError(
            f"{what} must have cells of positive width in monotonic order."
        )
    return values


def _cell_widths(
    ds: xr.Dataset, name: str, *, use_bounds: bool
) -> tuple[xr.DataArray, xr.DataArray, str]:
    """``(cell widths, face spacings, source)`` of one coordinate."""
    coord = ds[name]
    _require_1d_coord(coord)
    widths = _cell_widths_from_coord(coord)
    faces = _face_widths_from_centres(coord)
    bounds = _bounds_of(ds, coord) if use_bounds else None
    if bounds is None:
        return widths, faces, "centers"
    widths = widths.copy(data=np.abs(bounds[:, 1] - bounds[:, 0]))
    # The outer face has no centre beyond it: twice the way from the last
    # centre to its true position, the spacing to a mirrored neighbour.
    centre = float(coord.values[-1])
    toward = 1.0 if coord.values[-1] > coord.values[-2] else -1.0
    outer = toward * max(toward * bounds[-1])
    spacings = faces.values.copy()
    spacings[-1] = 2.0 * abs(outer - centre)
    return widths, faces.copy(data=spacings), "bounds"


def _cell_widths_from_coord(coord: xr.DataArray) -> xr.DataArray:
    """Centre-to-centre width per cell, with edge cells extrapolated."""
    values = np.asarray(coord.values, dtype=float)
    if values.size < 2:
        raise ValueError(
            f"Coord {coord.name!r} has size {values.size}; need at least 2."
        )
    diffs = np.diff(values)
    widths = np.empty_like(values)
    widths[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])
    widths[0] = diffs[0]
    widths[-1] = diffs[-1]
    return xr.DataArray(np.abs(widths), dims=(coord.name,), coords={coord.name: coord})


def _face_widths_from_centres(coord: xr.DataArray) -> xr.DataArray:
    """Spacing between adjacent cell centres; edge face copies its neighbour."""
    values = np.asarray(coord.values, dtype=float)
    diffs = np.abs(np.diff(values))
    face = np.empty_like(values)
    face[:-1] = diffs
    face[-1] = diffs[-1]
    return xr.DataArray(face, dims=(coord.name,), coords={coord.name: coord})


def _sine_widths(
    ds: xr.Dataset, lat: xr.DataArray, width: xr.DataArray, *, bounded: bool
) -> xr.DataArray:
    """``|sin φ₂ - sin φ₁|`` between the edges of each cell, from degrees.

    The edges are the CF bounds, or half a ``width`` either side of the centre.
    """
    bounds = _bounds_of(ds, lat) if bounded else None
    if bounds is not None:
        sines = np.sin(np.deg2rad(bounds))
        return width.copy(data=np.abs(sines[:, 1] - sines[:, 0]))
    # sin(φ + Δφ/2) - sin(φ - Δφ/2) = 2 cos φ sin(Δφ/2)
    return 2.0 * np.cos(np.deg2rad(lat)) * np.sin(np.deg2rad(0.5 * width))


def grid_metrics_from_coords(
    ds: xr.Dataset,
    *,
    lat: str = "lat",
    lon: str = "lon",
    depth: str | None = None,
    sphere: bool = True,
    radius: float = EARTH_RADIUS,
    use_bounds: bool = True,
) -> tuple[xr.Dataset, xr.Dataset]:
    """Derive ``(volume_metrics, face_metrics)`` from a Dataset's coords.

    Args:
        ds: Dataset whose coordinates define the grid.
        lat: Name of the latitude coordinate. Spherical mode assumes
            degrees.
        lon: Name of the longitude coordinate. Spherical mode assumes
            degrees.
        depth: Optional vertical coordinate name. If ``None``, ``dz``
            is omitted from ``volume_metrics`` and ``cell_volume`` is
            populated with the 2-D ``cell_area`` (in m², not m³) so
            downstream code that always reads ``cell_volume`` keeps
            working in 2-D mode.
        sphere: If ``True`` (default), apply spherical metric
            ``dx = R cos(φ) Δλ``, ``dy = R Δφ`` with degrees-to-radians
            conversion, and the exact area of a lon/lat cell,
            ``R² Δλ |sin φ₂ - sin φ₁|``. If ``False``, treat ``lon``/``lat``
            as Cartesian with units already in metres.
        radius: Earth radius (m), used in spherical mode.
        use_bounds: Take a cell's width from the CF bounds that its
            coordinate names (``lat.attrs["bounds"] = "lat_bnds"``, in the
            coordinate's units), where it names any. ``False`` always uses
            the spacing of the centres.

    Returns:
        ``(volume_metrics, face_metrics)`` — two Datasets with the
        keys documented in the module docstring. ``dx``, ``dy`` and ``dz``
        say where they came from in ``attrs["width_source"]``:
        ``"bounds"`` or ``"centers"``.

    Raises:
        ValueError: If a coordinate is missing or not 1-D, or if the bounds
            it names are missing, not ``(n, 2)``, or not in order.

    Notes:
        Without bounds an edge cell gets the full spacing to its neighbour,
        so on a grid whose cell widths change it is off by about
        ``(Δ_interior − Δ_edge) / 2``, with Δ the widths of the edge cell and
        its neighbour; with bounds every width is exact. The spacing at the
        outer face is that of the last pair of centres without bounds, and
        twice the distance from the last centre to its outer edge with them.

    Example:
        A 1°×1° grid near the equator has ≈111 km cell edges:

        ```pycon
        >>> import xarray as xr
        >>> ds = xr.Dataset(coords={"lat": [0.0, 1.0, 2.0], "lon": [10.0, 11.0, 12.0]})
        >>> vol, face = grid_metrics_from_coords(ds)
        >>> sorted(vol.data_vars)
        ['cell_area', 'cell_volume', 'dx', 'dy']
        >>> sorted(face.data_vars)
        ['area_e', 'area_n', 'dx_e', 'dy_n']
        >>> round(float(vol["dy"].isel(lat=0)) / 1000)  # km per degree latitude
        111

        ```

        A stretched depth axis that ships its cell edges:

        ```pycon
        >>> ds = ds.assign_coords(depth=("depth", [5.0, 20.0, 50.0]))
        >>> ds["depth"].attrs["bounds"] = "depth_bnds"
        >>> edges = [[0.0, 10.0], [10.0, 30.0], [30.0, 70.0]]
        >>> ds["depth_bnds"] = (("depth", "nv"), edges)
        >>> vol, _ = grid_metrics_from_coords(ds, depth="depth")
        >>> vol["dz"].values, vol["dz"].attrs["width_source"]
        (array([10., 20., 40.]), 'bounds')
        >>> vol, _ = grid_metrics_from_coords(ds, depth="depth", use_bounds=False)
        >>> vol["dz"].values
        array([15. , 22.5, 30. ])

        ```
    """
    if lat not in ds.coords:
        raise ValueError(f"Dataset is missing latitude coord {lat!r}.")
    if lon not in ds.coords:
        raise ValueError(f"Dataset is missing longitude coord {lon!r}.")
    lat_c = ds[lat]
    dlat, dlat_face, lat_source = _cell_widths(ds, lat, use_bounds=use_bounds)
    dlon, dlon_face, lon_source = _cell_widths(ds, lon, use_bounds=use_bounds)
    if sphere:
        rad = float(np.pi / 180.0)
        cos_phi = np.cos(lat_c * rad)
        dx = (radius * cos_phi * (dlon * rad)).rename("dx")
        dy = (radius * (dlat * rad)).rename("dy")
        dx_e = (radius * cos_phi * (dlon_face * rad)).rename("dx_e")
        dy_n = (radius * (dlat_face * rad)).rename("dy_n")
    else:
        dx = dlon.rename("dx")
        dy = dlat.rename("dy")
        dx_e = dlon_face.rename("dx_e")
        dy_n = dlat_face.rename("dy_n")

    if sphere:
        # A = R² Δλ |sin φ₂ - sin φ₁|, the area of a lon/lat cell
        sines = _sine_widths(ds, lat_c, dlat, bounded=lat_source == "bounds")
        cell_area = (radius**2 * sines * (dlon * rad)).rename("cell_area")
    else:
        cell_area = (dx * dy).rename("cell_area")
    area_e = (dx_e * dy).rename("area_e")
    area_n = (dx * dy_n).rename("area_n")

    vol_data: dict[str, xr.DataArray] = {
        "dx": dx.assign_attrs(width_source=lon_source),
        "dy": dy.assign_attrs(width_source=lat_source),
        "cell_area": cell_area,
    }
    face_data: dict[str, xr.DataArray] = {
        "dx_e": dx_e,
        "dy_n": dy_n,
        "area_e": area_e,
        "area_n": area_n,
    }

    if depth is not None:
        if depth not in ds.coords:
            raise ValueError(f"Dataset is missing depth coord {depth!r}.")
        dz, dz_top, depth_source = _cell_widths(ds, depth, use_bounds=use_bounds)
        dz, dz_top = dz.rename("dz"), dz_top.rename("dz_top")
        cell_volume = (cell_area * dz).rename("cell_volume")
        area_top = cell_area.rename("area_top")
        vol_data["dz"] = dz.assign_attrs(width_source=depth_source)
        vol_data["cell_volume"] = cell_volume
        face_data["dz_top"] = dz_top
        face_data["area_top"] = area_top
    else:
        vol_data["cell_volume"] = cell_area.rename("cell_volume")

    return xr.Dataset(vol_data), xr.Dataset(face_data)


__all__ = ["grid_metrics_from_coords"]
