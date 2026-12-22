"""Land / ocean / country masks, from ``regionmask`` or from a bathymetry.

:func:`bathymetry_to_mask` derives the ocean mask of a model grid from its
depths. Each ``add_*_mask`` function adds a boolean-like ``int16`` mask as a coordinate
(not a data variable) so that downstream :func:`xarray.Dataset.where`
calls pick it up naturally. The helper :func:`apply_mask` is a thin
wrapper around ``ds.where(mask, drop=drop)``.

They require :mod:`regionmask`, which itself downloads and caches Natural
Earth shapefiles on first use.
"""

from __future__ import annotations

import numpy as np
import regionmask
import xarray as xr
from jaxtyping import Bool, Float
from scipy.ndimage import distance_transform_edt, label

from xrops.transforms._src.morphology import (
    binary_opening_2d,
    remove_small_objects_2d,
)


def add_land_mask(ds: xr.Dataset, name: str = "land_mask") -> xr.Dataset:
    """Attach a 1/0 land mask (Natural Earth 110m) as a coordinate.

    Args:
        ds: Input dataset with ``lon`` and ``lat`` coordinates.
        name: Name of the mask coordinate to add.

    Returns:
        Dataset with a new ``name`` coordinate that is 1 over land and
        0 over ocean.
    """
    regions = regionmask.defined_regions.natural_earth_v5_0_0.land_110
    mask = regions.mask_3D(ds).squeeze(drop=True).astype(np.int16)
    mask.attrs.update(
        standard_name="land_mask",
        long_name="Land Mask",
        source="Natural Earth 110m",
    )
    return _attach_mask(ds, mask, name)


def add_ocean_mask(
    ds: xr.Dataset,
    ocean: str = "global",
    name: str = "ocean_mask",
) -> xr.Dataset:
    """Attach a 1/0 ocean mask as a coordinate.

    Args:
        ds: Input dataset with ``lon`` and ``lat`` coordinates.
        ocean: Ocean basin name (e.g. ``"indian"``, ``"north atlantic"``)
            or ``"global"`` to union all Natural Earth ocean basins.
        name: Name of the mask coordinate to add.

    Returns:
        Dataset with a new ``name`` coordinate that is 1 inside the
        requested ocean region(s) and 0 elsewhere.
    """
    regions = regionmask.defined_regions.natural_earth_v5_0_0.ocean_basins_50
    mask_3d = regions.mask_3D(ds)

    if ocean == "global":
        mask = mask_3d.any(dim="region").astype(np.int16)
    else:
        selector = [i for i, n in enumerate(mask_3d.names.values) if n == ocean]
        if not selector:
            available = sorted(set(mask_3d.names.values))
            raise ValueError(
                f"Ocean basin {ocean!r} not found. Available: {available}."
            )
        mask = mask_3d.isel(region=selector[0]).astype(np.int16)

    mask.attrs.update(
        standard_name="ocean_mask",
        long_name="Ocean Mask",
        source="Natural Earth ocean_basins_50",
        basin=ocean,
    )
    return _attach_mask(ds, mask, name)


def add_country_mask(
    ds: xr.Dataset,
    country: str,
    name: str = "country_mask",
) -> xr.Dataset:
    """Attach a 1/0 country mask as a coordinate.

    Args:
        ds: Input dataset with ``lon`` and ``lat`` coordinates.
        country: Country name or 3-letter abbreviation as recognised by
            Natural Earth 110m country regions.
        name: Name of the mask coordinate to add.

    Returns:
        Dataset with a new ``name`` coordinate that is 1 inside
        ``country`` and 0 elsewhere.
    """
    regions = regionmask.defined_regions.natural_earth_v5_0_0.countries_110
    mask_3d = regions.mask_3D(ds)
    names = list(mask_3d.names.values)
    abbrevs = list(mask_3d.abbrevs.values)

    if country in names:
        idx = names.index(country)
    elif country in abbrevs:
        idx = abbrevs.index(country)
    else:
        raise ValueError(
            f"Country {country!r} not found in Natural Earth 110m regions."
        )

    mask = mask_3d.isel(region=idx).astype(np.int16)
    mask.attrs.update(
        standard_name="country_mask",
        long_name="Country Mask",
        country=country,
        source="Natural Earth countries_110",
    )
    return _attach_mask(ds, mask, name)


def apply_mask(
    ds: xr.Dataset,
    mask: xr.DataArray | str,
    drop: bool = False,
) -> xr.Dataset:
    """Apply a boolean mask to every variable in the dataset.

    Args:
        ds: Input dataset.
        mask: Either a DataArray to mask by, or the name of a
            coordinate / variable in ``ds`` (e.g. ``"ocean_mask"``).
        drop: If ``True``, drop coordinates with no valid values.

    Returns:
        Masked dataset.
    """
    mask_da = ds[mask] if isinstance(mask, str) else mask
    return ds.where(mask_da.astype(bool), drop=drop)


def bathymetry_to_mask(
    ds: xr.Dataset,
    variable: str = "bathymetry",
    *,
    min_depth: float = 20.0,
    min_area_cells: int = 4,
    fill_lakes: bool = True,
    remove_spurs: bool = True,
    largest_only: bool = False,
    mask_name: str = "mask",
    lon: str = "lon",
    lat: str = "lat",
) -> xr.Dataset:
    """Derive a clean ocean mask from a depth field, and a depth to match it.

    A cell is ocean where the depth is above zero, and NaN is land. Then, in
    order:

    1. Islands of fewer than ``min_area_cells`` cells become ocean, with the
       depth of the nearest ocean cell.
    2. Water one cell wide, such as a narrow inlet or strait, becomes land:
       what stays is in a 2 x 2 block of ocean.
    3. Water bodies of fewer than ``min_area_cells`` cells become land,
       including those that step 2 cut off. With ``largest_only``, every body
       but the largest does.
    4. The ocean is made at least ``min_depth`` deep, and land gets depth 0.

    So ``mask`` and ``depth > 0`` agree in every cell. Two cells belong to the
    same island or water body when they share an edge. The longitude does not
    wrap: in a global field, a body across the seam counts as two.

    Args:
        ds: Dataset with the depth.
        variable: Name of the depth, in metres and positive down.
        min_depth: Smallest depth of an ocean cell; 0 leaves the depths alone.
        min_area_cells: Islands and water bodies with fewer cells are removed;
            1 keeps them all.
        fill_lakes: Whether step 3 runs.
        remove_spurs: Whether step 2 runs. Turn it off to keep a strait that
            is one cell wide on this grid, as Gibraltar is at 1/8 degree.
        largest_only: Whether only the largest water body stays, which drops
            large lakes and neighbouring seas without touching the islands.
        mask_name: Name of the mask variable to add.
        lon: Longitude (or x) dimension name.
        lat: Latitude (or y) dimension name.

    Returns:
        The dataset with an ``int8`` variable ``mask_name`` (1 ocean, 0 land),
        the matching depth, and the settings in the attribute
        ``mask_history``.

    Raises:
        ValueError: ``min_depth`` is negative, or the attributes of the depth
            say that it is positive up.

    Example:
        >>> out = bathymetry_to_mask(ds, min_depth=20.0)  # doctest: +SKIP
        >>> bool(((out.bathymetry > 0) == out.mask).all())  # doctest: +SKIP
        True
    """
    if min_depth < 0:
        raise ValueError(f"min_depth must be >= 0; got {min_depth}")
    depth = ds[variable]
    if depth.attrs.get("positive") == "up":
        raise ValueError(
            f"{variable!r} is positive up, an elevation; pass a depth, positive down"
        )

    water = depth > 0
    ocean = ~remove_small_objects_2d(~water, area=min_area_cells, lon=lon, lat=lat)
    if remove_spurs:
        ocean = binary_opening_2d(
            ocean, footprint=np.ones((2, 2), dtype=bool), lon=lon, lat=lat
        )
    if fill_lakes:
        ocean = remove_small_objects_2d(ocean, area=min_area_cells, lon=lon, lat=lat)
    if largest_only:
        ocean = xr.apply_ufunc(
            _largest_body,
            ocean,
            input_core_dims=[[lat, lon]],
            output_core_dims=[[lat, lon]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[bool],
        )

    filled = xr.apply_ufunc(
        _nearest_water,
        depth,
        water,
        input_core_dims=[[lat, lon], [lat, lon]],
        output_core_dims=[[lat, lon]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[depth.dtype],
    ).transpose(*depth.dims)
    ocean = ocean.transpose(*depth.dims) & (filled > 0)
    floored = filled.clip(min=min_depth).where(ocean, 0).astype(depth.dtype)

    mask = ocean.astype(np.int8)
    mask.attrs = {
        "standard_name": "sea_binary_mask",
        "long_name": "Ocean mask",
        "units": "1",
        "flag_values": np.array([0, 1], dtype=np.int8),
        "flag_meanings": "land ocean",
    }
    floored.attrs = dict(depth.attrs)
    history = (
        f"bathymetry_to_mask(min_depth={min_depth}, "
        f"min_area_cells={min_area_cells}, fill_lakes={fill_lakes}, "
        f"remove_spurs={remove_spurs}, largest_only={largest_only})"
    )
    return ds.assign({variable: floored, mask_name: mask}).assign_attrs(
        mask_history=history
    )


def _largest_body(water: Bool[np.ndarray, "h w"]) -> Bool[np.ndarray, "h w"]:
    """The water body with the most cells, of those that share an edge."""
    bodies, _ = label(water)
    cells = np.bincount(bodies.ravel())
    cells[0] = 0  # land
    return (bodies == cells.argmax()) & water


def _nearest_water(
    depth: Float[np.ndarray, "h w"], water: Bool[np.ndarray, "h w"]
) -> Float[np.ndarray, "h w"]:
    """``depth``, with the depth of the nearest water cell on land."""
    if not water.any():
        return depth
    nearest = distance_transform_edt(
        ~water, return_distances=False, return_indices=True
    )
    return depth[tuple(nearest)]


def _attach_mask(ds: xr.Dataset, mask: xr.DataArray, name: str) -> xr.Dataset:
    return ds.assign_coords({name: mask})
