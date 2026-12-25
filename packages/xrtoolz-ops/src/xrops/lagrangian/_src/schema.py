"""The trajectory schema: what every trajectory Dataset in xrops holds."""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr


#: The CF attributes of the two position variables.
POSITION_ATTRS: dict[str, dict[str, str]] = {
    "lon": {
        "standard_name": "longitude",
        "long_name": "longitude",
        "units": "degrees_east",
    },
    "lat": {
        "standard_name": "latitude",
        "long_name": "latitude",
        "units": "degrees_north",
    },
}


def make_trajectory(
    lon: Any, lat: Any, *, time: Any, particle_id: Any | None = None
) -> xr.Dataset:
    """A trajectory Dataset from arrays of positions.

    Args:
        lon: Longitudes in degrees, shape (particle, time).
        lat: Latitudes in degrees, shape (particle, time).
        time: The times, ``datetime64``, shape (time,).
        particle_id: Integer ids, shape (particle,), kept in their dtype, or
            ``None`` for 0, 1, ….

    Returns:
        The Dataset, with the attributes of the schema. It is not validated.
    """
    lon, lat = np.asarray(lon), np.asarray(lat)
    ids = np.arange(lon.shape[0]) if particle_id is None else np.asarray(particle_id)
    dims = ("particle", "time")
    return xr.Dataset(
        {
            "lon": (dims, lon, POSITION_ATTRS["lon"]),
            "lat": (dims, lat, POSITION_ATTRS["lat"]),
        },
        coords={
            "time": ("time", np.asarray(time), {"standard_name": "time"}),
            "particle_id": (
                "particle",
                ids,
                {"cf_role": "trajectory_id"},
            ),
        },
        attrs={"featureType": "trajectory"},
    )


def validate_trajectory(ds: xr.Dataset) -> xr.Dataset:
    """Check that a Dataset follows the trajectory schema, and return it.

    The schema is in the docstring of :mod:`xrops.lagrangian`. Every problem is
    listed in one error, so a reader of drifter files can fix them in one go.
    Positions are not read, so a dask-backed Dataset stays lazy.

    Args:
        ds: The Dataset to check.

    Returns:
        ``ds``, unchanged.

    Raises:
        TypeError: If ``ds`` is not a Dataset.
        ValueError: If it does not follow the schema.

    Example:
        >>> import xarray as xr
        >>> validate_trajectory(xr.Dataset({"lon": ("particle", [0.0])}))
        Traceback (most recent call last):
        ...
        ValueError: not a trajectory Dataset (see xrops.lagrangian): ...
    """
    if not isinstance(ds, xr.Dataset):
        raise TypeError(f"expected a trajectory xr.Dataset, got {type(ds).__name__}")
    found: list[str] = []
    missing = [dim for dim in ("particle", "time") if dim not in ds.dims]
    if missing:
        found.append(f"missing dims {missing}")
    for name, attrs in POSITION_ATTRS.items():
        if name not in ds.data_vars:
            found.append(f"missing data variable {name!r}")
            continue
        if set(ds[name].dims) != {"particle", "time"}:
            found.append(
                f"{name!r} must have the dims ('particle', 'time'), got {ds[name].dims}"
            )
        for key in ("standard_name", "units"):
            if ds[name].attrs.get(key) != attrs[key]:
                found.append(
                    f"{name!r} must have {key}={attrs[key]!r}, "
                    f"got {ds[name].attrs.get(key)!r}"
                )
    if "time" not in ds.coords:
        found.append("missing coordinate 'time'")
    elif ds["time"].dims != ("time",) or ds["time"].dtype.kind != "M":
        found.append(
            "'time' must be a datetime64 coordinate on the dim 'time', got "
            f"{ds['time'].dtype} on {ds['time'].dims}"
        )
    if "particle_id" not in ds.coords:
        found.append("missing coordinate 'particle_id'")
    elif ds["particle_id"].dims != ("particle",) or not np.issubdtype(
        ds["particle_id"].dtype, np.integer
    ):
        found.append(
            "'particle_id' must be an integer coordinate on the dim 'particle', got "
            f"{ds['particle_id'].dtype} on {ds['particle_id'].dims}"
        )
    if ds.attrs.get("featureType") != "trajectory":
        found.append(
            "the attribute featureType must be 'trajectory', got "
            f"{ds.attrs.get('featureType')!r}"
        )
    if found:
        raise ValueError(
            "not a trajectory Dataset (see xrops.lagrangian): " + "; ".join(found)
        )
    return ds


def path_of(ds: xr.Dataset) -> np.ndarray:
    """The positions as (time, particle, 2), NaN in both columns or in none."""
    path = np.stack(
        [ds[name].transpose("time", "particle").values for name in ("lon", "lat")],
        axis=-1,
    ).astype(float)
    return np.where(np.isfinite(path).all(axis=-1, keepdims=True), path, np.nan)
