"""The CF Zarr group writer the Zarr sinks share (`WriteZarr`, `WriteIcechunk`).

A group holds the Dataset that `GeoArray.to_xarray` builds, one data
variable per carrier: named dims, ``x`` and ``y`` centre coordinates, the
carrier's 1-D coordinates, and a 0-d ``spatial_ref`` coordinate (``crs_wkt``,
``GeoTransform`` in GDAL order) that each variable's ``grid_mapping``
names. geoarray's converter is the one source of that georeference; this
module only turns the carriers into one Dataset and writes it.

``spatial_ref`` is also listed in each variable's ``coordinates`` attribute,
so ``xr.open_zarr`` decodes it as a coordinate (not a data variable) with
its default ``decode_coords`` and ``GeoArray.from_xarray`` finds it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from geoarray import GeoArray

from geoops._src.geo import require_geoarray, require_grid_match
from geoops.io._src.errors import GeoToolzIOError


#: The value name of a carrier written alone (a carrier has no name of its own).
DEFAULT_NAME = "values"


def _xarray(feature: str) -> Any:
    try:
        import xarray
        import zarr  # noqa: F401  (xarray's zarr backend needs it)
    except ImportError as exc:
        # GeoToolzIOError (not ImportError) is the Zarr sinks' documented
        # contract; the message still names the extra to install.
        raise GeoToolzIOError(
            f"{feature} requires the optional zarr dependency; install it "
            "with `pip install 'geotoolz-ops[zarr]'`."
        ) from exc
    return xarray


def cf_dataset(
    arrays: Mapping[str, GeoArray],
    *,
    chunks: Mapping[str, int] | None = None,
    feature: str,
) -> Any:
    """The CF Dataset of ``arrays``, one data variable per name.

    Args:
        arrays: Carriers by variable name; all on one grid.
        chunks: Chunk size per dim name; dims not named keep their size.
        feature: The operator's name, for error messages.

    Raises:
        TypeError: A value is not a `GeoArray`.
        GeoToolzIOError: The zarr extra is missing, a carrier is not 2-D to
            4-D, or the carriers disagree on a shared dim or coordinate.
    """
    xr = _xarray(feature)
    variables: dict[str, Any] = {}
    for name, gt in arrays.items():
        require_geoarray(gt, feature)
        if not 2 <= len(gt.shape) <= 4:
            raise GeoToolzIOError(
                f"Zarr output expects 2D to 4D data, found shape {gt.shape!r}."
            )
        da = gt.to_xarray()
        fill = da.attrs.get("fill_value")
        if isinstance(fill, float | np.floating) and not np.isfinite(fill):
            # Zarr metadata is strict JSON in Icechunk, which rejects NaN;
            # the `_FillValue` encoding (base64 in Zarr v3) carries this
            # fill, and `GeoArray.from_xarray` reads it from there.
            del da.attrs["fill_value"]
        if chunks:
            da.encoding["chunks"] = tuple(
                int(chunks.get(str(dim), size))
                for dim, size in zip(da.dims, da.shape, strict=True)
            )
        variables[name] = da
    first = next(iter(arrays.items()), None)
    for name, gt in arrays.items():
        if first is not None and name != first[0]:
            try:
                require_grid_match(first[1], gt, feature, names=(first[0], name))
            except ValueError as exc:
                raise GeoToolzIOError(
                    f"{feature} writes its arrays into one group, so they must "
                    f"share their dims and grid: {exc}"
                ) from exc
    try:
        # `join="exact"`: carriers on different grids are refused, never
        # padded onto the union of their coordinates.
        xr.align(*variables.values(), join="exact")
        ds = xr.Dataset(variables)
    except ValueError as exc:
        raise GeoToolzIOError(
            f"{feature} writes its arrays into one group, so they must share "
            f"their dims and coordinates: {exc}"
        ) from exc
    for name, da in variables.items():
        extra = [str(c) for c in da.coords if c not in da.dims]
        ds[name].encoding = {**da.encoding, "coordinates": " ".join(sorted(extra))}
    return ds


def write_cf_group(
    store: Any,
    group: str | None,
    arrays: Mapping[str, GeoArray],
    *,
    chunks: Mapping[str, int] | None = None,
    feature: str,
) -> None:
    """Write ``arrays`` as one CF group of ``store``, replacing that group.

    Other groups of the store are kept. A named group is replaced whole; at
    the root, only the arrays this write names are replaced, so the
    store's groups survive.

    Args:
        store: A Zarr store URI or a Zarr store object (a mapping or a
            ``zarr.abc.store.Store``, e.g. an Icechunk session's store).
        group: The group path; ``None`` writes at the root.
        arrays: Carriers by variable name; all on one grid.
        chunks: Chunk size per dim name.
        feature: The operator's name, for error messages.
    """
    ds = cf_dataset(arrays, chunks=chunks, feature=feature)
    if group:
        ds.to_zarr(store, group=group, mode="w", consolidated=False)
        return
    import zarr

    root = zarr.open_group(store, mode="a")
    for name in ds.variables:
        if str(name) in root:
            del root[str(name)]
    ds.to_zarr(store, mode="a", consolidated=False)
