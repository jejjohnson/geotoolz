"""The CF Zarr group writer behind the Zarr sinks (`WriteZarr`, `WriteIcechunk`).

A group holds the Dataset that `GeoArray.to_xarray` builds, one data
variable per carrier: named dims, ``x`` and ``y`` centre coordinates, the
carrier's 1-D coordinates, and a 0-d ``spatial_ref`` coordinate (``crs_wkt``,
``GeoTransform`` in GDAL order) that each variable's ``grid_mapping``
names. geoarray's converters (`GeoArray.to_xarray`, `to_dataset`) are the
one source of that georeference and of the one-grid check; this module
only sets the Zarr encodings and writes the Dataset.

``spatial_ref`` is also listed in each variable's ``coordinates`` attribute,
so ``xr.open_zarr`` decodes it as a coordinate (not a data variable) with
its default ``decode_coords`` and ``GeoArray.from_xarray`` finds it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from geoarray import GeoArray

from geoops._src.geo import require_geoarray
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
    _xarray(feature)
    from geoarray.interop.xarray import to_dataset

    for gt in arrays.values():
        require_geoarray(gt, feature)
        if not 2 <= len(gt.shape) <= 4:
            raise GeoToolzIOError(
                f"Zarr output expects 2D to 4D data, found shape {gt.shape!r}."
            )
    try:
        # one grid, and shared dims with equal coordinates (never aligned)
        ds = to_dataset(arrays)
    except ValueError as exc:
        raise GeoToolzIOError(
            f"{feature} writes its arrays into one group, so they must share "
            f"one grid, their dims and their coordinates: {exc}"
        ) from exc
    for name in arrays:
        var = ds[name]
        fill = var.attrs.get("fill_value")
        if isinstance(fill, float | np.floating) and not np.isfinite(fill):
            # Zarr metadata is strict JSON in Icechunk, which rejects NaN;
            # the `_FillValue` encoding (base64 in Zarr v3) carries this
            # fill, and `GeoArray.from_xarray` reads it from there.
            del var.attrs["fill_value"]
        encoding = dict(var.encoding)
        if chunks:
            encoding["chunks"] = tuple(
                int(chunks.get(str(dim), size))
                for dim, size in zip(var.dims, var.shape, strict=True)
            )
        extra = [str(c) for c in var.coords if c not in var.dims]
        encoding["coordinates"] = " ".join(sorted(extra))
        ds[name].encoding = encoding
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
    the root (``None``, ``""`` or ``"/"``), every array of the root is
    replaced and its child groups are kept.

    Args:
        store: A Zarr store URI or a Zarr store object (a mapping or a
            ``zarr.abc.store.Store``, e.g. an Icechunk session's store).
        group: The group path; ``None``, ``""`` or ``"/"`` writes at the root.
        arrays: Carriers by variable name; all on one grid.
        chunks: Chunk size per dim name.
        feature: The operator's name, for error messages.
    """
    ds = cf_dataset(arrays, chunks=chunks, feature=feature)
    path = (group or "").strip("/")
    if path:
        ds.to_zarr(store, group=path, mode="w", consolidated=False)
        return
    import zarr

    # mode="w" at the root would delete the child groups too: drop the
    # root's own arrays (the previous root Dataset, its coordinates
    # included) and append the new one
    root = zarr.open_group(store, mode="a")
    for name in list(root.array_keys()):
        del root[name]
    ds.to_zarr(store, mode="a", consolidated=False)
