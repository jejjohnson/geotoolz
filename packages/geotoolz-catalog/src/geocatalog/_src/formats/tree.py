"""`load_tree`: the rows of a query, each as a node on its own grid."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pyproj
import rasterio
from geoarray import GeoArray, Grid, PixelWindow

from geocatalog._src._extras import missing_extra, require_extra
from geocatalog._src._plane import horizontal_plane
from geocatalog._src.backends.memory import _query_envelopes
from geocatalog._src.base import CatalogRow, GeoCatalog
from geocatalog._src.formats.raster import _band_axis
from geocatalog._src.utils.paths import _close_resolved_uri, _resolve_uri, _uri_name
from geocatalog._src.utils.retry import retry_transient_io


if TYPE_CHECKING:
    import xarray as xr

    from geocatalog._src.geoslice import GeoSlice


_ICECHUNK = "icechunk://"
_Bounds = tuple[float, float, float, float]


def load_tree(
    catalog: GeoCatalog,
    slice_: GeoSlice,
    *,
    group_by: Literal["id"] = "id",
    retries: int = 3,
    storage_options: dict[str, Any] | None = None,
    virtual_prefixes: tuple[str, ...] = (),
) -> xr.DataTree:
    """Load each row of a query as its own node, on its own pixels.

    Nothing is mosaicked or resampled: every scene keeps its CRS, its grid and
    its dtype, cropped to the whole pixels that cover ``slice_.bounds``. Use it
    before an algorithm that runs per scene, such as a matched filter or a
    cloud mask, and `load_raster` when you want one array on one grid.

    Rows are GeoTIFFs and other files rasterio reads, or the groups of an
    Icechunk collection. A group is read at the snapshot its row names, so
    rows of two snapshots each give their own.

    Args:
        catalog: A raster-kind catalog, on any backend.
        slice_: The box and interval to load. Its CRS selects the box only;
            its resolution is not used.
        group_by: ``"id"``, one node per row. An Icechunk row's node path is
            its group without the first part, so ``scenes/S2A_T30SYJ`` is at
            ``/S2A_T30SYJ`` and ``products/mf/S2A_T30SYJ`` at
            ``/mf/S2A_T30SYJ``. A file's is its name without the suffix.
        retries: Number of retries for a transient failure to open a remote
            file, as in `load_raster`.
        storage_options: obstore options for remote files, as in
            `load_raster`. Icechunk rows use `geocloud.credentials`.
        virtual_prefixes: Where the files of virtual scenes may be read from
            (`geocatalog.build.ingest_virtual`), e.g. ``("s3://bucket/",)``.

    Returns:
        A `DataTree`; `geoarray.from_datatree` gives ``{path: {variable:
        GeoArray}}``. A file's variable is ``values``, as in a group. A row
        whose footprint meets the box but whose pixels do not is left out.

    Raises:
        ValueError: No row has pixels in the slice, two rows have one node
            path or one under the other's, a group holds no array on a grid,
            or ``group_by`` is not ``"id"``.
        TypeError: The catalog is not of kind ``"raster"``.
        ImportError: The ``[xarray-raster]`` extra, or ``[icechunk]`` for
            Icechunk rows, is not installed.

    Example:
        >>> import geoarray
        >>> from geocatalog.load import load_tree
        >>> tree = load_tree(catalog, june)
        >>> scenes = geoarray.from_datatree(tree)
        >>> scenes["/S2A_20260603_T13SER"]["values"].res
        (20.0, 20.0)
    """
    try:
        from geoarray.interop.xarray import to_datatree
    except ImportError as exc:
        raise missing_extra("`load_tree`", "xarray-raster") from exc
    if group_by != "id":
        raise ValueError(f"load_tree: group_by must be 'id'; got {group_by!r}")
    if catalog.kind != "raster":
        raise TypeError(
            f"load_tree requires a raster-kind catalog; got {catalog.kind!r}"
        )
    rows: dict[str, CatalogRow] = {}
    for row in sorted(catalog.query(slice_).iter_rows(), key=lambda r: r.filepath):
        path = _node_path(row.filepath)
        if path in rows:
            raise ValueError(
                f"load_tree: {rows[path].filepath} and {row.filepath} both give "
                f"the node /{path}; query for one of them"
            )
        rows[path] = row
    _refuse_nested(rows)
    sessions: dict[tuple[str, str], Any] = {}
    nodes: dict[str, Mapping[str, GeoArray]] = {}
    for path, row in rows.items():
        if row.filepath.startswith(_ICECHUNK):
            carriers = _read_group(row.filepath, slice_, sessions, virtual_prefixes)
        else:
            carriers = _read_file(row.filepath, slice_, retries, storage_options)
        if carriers is not None:
            nodes[path] = carriers
    if not nodes:
        raise ValueError("load_tree: no catalog row has pixels in the slice")
    return to_datatree(nodes)


def _node_path(filepath: str) -> str:
    if not filepath.startswith(_ICECHUNK):
        return _uri_name(filepath).rpartition(".")[0] or _uri_name(filepath)
    cloud = require_extra("geocloud.icechunk", "icechunk", feature="An Icechunk row")
    _, group = cloud.parse_uri(filepath)
    return group.partition("/")[2]


def _refuse_nested(rows: Mapping[str, CatalogRow]) -> None:
    """A node's coordinates pass to the nodes under it, so none may have any."""
    for path, row in rows.items():
        parts = path.split("/")
        for depth in range(1, len(parts)):
            above = "/".join(parts[:depth])
            if above in rows:
                raise ValueError(
                    f"load_tree: {row.filepath} would be a node under "
                    f"{rows[above].filepath}; query for one of them"
                )


def _window(grid: Grid, slice_: GeoSlice) -> PixelWindow | None:
    """The pixels of ``grid`` that cover the slice's box; ``None`` if none do.

    The grid is brought to the box first, and only their overlap back to the
    grid: a box much larger than the scene has no faithful image in its CRS.
    """
    windows = [
        grid.window(native).to_slices()
        for box in _query_envelopes(slice_.bounds, slice_.crs, slice_.crs)
        for scene in _query_envelopes(grid.bounds, grid.crs, slice_.crs)
        for overlap in _overlaps(box, scene, slice_.crs)
        for bounds in _query_envelopes(overlap, slice_.crs, grid.crs)
        for native in _overlaps(grid.bounds, bounds, grid.crs)
    ]
    if not windows:
        return None
    # One window around them: a box split at 180 degrees gives two.
    rows, cols = (
        slice(min(part.start for part in parts), max(part.stop for part in parts))
        for parts in zip(*windows, strict=True)
    )
    height, width = grid.shape
    return PixelWindow.from_slices(rows, cols).intersection(
        PixelWindow(0, 0, width, height)
    )


def _overlaps(within: _Bounds, bounds: _Bounds, crs: Any) -> list[_Bounds]:
    """The parts of ``bounds`` in ``within``, in the longitudes of ``within``.

    190 and -170 degrees are one meridian: a grid can run from 0 to 360, or
    past 180, where a box runs from -180 to 180.
    """
    turns = (-360.0, 0.0, 360.0) if pyproj.CRS(crs).is_geographic else (0.0,)
    west, south, east, north = bounds
    parts = [
        (
            max(within[0], west + turn),
            max(within[1], south),
            min(within[2], east + turn),
            min(within[3], north),
        )
        for turn in turns
    ]
    return [part for part in parts if part[0] < part[2] and part[1] < part[3]]


def _read_file(
    filepath: str,
    slice_: GeoSlice,
    retries: int,
    storage_options: dict[str, Any] | None,
) -> dict[str, GeoArray] | None:
    resolved = _resolve_uri(filepath, storage_options=storage_options, prefer_gdal=True)
    try:
        with retry_transient_io(rasterio.open, resolved, retries=retries) as src:
            grid = Grid.from_affine(src.transform, src.crs.to_wkt(), src.shape)
            window = _window(grid, slice_)
            if window is None:
                return None
            rows, cols = window.to_slices()
            data = src.read(window=((rows.start, rows.stop), (cols.start, cols.stop)))
            bands = _band_axis([src], None)
            fill = src.nodata
    finally:
        _close_resolved_uri(resolved)
    cropped = grid.crop(window)
    carrier = GeoArray(
        data,
        cropped.transform,
        cropped.crs,
        fill_value=fill,
        dims=("band", "y", "x"),
        coords=() if bands is None else (bands,),
    )
    return {"values": carrier}


def _read_group(
    filepath: str,
    slice_: GeoSlice,
    sessions: dict[tuple[str, str], Any],
    virtual_prefixes: tuple[str, ...],
) -> dict[str, GeoArray] | None:
    """The grid arrays of an Icechunk group, cropped before they are read."""
    import xarray as xr
    from geoarray.interop.xarray import from_dataset

    cloud = require_extra("geocloud.icechunk", "icechunk", feature="An Icechunk row")
    ref, group = cloud.parse_uri(filepath)
    if (ref.uri, ref.ref) not in sessions:
        repo = cloud.open_repo(ref.uri, virtual_prefixes=virtual_prefixes)
        sessions[ref.uri, ref.ref] = repo.readonly_session(
            snapshot_id=cloud.resolve(repo, ref.ref)
        )

    def read(mask_and_scale: Any) -> xr.Dataset:
        return xr.open_zarr(
            sessions[ref.uri, ref.ref].store,
            group=group,
            consolidated=False,
            mask_and_scale=mask_and_scale,
        )

    # Unmasked: a uint16 scene stays uint16, with its fill value. Integers that
    # pack physical values (NetCDF) are unpacked, with NaN for nodata.
    ds = read(False)
    packed = {
        name: bool({"scale_factor", "add_offset"} & da.attrs.keys())
        for name, da in ds.variables.items()
    }
    if any(packed.values()):
        ds = read(packed)
        for name in (name for name, is_packed in packed.items() if is_packed):
            ds[name].encoding.pop("_FillValue", None)
            ds[name].attrs["fill_value"] = np.nan
    plane = horizontal_plane(ds)
    if plane is None:
        raise ValueError(f"load_tree: {filepath} holds no array on a grid")
    horizontal = plane.dims
    grid = GeoArray.from_xarray(plane).grid
    window = _window(grid, slice_)
    if window is None:
        return None
    cropped = ds.isel(dict(zip(horizontal, window.to_slices(), strict=True)))
    georeferences = [
        coord
        for coord in cropped.coords.values()
        if {"GeoTransform", "crs_wkt", "spatial_ref"} & coord.attrs.keys()
    ]
    for coord in georeferences:
        coord.attrs["GeoTransform"] = grid.crop(window).affine.to_gdal()
    if georeferences:
        # The transform is the grid. The stored centres can differ from the
        # crop's by rounding, and one row or column has no spacing: either way
        # `from_dataset` would refuse them.
        names = dict(zip(horizontal, ("y", "x"), strict=True))
        cropped = cropped.drop_vars(horizontal, errors="ignore").rename_dims(
            {old: new for old, new in names.items() if old != new}
        )
    return from_dataset(cropped)


__all__ = ["load_tree"]
