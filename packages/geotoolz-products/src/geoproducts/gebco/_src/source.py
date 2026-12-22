"""Bathymetry adapter: one box of a global elevation grid, over OPeNDAP."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from geocontracts import (
    BATHYMETRY,
    ELEVATION,
    LAND_MASK,
    BBox,
    DepthRange,
    PressureLevels,
    TimeRange,
    Variable,
    apply_cf_attrs,
)

from geoproducts._src.archive import DatasetInfo, DataSource
from geoproducts._src.cache import cache_path
from geoproducts._src.extras import require
from geoproducts._src.files import atomic_path
from geoproducts.gebco._src.catalog import GEBCO_DATASETS


if TYPE_CHECKING:
    import xarray as xr


# What the grids call things -> what we call them.
_NAMES = {"z": "elevation", "latitude": "lat", "longitude": "lon"}
_DEFAULT = (BATHYMETRY, LAND_MASK)
# Cells per OPeNDAP request. DAP2 sends int16 as 4 bytes, so this is 256 MB.
_MAX_CELLS = 2**26


class GEBCOSource(DataSource):
    """Depth, land mask and elevation in a box of a 15 arc-second global grid.

    A request fetches only its box from a public OPeNDAP server (no login), and
    keeps it as a NetCDF file in the request cache. The file records what it is
    (``release``, ``doi``, ``source_url``) and ``elevation_sha256``, the checksum
    of its elevations, so a basin can be rebuilt and compared exactly. With
    ``path=`` nothing is fetched: the box is read from a file you already have.

    Longitudes increase through the box, in its own convention: a box from 170
    to -170 comes back as 170 to 190. Cells below sea level on land, such as the
    Caspian Sea, are water here; `xrops.transforms.remove_small_objects_2d`
    drops such a sea from a mask.

    Needs ``pip install 'geotoolz-products[gebco]'``.

    Examples:
        >>> from geocontracts import BBox
        >>> source = GEBCOSource()
        >>> source.describe("gebco_2026").title
        'GEBCO_2026 Grid (15 arc-seconds, ice surface)'
        >>> gulf_stream = BBox(lon_min=-82, lon_max=-40, lat_min=25, lat_max=45)
        >>> ds = source.open(bbox=gulf_stream)  # doctest: +SKIP
        >>> ds["bathymetry"].dims  # doctest: +SKIP
        ('lat', 'lon')
    """

    source_id = "gebco"

    # ---- DataSource API ---------------------------------------------------

    def list_datasets(self) -> list[DatasetInfo]:
        return list(GEBCO_DATASETS.values())

    def describe(self, dataset_id: str) -> DatasetInfo:
        try:
            return GEBCO_DATASETS[dataset_id]
        except KeyError:
            raise KeyError(
                f"Unknown gebco dataset {dataset_id!r}; known: {sorted(GEBCO_DATASETS)}"
            ) from None

    def download(
        self,
        dataset_id: str,
        output: Path,
        *,
        variables: list[str | Variable] | None = None,
        bbox: BBox | None = None,
        time: TimeRange | None = None,
        depth: DepthRange | None = None,
        levels: PressureLevels | None = None,
        stride: int = 1,
        **extras: Any,
    ) -> Path:
        """Fetch the elevations of ``bbox`` into the NetCDF file ``output``.

        The file always holds ``elevation``, from which `open` derives the rest,
        so ``variables`` changes nothing here.

        Args:
            dataset_id: A key of `GEBCO_DATASETS`.
            output: The file to write.
            variables: Ignored.
            bbox: The box, required: the global grid is 7 GB.
            time: Ignored; the grid has no time.
            depth: Ignored.
            levels: Ignored.
            stride: Keep every ``stride``-th cell in each direction (see `open`).
            **extras: None are known; any raises ``TypeError``.

        Returns:
            ``output``.
        """
        _refuse(extras)
        info = self.describe(dataset_id)
        if bbox is None:
            raise ValueError(
                "bbox is required: the global grid is 7 GB. For the whole grid, "
                "download the file yourself and pass path= to open()."
            )
        url = info.extras["url"]
        ds = _read(url, bbox, stride)
        ds.attrs = {
            "title": info.title,
            "release": dataset_id,
            "doi": info.doi,
            "license": info.license,
            "source_url": url,
            "elevation_sha256": _checksum(ds["elevation"].values),
        }
        # without the server's chunk sizes and fill values
        for name in ds.variables:
            ds[name].encoding = {}
        with atomic_path(output) as tmp:
            ds.to_netcdf(
                tmp,
                engine="netcdf4",
                encoding={"elevation": {"zlib": True, "complevel": 1}},
            )
        return Path(output)

    def open(
        self,
        dataset_id: str = "gebco_2026",
        *,
        path: str | Path | None = None,
        variables: list[str | Variable] | None = None,
        bbox: BBox | None = None,
        time: TimeRange | None = None,
        depth: DepthRange | None = None,
        levels: PressureLevels | None = None,
        stride: int = 1,
        **extras: Any,
    ) -> xr.Dataset:
        """Open the cells whose centres are in ``bbox``.

        Args:
            dataset_id: ``"gebco_2026"``, ``"gebco_2026_sub_ice"`` or
                ``"etopo_2022_15s"``.
            path: Read this file instead of the server: a GEBCO or ETOPO NetCDF
                file, global or regional, with longitudes in ``[-180, 180]``.
                Its own attributes are kept, and nothing is cached.
            variables: Any of ``bathymetry``, ``land_mask`` and ``elevation``.
                ``None`` gives the first two.
            bbox: The box, in either longitude convention; it may cross the
                antimeridian. Required, unless ``path`` is a file to read whole.
            time: Ignored; the grid has no time.
            depth: Ignored.
            levels: Ignored.
            stride: Keep every ``stride``-th cell in each direction, counted from
                the corner of the grid. It samples and does not average, so
                use it for a quick look or for a basin too large to fetch: 42
                by 20 degrees is 200 MB at ``stride=1`` and 12 MB at 4.
            **extras: None are known; any raises ``TypeError``.

        Returns:
            On ``(lat, lon)``, both increasing: ``bathymetry`` (float32, m,
            positive down, 0 on land), ``land_mask`` (int8, 1 where the elevation
            is 0 or more) and, on request, ``elevation`` (m, positive up).

        Raises:
            KeyError: An unknown ``dataset_id`` or variable.
            ValueError: No ``bbox`` for the server, or no cell in it.
            ImportError: The ``[gebco]`` extra is missing.
        """
        _refuse(extras)
        self.describe(dataset_id)
        wanted = self._resolve_variables(variables) or list(_DEFAULT)
        known = (*_DEFAULT, ELEVATION)
        if missing := [v.name for v in wanted if v not in known]:
            raise KeyError(f"{missing} not in {[v.name for v in known]}")
        xr = require("xarray", "geoproducts.gebco", "gebco")
        if path is not None:
            return _derive(_read(path, bbox, stride), wanted)
        request = {
            "bbox": [float(edge) for edge in bbox.bounds] if bbox else None,
            "stride": stride,
        }
        cached = cache_path(self.source_id, dataset_id, request)
        if not cached.exists():
            self.download(dataset_id, cached, bbox=bbox, stride=stride)
        with xr.open_dataset(cached, engine="netcdf4") as ds:
            return _derive(ds.load(), wanted)


def _refuse(extras: dict[str, Any]) -> None:
    if extras:
        raise TypeError(f"unexpected keyword arguments: {sorted(extras)}")


def _checksum(values: np.ndarray) -> str:
    """SHA-256 of the values, whatever the byte order of the machine."""
    little = np.ascontiguousarray(values, dtype=values.dtype.newbyteorder("<"))
    return hashlib.sha256(little.data).hexdigest()


def _derive(ds: xr.Dataset, wanted: list[Variable]) -> xr.Dataset:
    """The ``wanted`` variables from ``elevation``, with their CF attributes."""
    elevation = ds["elevation"]
    out = ds.drop_vars(list(ds.data_vars))
    for variable in wanted:
        if variable == BATHYMETRY:
            # 0 - z, as -z gives a negative zero
            da = (0.0 - elevation.astype("float32")).clip(min=0.0)
            da.attrs = {"positive": "down"}
        elif variable == LAND_MASK:
            da = (elevation >= 0).astype("int8")
            da.attrs = {}
        else:
            da = elevation.copy()
            da.attrs = {"positive": "up"}
        out[variable.name] = apply_cf_attrs(da, variable)
    return out


def _read(source: str | Path, bbox: BBox | None, stride: int) -> xr.Dataset:
    """``elevation`` in ``bbox`` from a URL or a file, in memory."""
    xr = require("xarray", "geoproducts.gebco", "gebco")
    require("netCDF4", "geoproducts.gebco", "gebco")
    if stride < 1:
        raise ValueError(f"stride must be 1 or more; got {stride}")
    with xr.open_dataset(source, engine="netcdf4") as ds:
        ds = ds.rename({k: v for k, v in _NAMES.items() if k in ds.variables})
        if "elevation" not in ds.data_vars:
            raise ValueError(
                f"{source} has no 'elevation' or 'z' variable; it has "
                f"{sorted(ds.data_vars)}"
            )
        ds = ds[["elevation"]].reset_coords(drop=True)
        lat, lon = ds["lat"].values, ds["lon"].values
        if lon.max() > 180.0:
            raise ValueError(
                f"{source} has longitudes up to {lon.max()}; they must be in "
                "[-180, 180], as GEBCO and ETOPO publish them"
            )
        south, north = (-90.0, 90.0) if bbox is None else (bbox.lat_min, bbox.lat_max)
        spans = [(-180.0, 180.0, 0.0)] if bbox is None else _spans(bbox)
        if stride > 1 and len(spans) > 1 and lon.size % stride:
            raise ValueError(
                f"stride={stride} does not divide the {lon.size} longitudes, so the "
                "spacing would jump at the antimeridian"
            )
        rows = _indices(lat, south, north, stride)
        parts = []
        for west, east, shift in spans:
            columns = _indices(lon, west, east, stride)
            if columns is None or rows is None:
                continue
            part = _load(ds.isel(lon=columns), rows)
            parts.append(part.assign_coords(lon=part["lon"] + shift))
        if not parts:
            raise ValueError(f"no cell of {source} is in {bbox}")
        attrs = {name: ds[name].attrs for name in ("lat", "lon")}
        # a grid registered on its lines has both -180 and 180
        out = xr.concat(parts, dim="lon", combine_attrs="override")
        out = out.drop_duplicates("lon").sortby("lat")
        for name, values in attrs.items():
            out[name].attrs = values
        return out


def _spans(bbox: BBox) -> list[tuple[float, float, float]]:
    """``(west, east, shift)`` of each part of ``bbox`` in ``[-180, 180]``.

    Adding ``shift`` to the longitudes of a part gives them in the box's own
    convention, increasing from one part to the next. `BBox.split_antimeridian`
    does not: it returns a box from 0 to 360 as one from -180 to 180.
    """
    shift = 360.0 * ((bbox.lon_min + 180.0) // 360.0)
    west = bbox.lon_min - shift
    east = west + bbox.width
    if east <= 180.0:
        return [(west, east, shift)]
    return [(west, 180.0, shift), (-180.0, east - 360.0, shift + 360.0)]


def _indices(values: np.ndarray, low: float, high: float, stride: int) -> slice | None:
    """Every ``stride``-th index, from 0, whose value is in ``[low, high]``."""
    sampled = np.arange(0, values.size, stride)
    inside = sampled[(values[sampled] >= low) & (values[sampled] <= high)]
    if inside.size == 0:
        return None
    return slice(int(inside[0]), int(inside[-1]) + 1, stride)


def _load(ds: xr.Dataset, rows: slice) -> xr.Dataset:
    """Read ``rows`` in blocks a server accepts in one request."""
    xr = require("xarray", "geoproducts.gebco", "gebco")
    step = max(1, _MAX_CELLS // ds.sizes["lon"]) * rows.step
    blocks = [
        ds.isel(lat=slice(start, min(start + step, rows.stop), rows.step)).load()
        for start in range(rows.start, rows.stop, step)
    ]
    return blocks[0] if len(blocks) == 1 else xr.concat(blocks, dim="lat")
