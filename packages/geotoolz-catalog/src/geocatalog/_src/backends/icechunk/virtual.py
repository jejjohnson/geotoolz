"""Existing files as scenes of an Icechunk collection, without copying pixels."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
from geoarray import GeoArray
from geoarray.coords import SpectralAxis

from geocatalog._src._extras import require_extra
from geocatalog._src.backends.icechunk.catalog import IcechunkGeoCatalog
from geocatalog._src.backends.icechunk.schema import SOURCE_ATTR
from geocatalog._src.backends.icechunk.transaction import grid_of
from geocatalog._src.base import GeoCatalogError
from geocatalog._src.utils.uri import parse_uri


if TYPE_CHECKING:
    import xarray as xr
    from geocloud.files import ObjectInfo


_FEATURE = "`ingest_virtual`"
_TIFF = (".tif", ".tiff")
#: Units of x and y that no CRS uses: kilometres, and the scan angles of a
#: geostationary imager, which need the satellite's height.
_SCALED = {"km", "kilometer", "kilometers", "kilometre", "kilometres"}
_SCALED |= {"rad", "radian", "radians", "microradian"}
_HDF5 = (".nc", ".nc4", ".h5", ".hdf5", ".he5")


class VirtualIngestError(GeoCatalogError, ValueError):
    """A file's tiles cannot be referenced one by one.

    Read such a file and write its pixels instead, with
    `IcechunkGeoCatalog.transaction` and ``put``.
    """


@dataclasses.dataclass(frozen=True)
class SwathGeoreference:
    """How `ingest_virtual` places files in sensor geometry: per-pixel lat/lon.

    A swath has no affine grid. Its place is a latitude and a longitude per
    pixel, which come in a file of their own, and a lookup table (GLT) that
    says which pixel each cell of a map grid takes. Both are small and are
    written into the collection; the radiance stays in its file.

    The files are EMIT L1B granules, as `geoproducts.emit.open_l1b` reads
    them, so the group has the same variables: ``radiance``, ``lat``, ``lon``,
    ``glt_x``, ``glt_y``, and the bands' ``wavelength`` and ``fwhm``.

    Args:
        loc: Radiance URL → the URL of its LOC file.

    Example:
        >>> from geocatalog.build import SwathGeoreference
        >>> place = SwathGeoreference(loc=lambda url: url.replace("_RAD_", "_LOC_"))
        >>> place.loc("s3://bucket/EMIT_L1B_RAD_001_x.nc")
        's3://bucket/EMIT_L1B_LOC_001_x.nc'
    """

    loc: Callable[[str], str]


def ingest_virtual(
    catalog: IcechunkGeoCatalog,
    urls: Iterable[str],
    *,
    key: Callable[[str], str],
    row: Callable[[str], Mapping[str, Any]],
    message: str,
    branch: str = "main",
    georeference: SwathGeoreference | None = None,
) -> str:
    """Add files to a collection as references to their own tiles.

    Each file becomes one group and one row, all in one commit. No pixel is
    copied: a chunk of the group is a *virtual chunk*, the location, offset
    and length of a tile in the file, and a read fetches it from there. Only
    the coordinates and the georeference are written, so the group opens with
    ``GeoArray.from_xarray`` like any other.

    A GeoTIFF gives one ``(band, y, x)`` array named ``values``. A NetCDF-4 or
    HDF5 file keeps the variables of its root group. A swath, with
    ``georeference=SwathGeoreference(…)``, opens with ``GeoSwath.from_xarray``.

    Ingesting a file again under the same key changes nothing, not even its
    row, and if every file is there already no commit is made.

    The files must stay where they are. A read checks that a file has not
    changed since it was ingested, by its modification time, and fails if it
    has. To read, authorise the prefixes the files are under: the bucket or
    host for remote files (``"s3://bucket/"``), the directory for local ones
    (``load_tree(…, virtual_prefixes=…)``).

    Args:
        catalog: The collection to add to.
        urls: The files: tiled TIFF (COG), NetCDF-4 or HDF5, chosen by suffix.
            ``s3://``, ``gs://``, ``https://`` or local paths, read with the
            credentials `geocloud.credentials` holds. Meant for a site or a
            campaign: Icechunk's commit memory grows with the repository.
        key: URL → the new group's path, such as ``"scenes/S2A_20260603"``.
        row: URL → the row: ``kind``, ``start_time``, ``end_time`` and extras.
        message: The commit message.
        branch: The branch to commit to; a new name makes one.
        georeference: How the files say where they are. ``None`` for files on
            a regular grid; a `SwathGeoreference` for swaths.

    Returns:
        The snapshot id of the commit, or of the branch if nothing was new.

    Raises:
        VirtualIngestError: A file's tiles are not independent byte ranges
            (JPEG 2000, a striped TIFF, an unsupported compression), it has an
            internal mask or missing tiles, or no readable georeference.
            Nothing is committed.
        CatalogConflictError: A key exists on the branch, for another file or
            for an earlier version of this one.
        CollectionSchemaError: A row does not fit the schema.
        ValueError: A URL carries a signature, which would be stored, or is
            under a scheme Icechunk cannot reference.
        ImportError: The ``[virtual]`` extra, or ``[swath]`` for swaths, is
            not installed.

    Example:
        >>> from geocatalog.build import ingest_virtual
        >>> snapshot = ingest_virtual(
        ...     catalog,
        ...     ["s3://cogs/T13SER_20260603_B12.tif"],
        ...     key=lambda url: "scenes/" + url.rpartition("/")[2].removesuffix(".tif"),
        ...     row=lambda url: {"kind": "scene", "start_time": t0, "end_time": t0},
        ...     message="S2 B12, June 2026",
        ... )
    """
    require_extra("virtualizarr", "virtual", feature=_FEATURE)
    files = require_extra("geocloud.files", "virtual", feature=_FEATURE)
    sources = {url: _location(url) for url in urls}
    prefixes = sorted({_prefix(location) for location in sources.values()})
    writable = _declare(catalog, prefixes)
    with writable.transaction(branch=branch, message=message) as txn:
        for url, location in sources.items():
            loc = None if georeference is None else _location(georeference.loc(url))
            infos = [files.info(uri) for uri in (location, loc) if uri is not None]
            source = [_identity(info) for info in infos]
            path = key(url)
            if txn.attrs(path).get(SOURCE_ATTR) == source:
                continue
            dataset = _virtual_dataset(url, location, loc)
            dataset.attrs[SOURCE_ATTR] = source
            txn.put_virtual(path, dataset, row(url), modified=infos[0].last_modified)
    assert txn.snapshot is not None
    return txn.snapshot


def _identity(info: ObjectInfo) -> dict[str, Any]:
    """What tells a file from another version of it, as JSON."""
    modified = info.last_modified
    return {
        "url": info.uri,
        "size": info.size,
        "last_modified": None if modified is None else modified.isoformat(),
        "e_tag": info.e_tag,
    }


def _location(url: str) -> str:
    """The absolute URL of a file, as its references will name it."""
    store = require_extra("geocloud.store", "virtual", feature=_FEATURE)
    local = store.local_path(url)
    if local is not None:
        return local.expanduser().absolute().as_uri()
    parts = parse_uri(url)
    if parts.query or "@" in parts.netloc:
        host = parts.netloc.rpartition("@")[2]
        raise ValueError(
            f"{parts.scheme}://{host}{parts.path}: a signed URL would be "
            "stored in the collection; pass the plain URL and register its "
            "credentials with geocloud.credentials"
        )
    return str(url)


def _prefix(location: str) -> str:
    """The container a file is under: its bucket or host, or its directory."""
    parts = parse_uri(location)
    if parts.is_local:
        return location.rpartition("/")[0] + "/"
    return f"{parts.scheme}://{parts.netloc}/"


def _declare(
    catalog: IcechunkGeoCatalog, prefixes: Iterable[str]
) -> IcechunkGeoCatalog:
    """The catalog on a repository whose config has a container per prefix.

    The config is not versioned. A container that nothing refers to, after a
    failed ingest, is harmless.
    """
    cloud = require_extra("geocloud.icechunk", "virtual", feature=_FEATURE)
    repo = cloud.open_repo(catalog.uri)
    config = repo.config
    known = set(config.virtual_chunk_containers or {})
    missing = [prefix for prefix in prefixes if prefix not in known]
    if missing:
        for prefix in missing:
            config.set_virtual_chunk_container(cloud.virtual_container(prefix))
        repo = repo.reopen(config=config)
        repo.save_config()
    return dataclasses.replace(catalog, repo=repo)


def _virtual_dataset(url: str, location: str, loc: str | None) -> xr.Dataset:
    """The file as a CF Dataset of virtual arrays, ready to write."""
    suffix = parse_uri(location).suffix.lower()
    if suffix not in (*_TIFF, *_HDF5):
        raise VirtualIngestError(
            f"{url}: not a tiled TIFF, NetCDF-4 or HDF5 file; read it and write "
            "its pixels with IcechunkGeoCatalog.transaction"
        )
    try:
        if loc is not None:
            return _swath(location, loc)
        dataset = _tiff(location) if suffix in _TIFF else _hdf5(location)
        grid_of(dataset)
    except Exception as exc:
        # async-tiff raises an exception class it does not export. Anything
        # else, such as a file that is not there, is not about its layout.
        if not (
            isinstance(exc, ValueError | NotImplementedError)
            or type(exc).__module__ == "async_tiff"
        ):
            raise
        raise VirtualIngestError(
            f"{url}: its tiles cannot be referenced ({exc}); read it and write "
            "its pixels with IcechunkGeoCatalog.transaction"
        ) from exc
    return dataset


def _parse(location: str, parser: Any) -> Any:
    """The file as a read-only Zarr store of references, VirtualiZarr's own."""
    registry = require_extra("obspec_utils.registry", "virtual", feature=_FEATURE)
    store = require_extra("geocloud.store", "virtual", feature=_FEATURE)
    root = "file://" if location.startswith("file:") else _prefix(location)
    return parser(
        url=location,
        registry=registry.ObjectStoreRegistry({root: store.get_obstore(location)}),
    )


def _tiff(location: str) -> xr.Dataset:
    """A COG's full-resolution bands, on the grid `geocloud.cog` reads."""
    import xarray as xr

    cog = require_extra("geocloud.cog", "virtual", feature=_FEATURE)
    virtual_tiff = require_extra("virtual_tiff", "virtual", feature=_FEATURE)
    enums = require_extra("async_tiff.enums", "virtual", feature=_FEATURE)
    source = cog.CogSource.open(location)
    if 0 in source.ifd.tile_byte_counts:
        raise VirtualIngestError("some of its tiles are missing")
    if source.level.mask_ifd is not None:
        raise VirtualIngestError("its internal mask would be lost")
    if (
        source.ifd.predictor == enums.Predictor.FloatingPoint
        and source.ifd.planar_configuration == enums.PlanarConfiguration.Chunky
        and source.shape[0] > 1
    ):
        # imagecodecs fails on these when the scene is read.
        raise VirtualIngestError(
            "its bands are interleaved by pixel under a floating-point predictor"
        )
    domain = source.domain
    # The Dataset `to_xarray` makes of this carrier, its pixels then replaced.
    like = GeoArray(
        np.broadcast_to(np.zeros((), source.dtype), source.shape),
        domain.grid.transform,
        domain.grid.crs,
        fill_value=domain.nodata,
        dims=("band", "y", "x"),
        coords=()
        if domain.band_names is None
        else (SpectralAxis(names=domain.band_names),),
    ).to_xarray()
    manifests = _parse(location, virtual_tiff.VirtualTIFF(ifd=0))
    band = manifests.to_virtual_dataset(loadable_variables=[])["0"]
    if "band" not in band.dims:
        band = band.expand_dims("band")
    # The nodata as the parser encodes it for Zarr, which has no NaN attribute.
    attrs = {k: v for k, v in like.attrs.items() if k != "fill_value"}
    attrs |= {k: v for k, v in band.attrs.items() if k == "_FillValue"}
    attrs["grid_mapping"] = "spatial_ref"
    values = xr.Variable(like.dims, band.data, attrs)
    return xr.Dataset({"values": values}, coords=like.coords)


def _hdf5(location: str) -> xr.Dataset:
    """The variables of a NetCDF-4 file's root group, with its coordinates."""
    import xarray as xr

    parsers = require_extra("virtualizarr.parsers", "virtual", feature=_FEATURE)
    manifests = _parse(location, parsers.HDFParser())
    decoded = xr.open_zarr(
        manifests, consolidated=False, zarr_format=3, decode_coords="all"
    )
    coords = decoded.coords.to_dataset().load().drop_encoding()
    virtual = manifests.to_virtual_dataset(loadable_variables=[])
    virtual = virtual.drop_vars(coords.variables, errors="ignore")
    ds = virtual.assign_coords({name: _even(c) for name, c in coords.coords.items()})
    for described in (ds, *ds.variables.values()):
        # Icechunk stores attributes as JSON, which has no NaN: a
        # `missing_value` of NaN says nothing, and `_FillValue` is encoded.
        described.attrs = {k: v for k, v in described.attrs.items() if not _is_nan(v)}
    return _with_crs(ds)


def _swath(location: str, loc: str) -> xr.Dataset:
    """An EMIT L1B granule, its radiance by reference and the rest loaded."""
    emit = require_extra("geoproducts.emit", "swath", feature="`SwathGeoreference`")
    parsers = require_extra("virtualizarr.parsers", "virtual", feature=_FEATURE)
    try:
        lazy = emit.open_l1b(location, loc=loc)
    except KeyError as exc:
        raise VirtualIngestError(f"not an EMIT L1B granule: {exc.args[0]}") from exc
    ds = lazy.drop_vars("radiance").load()
    manifests = _parse(location, parsers.HDFParser())
    radiance = manifests.to_virtual_dataset(loadable_variables=[])["radiance"]
    # The file's own order: a virtual chunk cannot be transposed. geoarray
    # puts the bands first when it reads the swath.
    kept = {k: v for k, v in radiance.attrs.items() if k in ("units", "_FillValue")}
    return ds.assign(radiance=(("row", "col", "band"), radiance.data, kept))


def _even(coord: xr.DataArray) -> xr.DataArray:
    """Float32 centres that round from an even spacing, at that spacing.

    0.1° centres stored as float32 are off by 1e-5 of a pixel, which geoarray
    does not take for a regular grid.
    """
    if coord.dims != (coord.name,) or coord.dtype != np.float32 or coord.size < 2:
        return coord
    values = coord.values
    even = np.linspace(float(values[0]), float(values[-1]), values.size)
    if np.abs(values - even).max() > np.spacing(np.abs(values).max()):
        return coord
    return coord.copy(data=even)


def _is_nan(value: Any) -> bool:
    value = np.asarray(value)
    return value.dtype.kind == "f" and not np.isfinite(value).all()


def _with_crs(ds: xr.Dataset) -> xr.Dataset:
    """``ds`` with its CRS as WKT, which is how geoarray reads one."""
    plane = grid_of(ds)
    mappings = [c.attrs for c in ds.coords.values() if "grid_mapping_name" in c.attrs]
    if len(mappings) > 1:
        raise ValueError("its variables are on more than one grid mapping")
    axes = {name for da in ds.data_vars.values() for name in da.dims[-2:]}
    units = {ds[name].attrs.get("units") for name in axes & {*ds.coords}}
    if units & _SCALED:
        # Rescaling would change what the file says; the grid is in CRS units.
        raise ValueError("its x and y are not in the units of its CRS")
    if plane.crs is not None:
        return ds
    if mappings:
        crs = pyproj.CRS.from_cf(mappings[0])
    elif any(c.attrs.get("units") == "degrees_north" for c in ds.coords.values()):
        crs = pyproj.CRS.from_epsg(4326)
    else:
        raise ValueError("it does not name its CRS")
    like = GeoArray(plane.data, plane.transform, crs, dims="y x").to_xarray()
    spatial_ref = like.coords["spatial_ref"]
    # The file's own coordinates stay the one source of the grid.
    del spatial_ref.attrs["GeoTransform"]
    ds = ds.assign_coords(spatial_ref=spatial_ref.variable)
    for da in ds.data_vars.values():
        da.encoding.pop("grid_mapping", None)
        da.attrs["grid_mapping"] = "spatial_ref"
    return ds


__all__ = ["SwathGeoreference", "VirtualIngestError", "ingest_virtual"]
