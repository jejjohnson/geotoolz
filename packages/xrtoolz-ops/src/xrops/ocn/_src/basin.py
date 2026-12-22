"""The basin bundle: the sea floor, coast and forcing of a regional ocean model.

The layout is described in ``docs/xarray/design/basin-bundle.md``. sesmax-ocean
reads it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import xarray as xr
from geocontracts import (
    BATHYMETRY,
    QNET,
    TAUX,
    TAUY,
    BBox,
    apply_cf_attrs,
)
from geocontracts.cf import rename_coords
from jaxtyping import Float

from xrops.interpolate import (
    fillnan_laplacian,
    fillnan_spatial,
    regrid_conservative,
    regrid_like,
)
from xrops.mask import bathymetry_to_mask
from xrops.ocn._src.kinematics import f_beta_plane


#: The version of the layout, in the attribute ``basin_layout_version``. A reader
#: accepts every bundle with the same first number.
BASIN_BUNDLE_VERSION = "1.0.0"

CoastFill = Literal["nearest", "laplacian"]

_UNITS = {
    "bathymetry": "m",
    "mask": "1",
    "tau_x": "Pa",
    "tau_y": "Pa",
    "heat": "W m-2",
}
# A forcing cell with more land than this does not count as sea.
_MAX_LAND = 0.1
_FORCING = ("tau_x", "tau_y", "heat")
_ATTRS = ("basin_name", "geometry_kind", "lon_bounds", "lat_bounds")
_PLANE_ATTRS = ("Lx_m", "Ly_m", "ref_lat_deg", "f0", "beta")


def build_basin_bundle(
    bathymetry: xr.Dataset,
    forcing: xr.Dataset,
    target: xr.Dataset,
    *,
    name: str,
    min_depth: float = 20.0,
    min_wet_fraction: float = 0.5,
    min_area_cells: int = 4,
    remove_spurs: bool = True,
    largest_only: bool = True,
    coast_fill: CoastFill = "nearest",
) -> xr.Dataset:
    r"""Put the sea floor, coast and forcing of a basin on the grid of a model.

    1. **Depth.** The mean over each target cell, with land as depth 0, so the
       volume of water is kept (`xrops.interpolate.regrid_conservative`).
    2. **Coast.** A cell is ocean where at least ``min_wet_fraction`` of its area
       is water. `xrops.mask.bathymetry_to_mask` then cleans the coast and makes
       the ocean at least ``min_depth`` deep.
    3. **Forcing.** Stress is several times larger over land than over the sea
       beside it, so forcing cells with more than a tenth of land are filled
       from the sea first. Then the fields are interpolated linearly, and set to
       0 on land. The land is ``lsm`` where the forcing has it. ERA5's coast is
       coarser than the real one, so without ``lsm`` some coastal cells keep a
       land stress.

    Args:
        bathymetry: Dataset with ``bathymetry`` (m, positive down, 0 or NaN on
            land) on 1-D ``lat`` and ``lon``, as `geoproducts.gebco.GEBCOSource`
            gives it.
        forcing: Dataset with ``tau_x``, ``tau_y`` (N m-2) and ``qnet`` (W m-2,
            positive down) on 1-D ``lat`` and ``lon``, and no time: take the
            mean of the period first. ``lsm``, the fraction of land, is used if
            it is there. ERA5's ``latitude`` and ``longitude`` are understood.
            Its box must reach past the target by a cell.
        target: The grid of the model: `xrops.geom.mercator_local_grid`, or a
            Dataset with 1-D ``lat`` and ``lon``, for a band of the globe.
        name: Name of the basin, kept in ``basin_name``.
        min_depth: Smallest depth of an ocean cell (m).
        min_wet_fraction: Part of a cell that must be water for it to be ocean,
            above 0. Lower it to keep a strait narrower than half a cell.
        min_area_cells: Islands and water bodies with fewer cells are removed.
        remove_spurs: Whether water one cell wide becomes land.
        largest_only: Whether only the largest water body stays.
        coast_fill: How forcing on land is filled: ``"nearest"`` sea cell, or
            ``"laplacian"``, smooth (needs the ``[functax]`` extra).

    Returns:
        The bundle, on ``(y, x)``: ``bathymetry``, ``mask`` (1 in the ocean),
        ``tau_x``, ``tau_y`` and ``heat``, with ``lon`` and ``lat``.
        `validate_basin_bundle` checks its layout.

    Raises:
        ValueError: The inputs do not cover the target, have a time axis or the
            wrong sign, the target is not a grid along longitudes and latitudes,
            or no ocean is left.

    Example:
        >>> from geocontracts import BBox
        >>> from xrops.geom import mercator_local_grid
        >>> grid = mercator_local_grid(
        ...     BBox(-82, -40, 25, 45), ref_lat=35.0, nx=256, ny=128
        ... )
        >>> bundle = build_basin_bundle(
        ...     gebco, era5, grid, name="gulf_stream"
        ... )  # doctest: +SKIP
        >>> bundle.to_zarr(
        ...     "gulf_stream.zarr", zarr_format=3, consolidated=False
        ... )  # doctest: +SKIP
    """
    if not 0.0 < min_wet_fraction <= 1.0:
        raise ValueError(f"min_wet_fraction must be in (0, 1]; got {min_wet_fraction}")
    if coast_fill not in ("nearest", "laplacian"):
        raise ValueError(
            f"coast_fill must be 'nearest' or 'laplacian'; got {coast_fill!r}"
        )
    centres, edges = grid_axes(target)
    depth = _source(bathymetry, ("bathymetry",))["bathymetry"]
    if depth.attrs.get("positive") == "up":
        raise ValueError("'bathymetry' is positive up; pass a depth, positive down")
    depth = depth.astype(np.float64).fillna(0.0).clip(min=0.0)
    wet = (depth > 0.0).astype(np.float64)

    covered = _regrid(
        xr.ones_like(depth), centres, target_bounds=edges, normalize="destarea"
    )
    # a sampled source stops up to a cell short of the box
    if float(covered.fillna(0.0).min()) < 0.5:
        raise ValueError(
            f"the bathymetry spans {_span(depth)}, which does not cover the target, "
            f"{_edge_span(edges)}"
        )
    coarse = _regrid(depth, centres, target_bounds=edges)
    ocean = _regrid(wet, centres, target_bounds=edges) >= min_wet_fraction
    coast = bathymetry_to_mask(
        coarse.where(ocean, 0.0).to_dataset(name="bathymetry"),
        min_depth=min_depth,
        min_area_cells=min_area_cells,
        remove_spurs=remove_spurs,
        largest_only=largest_only,
    )
    ocean = coast["mask"] == 1
    if not bool(ocean.any()):
        raise ValueError(f"no ocean is left in {name!r}")

    names = ("tau_x", "tau_y", "qnet") + (("lsm",) if "lsm" in forcing else ())
    fields = _near(_source(forcing, names), centres["lon"]).rename(qnet="heat")
    grid = xr.Dataset(coords=centres)
    on_grid = regrid_like(_over_sea(fields, wet, coast_fill), grid)
    for field in _FORCING:
        if bool((on_grid[field].isnull() & ocean).any()):
            raise ValueError(
                f"the forcing spans {_span(fields)}, which does not cover the target, "
                f"{_edge_span(edges)}; take a box one forcing cell wider"
            )
    bundle = xr.Dataset(
        {
            "bathymetry": coast["bathymetry"].astype(np.float32),
            "mask": coast["mask"],
            **{
                field: on_grid[field].where(ocean, 0.0).astype(np.float32)
                for field in _FORCING
            },
        }
    )
    bundle = _describe(_on_plane(bundle.transpose("lat", "lon"), target))
    attrs: dict[str, Any] = {
        "title": f"basin bundle: {name}",
        "Conventions": "CF-1.10",
        "source": f"bathymetry: {_origin(bathymetry)}; forcing: {_origin(forcing)}",
        "history": (
            f"build_basin_bundle({min_depth=}, {min_wet_fraction=}, "
            f"{min_area_cells=}, {remove_spurs=}, {largest_only=}, {coast_fill=})"
        ),
        "basin_layout_version": BASIN_BUNDLE_VERSION,
        "basin_name": name,
        "geometry_kind": "spherical_cap",
        "lon_bounds": [float(edges["lon"][0]), float(edges["lon"][-1])],
        "lat_bounds": [float(edges["lat"][0]), float(edges["lat"][-1])],
    }
    if checksum := bathymetry.attrs.get("elevation_sha256"):
        attrs["elevation_sha256"] = checksum
    if "ref_lat_deg" in target.attrs:
        f0, beta = f_beta_plane(target.attrs["ref_lat_deg"])
        attrs |= {
            "geometry_kind": "real_basin",
            "projection": target.attrs["projection"],
            "Lx_m": target.attrs["Lx_m"],
            "Ly_m": target.attrs["Ly_m"],
            "ref_lat_deg": target.attrs["ref_lat_deg"],
            "f0": f0,
            "beta": beta,
        }
    bundle.attrs = attrs
    return validate_basin_bundle(bundle)


def validate_basin_bundle(bundle: xr.Dataset) -> xr.Dataset:
    """Check that a dataset has the layout of a basin bundle.

    Args:
        bundle: The dataset to check. Its values are read.

    Returns:
        ``bundle``, unchanged.

    Raises:
        ValueError: It is not a bundle of this version; the message lists
            everything that is wrong.

    Example:
        >>> validate_basin_bundle(xr.Dataset())
        Traceback (most recent call last):
        ...
        ValueError: not a basin bundle: no attribute 'basin_layout_version'
    """
    version = bundle.attrs.get("basin_layout_version")
    if version is None:
        raise ValueError("not a basin bundle: no attribute 'basin_layout_version'")
    if str(version).split(".")[0] != BASIN_BUNDLE_VERSION.split(".")[0]:
        raise ValueError(
            f"the bundle has layout version {version}, and this reader is for "
            f"{BASIN_BUNDLE_VERSION}; build it again"
        )
    kind = bundle.attrs.get("geometry_kind")
    plane = kind == "real_basin"
    wrong = [
        f"no attribute {key!r}"
        for key in _ATTRS + (_PLANE_ATTRS if plane else ())
        if key not in bundle.attrs
    ]
    if kind not in (None, "real_basin", "spherical_cap"):
        wrong.append(f"geometry_kind is {kind!r}")
    axes: dict[str, tuple[str, ...]] = {"lon": ("y", "x"), "lat": ("y", "x")}
    if plane:
        axes |= {"x": ("x",), "y": ("y",)}
    for key, dims in axes.items():
        if key not in bundle.coords:
            wrong.append(f"no coordinate {key!r}")
        elif bundle[key].dims != dims:
            wrong.append(f"{key!r} is on {bundle[key].dims}, not {dims}")
        elif not bool(np.isfinite(bundle[key]).all()):
            wrong.append(f"{key!r} is not finite everywhere")
        elif len(dims) == 1 and not bool((bundle[key].diff(key) > 0).all()):
            wrong.append(f"{key!r} does not increase")
    for key, units in _UNITS.items():
        if key not in bundle.data_vars:
            wrong.append(f"no variable {key!r}")
            continue
        if bundle[key].dims != ("y", "x"):
            wrong.append(f"{key!r} is on {bundle[key].dims}, not ('y', 'x')")
        found = bundle[key].attrs.get("units")
        if found != units:
            wrong.append(f"{key!r} is in {found!r}, not {units!r}")
    if not wrong:
        mask = bundle["mask"]
        if not bool(mask.isin([0, 1]).all()):
            wrong.append("'mask' has values other than 0 and 1")
        depth = bundle["bathymetry"]
        if not bool(np.isfinite(depth).all()):
            wrong.append("'bathymetry' is not finite everywhere")
        elif not bool(xr.where(mask == 1, depth > 0, depth == 0).all()):
            wrong.append("'bathymetry' is not positive at sea and 0 on land")
        for key in _FORCING:
            if not bool(np.isfinite(bundle[key]).all()):
                wrong.append(f"{key!r} is not finite everywhere")
            elif bool(((bundle[key] != 0) & (mask == 0)).any()):
                wrong.append(f"{key!r} is not 0 on land")
    if wrong:
        raise ValueError(f"not a valid basin bundle: {'; '.join(wrong)}")
    return bundle


def open_basin_bundle(path: str | Path) -> xr.Dataset:
    """Read a basin bundle from a Zarr store into memory, and check its layout.

    Args:
        path: The store, written with
            ``bundle.to_zarr(path, zarr_format=3, consolidated=False)``.

    Returns:
        The bundle.

    Raises:
        ValueError: It is not a bundle of this version
            (`validate_basin_bundle`).

    Example:
        >>> bundle = open_basin_bundle("gulf_stream.zarr")  # doctest: +SKIP
        >>> bundle["mask"].dims  # doctest: +SKIP
        ('y', 'x')
    """
    with xr.open_zarr(path, consolidated=False) as store:
        return validate_basin_bundle(store.load())


# ---------- the target -----------------------------------------------------


def lonlat_grid(bbox: BBox, *, nx: int, ny: int) -> xr.Dataset:
    """A band of the globe, with cells uniform in degrees."""
    west, south = bbox.lon_min, bbox.lat_min
    return xr.Dataset(
        coords={
            "lat": south + bbox.height * (np.arange(ny) + 0.5) / ny,
            "lon": west + bbox.width * (np.arange(nx) + 0.5) / nx,
        }
    )


def grid_axes(
    target: xr.Dataset,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The latitudes and longitudes of the centres and of the edges of a grid."""
    if missing := [key for key in ("lat", "lon") if key not in target.coords]:
        raise ValueError(f"the target has no coordinate {missing}")
    lat, lon = target["lat"].values, target["lon"].values
    if lat.ndim == 2:
        # On a Mercator map the longitude depends on x only, the latitude on y.
        if target["lat"].dims != ("y", "x") or not (
            np.allclose(lat, lat[:, :1]) and np.allclose(lon, lon[:1, :])
        ):
            raise ValueError(
                "the target must have cells along longitudes and latitudes, "
                "as mercator_local_grid has"
            )
        lat, lon = lat[:, 0], lon[0, :]
    centres = {"lat": lat, "lon": lon}
    for key, values in centres.items():
        if values.size < 2 or not (np.diff(values) > 0).all():
            raise ValueError(f"the target needs two or more increasing {key} values")
    if target.attrs.get("projection") == "mercator":
        # uniform in the Mercator ordinate, ln tan(π/4 + φ/2) = asinh(tan φ)
        ends = np.arcsinh(np.tan(np.deg2rad(target.attrs["lat_bounds"])))
        lat_edges = np.rad2deg(
            np.arctan(np.sinh(np.linspace(ends[0], ends[1], lat.size + 1)))
        )
    else:
        lat_edges = _midpoints(lat).clip(-90.0, 90.0)
    return centres, {"lat": lat_edges, "lon": _midpoints(lon)}


def _midpoints(centres: Float[np.ndarray, " n"]) -> Float[np.ndarray, " n+1"]:
    """Edges halfway between the centres, and as far beyond the outer two."""
    inner = 0.5 * (centres[1:] + centres[:-1])
    return np.concatenate(
        [[2 * centres[0] - inner[0]], inner, [2 * centres[-1] - inner[-1]]]
    )


def _on_plane(ds: xr.Dataset, target: xr.Dataset) -> xr.Dataset:
    """``ds`` from ``(lat, lon)`` to ``(y, x)``, with the coordinates of the model."""
    lat, lon = xr.broadcast(ds["lat"], ds["lon"])
    out = ds.drop_vars(["lat", "lon"]).rename(lat="y", lon="x")
    out = out.assign_coords(
        lon=(("y", "x"), lon.values, {"units": "degrees_east"}),
        lat=(("y", "x"), lat.values, {"units": "degrees_north"}),
    )
    out["lon"].attrs["standard_name"] = "longitude"
    out["lat"].attrs["standard_name"] = "latitude"
    if "x" in target.coords and "y" in target.coords:
        out = out.assign_coords(x=target["x"], y=target["y"])
    return out


def _describe(bundle: xr.Dataset) -> xr.Dataset:
    """The CF attributes of the variables; ``mask`` has its own already."""
    registry = {"bathymetry": BATHYMETRY, "tau_x": TAUX, "tau_y": TAUY, "heat": QNET}
    for key, variable in registry.items():
        bundle[key].attrs = {}
        bundle[key] = apply_cf_attrs(bundle[key], variable)
        bundle[key].attrs["units"] = _UNITS[key]
    bundle["bathymetry"].attrs["positive"] = "down"
    bundle["heat"].attrs["positive"] = "down"
    return bundle


# ---------- the sources ----------------------------------------------------


def _regrid(da: xr.DataArray, target: Any, **options: Any) -> xr.DataArray:
    """`regrid_conservative` of one field."""
    return cast("xr.DataArray", regrid_conservative(da, target, **options))


def _source(ds: xr.Dataset, names: tuple[str, ...]) -> xr.Dataset:
    """The variables ``names`` on increasing 1-D ``lat`` and ``lon``."""
    if missing := [name for name in names if name not in ds.data_vars]:
        raise ValueError(f"no {missing} in the input; it has {sorted(ds.data_vars)}")
    ds = ds.drop_vars([name for name in ds.data_vars if name not in names])
    ds = rename_coords(ds, {"latitude": "lat", "longitude": "lon"})
    for name in names:
        if set(ds[name].dims) != {"lat", "lon"}:
            raise ValueError(
                f"{name!r} is on {ds[name].dims}; it must be on lat and lon only, so "
                "take the mean over time first"
            )
    return ds.reset_coords(drop=True).transpose("lat", "lon").sortby(["lat", "lon"])


def _near(ds: xr.Dataset, lon: Float[np.ndarray, " n"]) -> xr.Dataset:
    """``ds`` with its longitudes in the convention of ``lon``, without a hole there."""
    middle = 0.5 * (lon[0] + lon[-1])
    turns = np.round((middle - ds["lon"].values) / 360.0)
    ds = ds.assign_coords(lon=ds["lon"].values + 360.0 * turns).sortby("lon")
    ds = ds.drop_duplicates("lon")
    # a region on the far side of the globe is split in two around the target
    west, east = ds["lon"].values[:-1], ds["lon"].values[1:]
    hole = (east - west > 1.5 * np.median(east - west)) & (east > lon[0])
    hole &= west < lon[-1]
    if hole.any():
        raise ValueError(
            f"the forcing has nothing from {west[hole][0]:g} to {east[hole][0]:g} E, "
            f"and the target goes from {lon[0]:g} to {lon[-1]:g} E"
        )
    return ds


def _wrapped(ds: xr.Dataset, width: float) -> xr.Dataset:
    """``ds``, ``width`` degrees wider on each side if it goes round the globe."""
    lon = ds["lon"].values
    step = float(lon[1] - lon[0])
    if lon.size * step < 360.0 - 0.5 * step:
        return ds
    n = int(np.ceil(width / step))
    before, after = ds.isel(lon=slice(-n, None)), ds.isel(lon=slice(None, n))
    return xr.concat(
        [
            before.assign_coords(lon=before["lon"] - 360.0),
            ds,
            after.assign_coords(lon=after["lon"] + 360.0),
        ],
        dim="lon",
    )


def _over_sea(ds: xr.Dataset, wet: xr.DataArray, coast_fill: CoastFill) -> xr.Dataset:
    """The forcing in ``ds``, with land filled from the cells at sea."""
    # NaN, off the bathymetry, is no sea
    water = 1.0 - ds["lsm"] if "lsm" in ds else _regrid(wet, ds)
    sea = water >= 1.0 - _MAX_LAND
    if not bool(sea.any()):
        raise ValueError("no cell of the forcing is at sea")
    # the nearest sea can be across the seam; a quarter turn is beyond any land
    fields = _wrapped(ds[list(_FORCING)].where(sea.values), 90.0)
    if coast_fill == "nearest":
        return fields.map(fillnan_spatial, method="nearest")
    return fields.map(fillnan_laplacian)


def _origin(ds: xr.Dataset) -> str:
    """What a dataset says it is."""
    for key in ("release", "title", "source"):
        if ds.attrs.get(key):
            return str(ds.attrs[key])
    return "unknown"


def _span(ds: xr.Dataset | xr.DataArray) -> str:
    lat, lon = ds["lat"].values, ds["lon"].values
    return f"{lon[0]:g} to {lon[-1]:g} E and {lat[0]:g} to {lat[-1]:g} N"


def _edge_span(edges: dict[str, np.ndarray]) -> str:
    lat, lon = edges["lat"], edges["lon"]
    return f"{lon[0]:g} to {lon[-1]:g} E and {lat[0]:g} to {lat[-1]:g} N"
