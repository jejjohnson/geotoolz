"""Layer-1 ``Operator`` wrappers around :mod:`xrops.interpolate._src`.

Each class is a thin adapter: store configuration, implement
``_apply``, return a JSON-serializable ``get_config``. They all inherit
from :class:`pipekit_ops.Operator`, so they compose with
:class:`~pipekit_ops.Sequential`, the ``|`` pipe, and the functional
:class:`~pipekit_ops.Graph` API.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import xarray as xr
from gridax.analysis import Extrapolate
from pipekit_ops import Signature, array_digest

from xrops._src import signature as _sig
from xrops._src.identity import coordinate_digests
from xrops._src.operator import Operator
from xrops.interpolate._src import (
    binning as _binning,
    downscale as _downscale,
    gap_fill as _gap_fill,
    grid_to_grid as _grid_to_grid,
    grid_to_points as _grid_to_points,
    knn as _knn,
    points_to_grid as _points_to_grid,
    resample as _resample,
    smooth as _smooth,
)
from xrops.transforms._src import (
    coord_remap as _coord_remap,
    morphology as _mask_ops,
)


ResizeMode = Literal["reflect", "constant", "edge", "symmetric", "wrap"]


def _as_integer_factor(dim: str, factor: int | float) -> int:
    if isinstance(factor, bool) or int(factor) != factor:
        raise ValueError(
            f"refinement factor for {dim!r} must be an integer for the default "
            "interpolation method."
        )
    return int(factor)


def _json_fill_value(value: float | None) -> float | str | None:
    """Convert fill values to JSON-safe form, representing NaN as ``"nan"``."""
    if value is None:
        return None
    if np.isnan(value):
        return "nan"
    return float(value)


def _grid_digests(grid: _binning.Grid) -> dict[str, str]:
    """Digests of the cell centres of a grid the points are put on."""
    return {name: array_digest(values) for name, values in grid.coords().items()}


# ---------- gap fill -------------------------------------------------------


class FillNaNSpatial(Operator):
    """Wrap :func:`xrops.interpolate.fillnan_spatial`.

    Args:
        method: ``"linear"``, ``"nearest"``, or ``"cubic"``.
        lon: Name of the longitude coordinate.
        lat: Name of the latitude coordinate.
    """

    def __init__(self, method: str = "linear", lon: str = "lon", lat: str = "lat"):
        self.method = method
        self.lon = lon
        self.lat = lat

    def _apply(self, da):
        return _gap_fill.fillnan_spatial(
            da, method=self.method, lon=self.lon, lat=self.lat
        )


class FillNaNTemporal(Operator):
    """Wrap :func:`xrops.interpolate.fillnan_temporal`.

    Args:
        method: Any method accepted by xarray's ``interpolate_na``
            (``"linear"``, ``"nearest"``, ``"cubic"``, etc.).
        time: Name of the time dimension.
        max_gap: Maximum time delta to interpolate across; gaps wider
            than this stay NaN.
    """

    def __init__(
        self,
        method: str = "linear",
        time: str = "time",
        max_gap: Any = None,
    ):
        self.method = method
        self.time = time
        self.max_gap = max_gap

    def _apply(self, ds):
        return _gap_fill.fillnan_temporal(
            ds, method=self.method, time=self.time, max_gap=self.max_gap
        )


class FillNaNClimatology(Operator):
    """Wrap :func:`xrops.interpolate.fillnan_climatology`.

    Args:
        time: Name of the time dimension.
        group: Calendar grouping used to compute the climatology.
        residual: ``"zero"`` fills missing values with climatology only;
            ``"linear"`` linearly interpolates the anomaly and adds it back.
        min_count: Minimum finite observations required for each
            climatology group.
    """

    def __init__(
        self,
        *,
        time: str = "time",
        group: Literal["month", "dayofyear", "season"] = "month",
        residual: Literal["zero", "linear"] = "linear",
        min_count: int = 1,
    ):
        self.time = time
        self.group = group
        self.residual = residual
        self.min_count = min_count

    def _apply(self, da):
        return _gap_fill.fillnan_climatology(
            da,
            time=self.time,
            group=self.group,
            residual=self.residual,
            min_count=self.min_count,
        )


class FillNaNLaplacian(Operator):
    """Wrap :func:`xrops.interpolate.fillnan_laplacian`.

    Args:
        max_iter: At least 1; no effect on the solve.
        tol: At least 0; no effect on the solve.
        relaxation: Between 0 and 2; no effect on the solve.
        boundary: ``"reflect"`` for Neumann edges, or ``"wrap"`` to wrap
            longitude edges while reflecting latitude edges.
        lon: Name of the longitude dimension.
        lat: Name of the latitude dimension.
    """

    def __init__(
        self,
        *,
        max_iter: int = 1000,
        tol: float = 1e-4,
        relaxation: float = 1.0,
        boundary: str = "reflect",
        lon: str = "lon",
        lat: str = "lat",
    ):
        # Validate eagerly so misconfigured operators fail at construction
        # time rather than deep inside _apply (mirrors Coarsen).
        _gap_fill._validate_laplacian_args(max_iter, tol, relaxation, boundary)
        self.max_iter = max_iter
        self.tol = tol
        self.relaxation = relaxation
        self.boundary = boundary
        self.lon = lon
        self.lat = lat

    def _apply(self, ds):
        def _fill(da):
            if {self.lat, self.lon} <= set(da.dims):
                return _gap_fill.fillnan_laplacian(
                    da,
                    max_iter=self.max_iter,
                    tol=self.tol,
                    relaxation=self.relaxation,
                    boundary=self.boundary,
                    lon=self.lon,
                    lat=self.lat,
                )
            return da

        if isinstance(ds, xr.Dataset):
            return ds.map(_fill)
        return _fill(ds)


class FillNaNBiharmonic(Operator):
    """Wrap :func:`xrops.interpolate.fillnan_biharmonic`.

    Args:
        lon: Name of the longitude dimension.
        lat: Name of the latitude dimension.
        split_into_regions: Forwarded to scikit-image. When ``True``,
            each connected masked region is solved independently.
    """

    def __init__(
        self,
        *,
        lon: str = "lon",
        lat: str = "lat",
        split_into_regions: bool = True,
    ):
        self.lon = lon
        self.lat = lat
        self.split_into_regions = split_into_regions

    def _apply(self, da):
        return _gap_fill.fillnan_biharmonic(
            da,
            lon=self.lon,
            lat=self.lat,
            split_into_regions=self.split_into_regions,
        )


class FillNaNRBF(Operator):
    """Wrap :func:`xrops.interpolate.fillnan_rbf`.

    Args:
        kernel: RBF kernel passed to
            :class:`scipy.interpolate.RBFInterpolator`.
        neighbors: Number of nearest neighbors used per query point;
            ``None`` uses all points.
        lon: Name of the longitude coordinate.
        lat: Name of the latitude coordinate.
    """

    def __init__(
        self,
        kernel: str = "thin_plate_spline",
        neighbors: int | None = 32,
        lon: str = "lon",
        lat: str = "lat",
    ):
        self.kernel = kernel
        self.neighbors = neighbors
        self.lon = lon
        self.lat = lat

    def _apply(self, da):
        return _gap_fill.fillnan_rbf(
            da,
            kernel=self.kernel,
            neighbors=self.neighbors,
            lon=self.lon,
            lat=self.lat,
        )


class FillNaNIDW(Operator):
    """Wrap :func:`xrops.interpolate.fillnan_idw`.

    Args:
        lon: Name of the longitude coordinate and dimension.
        lat: Name of the latitude coordinate and dimension.
        k: Number of nearest finite neighbours to use.
        power: Inverse-distance exponent. ``0`` gives an unweighted
            kNN mean.
        metric: ``"euclidean"`` for array-index distances or
            ``"haversine"`` for great-circle distances from coordinate
            values.
        max_distance: Optional neighbour cutoff (radians for
            ``"haversine"``, index units for ``"euclidean"``).
        eps: Small non-negative offset for non-exact distance weights.
        workers: Threads of the neighbour search, ``-1`` for every core; a dask
            array searches on one.
    """

    def __init__(
        self,
        *,
        lon: str = "lon",
        lat: str = "lat",
        k: int = 8,
        power: float = 2.0,
        metric: _knn.Metric = "euclidean",
        max_distance: float | None = None,
        eps: float = 1e-12,
        workers: int = 1,
    ):
        _knn._validate_idw_args(k, power, metric, max_distance, eps)
        self.lon = lon
        self.lat = lat
        self.k = k
        self.power = power
        self.metric = metric
        self.max_distance = max_distance
        self.eps = eps
        self.workers = workers

    def _apply(self, da):
        return _knn.fillnan_idw(
            da,
            lon=self.lon,
            lat=self.lat,
            k=self.k,
            power=self.power,
            metric=self.metric,
            max_distance=self.max_distance,
            eps=self.eps,
            workers=self.workers,
        )


# ---------- mask cleanup ----------------------------------------------------


def _footprint_config(footprint: _mask_ops.Footprint | None) -> Any:
    # ndarray footprints are encoded as a JSON-safe dict so cls(**get_config())
    # round-trips without losing the exact mask. The helpers in mask_ops
    # accept the dict form via ``_decode_footprint_config``.
    if isinstance(footprint, np.ndarray):
        return {"kind": "ndarray", "data": footprint.astype(bool).tolist()}
    return footprint


def _decode_footprint_config(footprint: Any) -> _mask_ops.Footprint | None:
    if isinstance(footprint, dict) and footprint.get("kind") == "ndarray":
        return np.asarray(footprint["data"], dtype=bool)
    return footprint


class MaskRemoveSmallHoles(Operator):
    """Operator wrapper for filling small unmasked holes in mask pipelines.

    Args:
        area: False regions smaller than this pixel count are filled.
        lon: Longitude dimension name.
        lat: Latitude dimension name.
    """

    def __init__(self, *, area: int = 4, lon: str = "lon", lat: str = "lat"):
        self.area = area
        self.lon = lon
        self.lat = lat

    def _apply(self, mask):
        return _mask_ops.remove_small_holes_2d(
            mask, area=self.area, lon=self.lon, lat=self.lat
        )

    def get_config(self) -> dict[str, Any]:
        return {"area": self.area, "lon": self.lon, "lat": self.lat}


class MaskRemoveSmallObjects(Operator):
    """Operator wrapper for dropping small masked specks in mask pipelines.

    Args:
        area: True regions smaller than this pixel count are dropped.
        lon: Longitude dimension name.
        lat: Latitude dimension name.
    """

    def __init__(self, *, area: int = 4, lon: str = "lon", lat: str = "lat"):
        self.area = area
        self.lon = lon
        self.lat = lat

    def _apply(self, mask):
        return _mask_ops.remove_small_objects_2d(
            mask, area=self.area, lon=self.lon, lat=self.lat
        )

    def get_config(self) -> dict[str, Any]:
        return {"area": self.area, "lon": self.lon, "lat": self.lat}


class MaskBinaryOpening(Operator):
    """Operator wrapper for binary opening inside ``Sequential`` pipelines.

    Args:
        footprint: Structuring element specification.
        lon: Longitude dimension name.
        lat: Latitude dimension name.
    """

    def __init__(
        self,
        *,
        footprint: _mask_ops.Footprint = 1,
        lon: str = "lon",
        lat: str = "lat",
    ):
        self.footprint = _decode_footprint_config(footprint)
        self.lon = lon
        self.lat = lat

    def _apply(self, mask):
        return _mask_ops.binary_opening_2d(
            mask, footprint=self.footprint, lon=self.lon, lat=self.lat
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "footprint": _footprint_config(self.footprint),
            "lon": self.lon,
            "lat": self.lat,
        }


class MaskBinaryClosing(Operator):
    """Operator wrapper for binary closing inside ``Sequential`` pipelines.

    Args:
        footprint: Structuring element specification.
        lon: Longitude dimension name.
        lat: Latitude dimension name.
    """

    def __init__(
        self,
        *,
        footprint: _mask_ops.Footprint = 1,
        lon: str = "lon",
        lat: str = "lat",
    ):
        self.footprint = _decode_footprint_config(footprint)
        self.lon = lon
        self.lat = lat

    def _apply(self, mask):
        return _mask_ops.binary_closing_2d(
            mask, footprint=self.footprint, lon=self.lon, lat=self.lat
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "footprint": _footprint_config(self.footprint),
            "lon": self.lon,
            "lat": self.lat,
        }


class CleanMask(Operator):
    """Convenience operator for the common mask-cleanup pipeline.

    The fixed order is remove small holes, remove small objects, binary
    closing, then binary opening; each step is opt-in through its keyword.

    Args:
        fill_holes_area: Optional hole area threshold.
        drop_objects_area: Optional object area threshold.
        closing_footprint: Optional binary-closing footprint.
        opening_footprint: Optional binary-opening footprint.
        lon: Longitude dimension name.
        lat: Latitude dimension name.
    """

    def __init__(
        self,
        *,
        fill_holes_area: int | None = 4,
        drop_objects_area: int | None = None,
        closing_footprint: _mask_ops.Footprint | None = None,
        opening_footprint: _mask_ops.Footprint | None = None,
        lon: str = "lon",
        lat: str = "lat",
    ):
        self.fill_holes_area = fill_holes_area
        self.drop_objects_area = drop_objects_area
        self.closing_footprint = _decode_footprint_config(closing_footprint)
        self.opening_footprint = _decode_footprint_config(opening_footprint)
        self.lon = lon
        self.lat = lat

    def _apply(self, mask):
        return _mask_ops.clean_mask(
            mask,
            fill_holes_area=self.fill_holes_area,
            drop_objects_area=self.drop_objects_area,
            closing_footprint=self.closing_footprint,
            opening_footprint=self.opening_footprint,
            lon=self.lon,
            lat=self.lat,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "fill_holes_area": self.fill_holes_area,
            "drop_objects_area": self.drop_objects_area,
            "closing_footprint": _footprint_config(self.closing_footprint),
            "opening_footprint": _footprint_config(self.opening_footprint),
            "lon": self.lon,
            "lat": self.lat,
        }


# ---------- resample -------------------------------------------------------


class ResampleTime(Operator):
    """Wrap :func:`xrops.interpolate.resample_time`.

    Args:
        freq: Pandas-style frequency string (e.g. ``"1D"``, ``"6H"``).
        method: Zero-argument aggregation method (``"mean"``, ``"sum"``,
            ``"max"``, …) or ``"interpolate"`` for upsampling.
        time: Name of the time dimension.
        interp_method: Interpolation method forwarded to xarray when
            ``method="interpolate"``.
    """

    def __init__(
        self,
        freq: str = "1D",
        method: str = "mean",
        time: str = "time",
        interp_method: Literal["linear", "nearest", "cubic"] = "linear",
    ):
        self.freq = freq
        self.method = method
        self.time = time
        self.interp_method = interp_method

    def _apply(self, ds):
        def _fn(da: xr.DataArray) -> xr.DataArray:
            return _resample.resample_time(
                da,
                freq=self.freq,
                method=self.method,
                time=self.time,
                interp_method=self.interp_method,
            )

        if isinstance(ds, xr.Dataset):
            # Map per-variable so non-time variables pass through
            # untouched, mirroring the smoother operators after the PR β
            # primitive flip.
            out_vars: dict[str, xr.DataArray] = {}
            for name, da in ds.data_vars.items():
                if self.time not in da.dims:
                    out_vars[str(name)] = da
                else:
                    out_vars[str(name)] = _fn(da)
            out_ds = xr.Dataset(out_vars, attrs=dict(ds.attrs))
            # Preserve standalone coordinates that the per-variable loop
            # would otherwise drop — anything not riding on the resampled
            # ``time`` dim is safe to re-attach; coords *on* time are
            # replaced by the resampled grid carried through the
            # per-variable outputs.
            extra_coords = {
                name: coord
                for name, coord in ds.coords.items()
                if name not in out_ds.coords and self.time not in coord.dims
            }
            if extra_coords:
                out_ds = out_ds.assign_coords(extra_coords)
            return out_ds
        return _fn(ds)

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        return _sig.replace_dims(input_signature, {self.time: None})


# ---------- grid-to-grid ---------------------------------------------------


class Coarsen(Operator):
    """Wrap :func:`xrops.interpolate.coarsen`."""

    _VALID_BOUNDARY = ("exact", "trim", "pad")

    def __init__(
        self,
        factor: dict[str, int],
        method: str = "mean",
        boundary: str = "trim",
        conservative: bool = False,
        lat: str = "lat",
    ):
        if boundary not in self._VALID_BOUNDARY:
            raise ValueError(
                f"Coarsen boundary must be one of {self._VALID_BOUNDARY!r}, "
                f"got {boundary!r}."
            )
        if conservative and method != "mean":
            raise ValueError(
                f"conservative coarsen only supports method='mean', got {method!r}."
            )
        # Reuse the layer-0 validator so int-likes (np.int64) are accepted and
        # negative / zero / non-integer factors fail at construction time.
        self.factor = _grid_to_grid._validate_coarsen_factor(factor)
        self.method = method
        self.boundary = boundary
        self.conservative = conservative
        self.lat = lat

    def _apply(self, ds):
        if self.conservative:
            return _grid_to_grid.coarsen_conservative(
                ds, factor=self.factor, lat=self.lat, boundary=self.boundary
            )
        return _grid_to_grid.coarsen(
            ds, factor=self.factor, method=self.method, boundary=self.boundary
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "factor": dict(self.factor),
            "method": self.method,
            "boundary": self.boundary,
            "conservative": self.conservative,
            "lat": self.lat,
        }

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        updates: dict[str, int | None] = {}
        for dim, factor in self.factor.items():
            size = _sig.sizes(input_signature).get(dim)
            if size is None:
                updates[dim] = None
            elif self.boundary == "trim":
                updates[dim] = size // factor
            elif self.boundary == "exact" and size % factor:
                raise ValueError(
                    f"coarsen boundary='exact' requires {dim!r} size {size} "
                    f"to be divisible by factor {factor}."
                )
            else:
                updates[dim] = (size + factor - 1) // factor
        return _sig.replace_dims(input_signature, updates)


class Refine(Operator):
    """Wrap :func:`xrops.interpolate.refine`.

    If ``order`` is set, dispatches to the scikit-image-backed 2-D resize
    path and requires ``factor`` to include both ``lat`` and ``lon``.

    Args:
        factor: Per-dimension refinement factors.
        method: Interpolation method for the default ``xr.interp`` path.
        order: Optional scikit-image spline order (0..5). When set, uses the
            2-D resize path.
        lat: Latitude-like dimension name for the 2-D resize path.
        lon: Longitude-like dimension name for the 2-D resize path.
        anti_aliasing: Anti-aliasing setting passed to scikit-image.
        mode: Boundary mode for scikit-image (``"reflect"``, ``"constant"``,
            ``"edge"``, ``"symmetric"``, or ``"wrap"``).
        cval: Fill value used when ``mode="constant"``.
    """

    def __init__(
        self,
        factor: dict[str, int | float],
        method: str = "linear",
        *,
        order: int | None = None,
        lat: str = "lat",
        lon: str = "lon",
        anti_aliasing: bool | None = None,
        mode: ResizeMode = "reflect",
        cval: float = 0.0,
    ):
        if order is not None:
            extra = set(factor) - {lat, lon}
            if extra:
                raise ValueError(
                    "Refine(order=...) only resizes the (lat, lon) plane; "
                    f"got extra factor dims {sorted(extra)!r}. Drop them or "
                    "use order=None."
                )
        self.factor = dict(factor)
        self.method = method
        self.order = order
        self.lat = lat
        self.lon = lon
        self.anti_aliasing = anti_aliasing
        self.mode = mode
        self.cval = cval

    def _apply(self, ds):
        if self.order is not None:
            if isinstance(ds, xr.Dataset):
                # refine_2d is DataArray-only; map over variables that have
                # both core dims and pass others through unchanged so we keep
                # the same Dataset/DataArray contract as the default path.
                def _resize_var(da: xr.DataArray) -> xr.DataArray:
                    if {self.lat, self.lon} <= set(da.dims):
                        return _grid_to_grid.refine_2d(
                            da,
                            factor=self.factor,
                            lat=self.lat,
                            lon=self.lon,
                            order=self.order,
                            anti_aliasing=self.anti_aliasing,
                            mode=self.mode,
                            cval=self.cval,
                        )
                    return da

                return ds.map(_resize_var)
            return _grid_to_grid.refine_2d(
                ds,
                factor=self.factor,
                lat=self.lat,
                lon=self.lon,
                order=self.order,
                anti_aliasing=self.anti_aliasing,
                mode=self.mode,
                cval=self.cval,
            )
        factor = {
            dim: _as_integer_factor(dim, value) for dim, value in self.factor.items()
        }
        return _grid_to_grid.refine(ds, factor=factor, method=self.method)

    def get_config(self) -> dict[str, Any]:
        return {
            "factor": dict(self.factor),
            "method": self.method,
            "order": self.order,
            "lat": self.lat,
            "lon": self.lon,
            "anti_aliasing": self.anti_aliasing,
            "mode": self.mode,
            "cval": self.cval,
        }

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        # When order is set, only lat / lon dims are resized; pass other dims
        # through unchanged even if the user passed them in `factor` (we
        # rejected that case in __init__, so this is just a safety net).
        active_dims = (
            {self.lat, self.lon} if self.order is not None else set(self.factor)
        )
        updates: dict[str, int | None] = {}
        for dim, factor in self.factor.items():
            if dim not in active_dims:
                continue
            size = _sig.sizes(input_signature).get(dim)
            if size is None:
                updates[dim] = None
            elif self.order is None or float(factor).is_integer():
                # Integer factors use refine()'s endpoint-preserving formula.
                updates[dim] = (size - 1) * _as_integer_factor(dim, factor) + 1
            else:
                updates[dim] = max(1, round(size * factor))
        return _sig.replace_dims(input_signature, updates)


class RegridLike(Operator):
    """Wrap :func:`xrops.interpolate.regrid_like` — bilinear resample
    of the input onto another Dataset's coordinate grid along ``dims``.
    """

    def __init__(
        self,
        target: xr.Dataset | xr.DataArray,
        *,
        dims: tuple[str, ...] = ("lat", "lon"),
        method: str = "linear",
    ):
        self.target = target
        self.dims = tuple(dims)
        self.method = method

    def _apply(self, ds):
        return _grid_to_grid.regrid_like(
            ds, self.target, dims=self.dims, method=self.method
        )

    def get_config(self) -> dict[str, Any]:
        target_shape = {
            d: int(self.target.sizes[d]) for d in self.dims if d in self.target.sizes
        }
        return {
            "target_shape": target_shape,
            "dims": list(self.dims),
            "method": self.method,
        }

    def fingerprint(self) -> dict[str, str]:
        """Digests of the coordinates of ``target``, which the config leaves out."""
        return coordinate_digests(self.target, self.dims)

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        updates = {
            dim: int(self.target.sizes[dim])
            for dim in self.dims
            if dim in self.target.sizes
        }
        return _sig.replace_dims(input_signature, updates)


class RegridConservative(Operator):
    """Wrap :func:`xrops.interpolate.regrid_conservative` — first-order
    conservative (area-weighted) regrid onto another rectilinear grid.

    ``mode="mean"`` preserves the area integral of intensive fields;
    ``mode="sum"`` preserves the total of extensive per-cell fields. See
    the primitive for the bounds inference, longitude wrap and NaN rules.

    The effective target cell bounds are resolved at construction
    (explicit ``target_bounds`` > CF ``bounds`` attribute > midpoints
    between centres) and serialised by :meth:`get_config` as
    ``{dim: [[lo, hi], ...]}``, so an operator rebuilt from its config
    regrids onto exactly the same cells.

    Args:
        target: Target grid — a dataset / data array whose coordinates
            include ``dims`` (a CF ``bounds`` attribute is honoured), or a
            mapping ``{dim: centres}``.
        dims: The two dims to regrid, ``(lat, lon)`` order on a spherical
            geometry.
        geometry: ``"spherical"`` or ``"planar"``.
        target_bounds: Explicit target cell bounds per dim, as ``(n + 1,)``
            edges or CF ``(n, 2)`` bounds; overrides the target's own.
        mode: ``"mean"`` or ``"sum"``.
        normalize: ``"fracarea"`` or ``"destarea"``.
        skipna: Whether NaN source cells are skipped.

    Example:
        ```pycon
        >>> import numpy as np, xarray as xr
        >>> from xrops.interpolate import RegridConservative
        >>> lat, lon = np.arange(-9.5, 10.0, 1.0), np.arange(0.5, 20.0, 1.0)
        >>> ds = xr.Dataset(
        ...     {"flux": (("lat", "lon"), np.ones((lat.size, lon.size)))},
        ...     coords={"lat": lat, "lon": lon},
        ... )
        >>> target = {"lat": np.arange(-8.0, 10.0, 4.0), "lon": [5.0, 15.0]}
        >>> op = RegridConservative(target)
        >>> op(ds)["flux"].shape
        (5, 2)

        ```
    """

    def __init__(
        self,
        target: _grid_to_grid.GridLike,
        *,
        dims: tuple[str, str] = ("lat", "lon"),
        geometry: _grid_to_grid.Geometry = "spherical",
        target_bounds: Mapping[str, _grid_to_grid.BoundsLike] | None = None,
        mode: _grid_to_grid.RegridMode = "mean",
        normalize: _grid_to_grid.Normalize = "fracarea",
        skipna: bool = True,
    ):
        self.dims = tuple(dims)
        if len(self.dims) != 2:
            raise ValueError(f"dims must name exactly two dimensions, got {dims!r}")
        self.target = target
        self._target_coords = {
            d: _grid_to_grid._centres(target, d, what="target") for d in self.dims
        }
        self._target_bounds = {
            d: _grid_to_grid._resolve_intervals(target, d, target_bounds, what="target")
            for d in self.dims
        }
        self.geometry = geometry
        self.mode = mode
        self.normalize = normalize
        self.skipna = skipna

    def _apply(self, ds):
        return _grid_to_grid.regrid_conservative(
            ds,
            self.target,
            dims=self.dims,
            geometry=self.geometry,
            target_bounds=self._target_bounds,
            mode=self.mode,
            normalize=self.normalize,
            skipna=self.skipna,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "target": {d: c.tolist() for d, c in self._target_coords.items()},
            "dims": list(self.dims),
            "geometry": self.geometry,
            "target_bounds": {d: b.tolist() for d, b in self._target_bounds.items()},
            "mode": self.mode,
            "normalize": self.normalize,
            "skipna": self.skipna,
        }

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        updates = {d: int(c.size) for d, c in self._target_coords.items()}
        try:
            is_complex = np.issubdtype(
                np.dtype(input_signature.dtype), np.complexfloating
            )
        except TypeError:  # unknown (None) or non-numpy dtype tag
            is_complex = False
        return _sig.make(
            _sig.sizes(_sig.replace_dims(input_signature, updates)),
            dtype=np.complex128 if is_complex else np.float64,
        )


# ---------- binning --------------------------------------------------------


class Bin2D(Operator):
    """Wrap :func:`xrops.interpolate.bin_2d`."""

    def __init__(
        self,
        grid: _binning.Grid,
        statistic: str = "mean",
        lon: str = "lon",
        lat: str = "lat",
    ):
        self.grid = grid
        self.statistic = statistic
        self.lon = lon
        self.lat = lat

    def _apply(self, da):
        return _binning.bin_2d(
            da,
            grid=self.grid,
            statistic=self.statistic,
            lon=self.lon,
            lat=self.lat,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "grid": "<Grid>",
            "statistic": self.statistic,
            "lon": self.lon,
            "lat": self.lat,
        }

    def fingerprint(self) -> dict[str, str]:
        """Digests of the grid's coordinates, which the config leaves out."""
        return _grid_digests(self.grid)

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        return _sig.make(
            {self.lat: len(self.grid.lat), self.lon: len(self.grid.lon)},
            dtype=input_signature.dtype,
        )


class Histogram2D(Operator):
    """Wrap :func:`xrops.interpolate.histogram_2d`."""

    def __init__(self, grid: _binning.Grid, lon: str = "lon", lat: str = "lat"):
        self.grid = grid
        self.lon = lon
        self.lat = lat

    def _apply(self, da):
        return _binning.histogram_2d(da, grid=self.grid, lon=self.lon, lat=self.lat)

    def get_config(self) -> dict[str, Any]:
        return {"grid": "<Grid>", "lon": self.lon, "lat": self.lat}

    def fingerprint(self) -> dict[str, str]:
        """Digests of the grid's coordinates, which the config leaves out."""
        return _grid_digests(self.grid)

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        return _sig.make(
            {self.lat: len(self.grid.lat), self.lon: len(self.grid.lon)},
            dtype=input_signature.dtype,
        )


# ---------- points → grid --------------------------------------------------


class PointsToGrid(Operator):
    """Wrap :func:`xrops.interpolate.points_to_grid`.

    Expects a 3-tuple ``(lons, lats, values)`` as input.
    """

    def __init__(self, grid: _binning.Grid, statistic: str = "mean"):
        self.grid = grid
        self.statistic = statistic

    def _apply(self, payload) -> xr.DataArray:
        lons, lats, values = payload
        return _points_to_grid.points_to_grid(
            lons, lats, values, grid=self.grid, statistic=self.statistic
        )

    def get_config(self) -> dict[str, Any]:
        return {"grid": "<Grid>", "statistic": self.statistic}

    def fingerprint(self) -> dict[str, str]:
        """Digests of the grid's coordinates, which the config leaves out."""
        return _grid_digests(self.grid)

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        return _sig.make(
            {"lat": len(self.grid.lat), "lon": len(self.grid.lon)},
            dtype=input_signature.dtype,
        )


class GriddataToGrid(Operator):
    """Wrap :func:`xrops.interpolate.griddata_to_grid`.

    Expects a 3-tuple ``(lons, lats, values)`` as input, so — like
    :class:`PointsToGrid` — it is not ``DataTree``-mappable.
    """

    def __init__(
        self,
        grid: _binning.Grid,
        *,
        method: _points_to_grid.GriddataMethod = "cubic",
        fill_value: float = np.nan,
    ):
        self.grid = grid
        self.method = method
        self.fill_value = float(fill_value)

    def _apply(self, payload) -> xr.DataArray:
        lons, lats, values = payload
        return _points_to_grid.griddata_to_grid(
            lons,
            lats,
            values,
            grid=self.grid,
            method=self.method,
            fill_value=self.fill_value,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "grid": "<Grid>",
            "method": self.method,
            "fill_value": _json_fill_value(self.fill_value),
        }

    def fingerprint(self) -> dict[str, str]:
        """Digests of the grid's coordinates, which the config leaves out."""
        return _grid_digests(self.grid)

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        # griddata_to_grid casts its inputs to float64 before triangulating,
        # so the result is float64 regardless of the payload's dtype.
        return _sig.make(
            {"lat": len(self.grid.lat), "lon": len(self.grid.lon)},
            dtype=np.dtype("float64"),
        )


class KDEToGrid(Operator):
    """Wrap :func:`xrops.interpolate.kde_to_grid`.

    Expects ``(lons, lats)`` or ``(lons, lats, weights)`` as input.
    """

    def __init__(
        self,
        grid: _binning.Grid,
        *,
        bandwidth: float | str = "scott",
        kernel: str = "gaussian",
        metric: str = "euclidean",
        algorithm: str = "auto",
        output: str = "density",
        rtol: float = 1e-4,
    ):
        self.grid = grid
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.metric = metric
        self.algorithm = algorithm
        self.output = output
        self.rtol = float(rtol)

    def _apply(self, payload) -> xr.DataArray:
        if len(payload) == 2:
            lons, lats = payload
            weights = None
        elif len(payload) == 3:
            lons, lats, weights = payload
        else:
            raise ValueError(
                "KDEToGrid expects (lons, lats) or (lons, lats, weights); "
                f"got payload of length {len(payload)}"
            )
        return _points_to_grid.kde_to_grid(
            lons,
            lats,
            self.grid,
            weights=weights,
            bandwidth=self.bandwidth,
            kernel=self.kernel,
            metric=self.metric,
            algorithm=self.algorithm,
            output=self.output,
            rtol=self.rtol,
        )

    def get_config(self) -> dict[str, Any]:
        # Coerce numpy scalar bandwidths so json.dumps(get_config()) works.
        bw = (
            self.bandwidth if isinstance(self.bandwidth, str) else float(self.bandwidth)
        )
        return {
            "grid": "<Grid>",
            "bandwidth": bw,
            "kernel": self.kernel,
            "metric": self.metric,
            "algorithm": self.algorithm,
            "output": self.output,
            "rtol": self.rtol,
        }

    def fingerprint(self) -> dict[str, str]:
        """Digests of the grid's coordinates, which the config leaves out."""
        return _grid_digests(self.grid)

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        return _sig.make(
            {"lat": len(self.grid.lat), "lon": len(self.grid.lon)},
            dtype=input_signature.dtype,
        )


class IDWToGrid(Operator):
    """Wrap :func:`xrops.interpolate.idw_to_grid`.

    Expects a 3-tuple ``(lons, lats, values)`` as input.
    """

    def __init__(
        self,
        grid: _binning.Grid,
        *,
        k: int = 8,
        power: float = 2.0,
        metric: _knn.Metric = "euclidean",
        max_distance: float | None = None,
        eps: float = 1e-12,
        workers: int = 1,
    ):
        _knn._validate_idw_args(k, power, metric, max_distance, eps)
        self.grid = grid
        self.k = k
        self.power = power
        self.metric = metric
        self.max_distance = max_distance
        self.eps = eps
        self.workers = workers

    def _apply(self, payload):
        lons, lats, values = payload
        return _knn.idw_to_grid(
            lons,
            lats,
            values,
            self.grid,
            k=self.k,
            power=self.power,
            metric=self.metric,
            max_distance=self.max_distance,
            eps=self.eps,
            workers=self.workers,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "grid": "<Grid>",
            "k": self.k,
            "power": self.power,
            "metric": self.metric,
            "max_distance": self.max_distance,
            "eps": self.eps,
            "workers": self.workers,
        }

    def fingerprint(self) -> dict[str, str]:
        """Digests of the grid's coordinates, which the config leaves out."""
        return _grid_digests(self.grid)

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        return _sig.make(
            {"lat": len(self.grid.lat), "lon": len(self.grid.lon)},
            dtype=input_signature.dtype,
        )


class IDWToPoints(Operator):
    """Wrap :func:`xrops.interpolate.idw_to_points`.

    Expects source ``(lons, lats, values)`` as input.
    """

    def __init__(
        self,
        dst_lons: np.ndarray,
        dst_lats: np.ndarray,
        *,
        k: int = 8,
        power: float = 2.0,
        metric: _knn.Metric = "euclidean",
        max_distance: float | None = None,
        eps: float = 1e-12,
        workers: int = 1,
    ):
        _knn._validate_idw_args(k, power, metric, max_distance, eps)
        self.dst_lons = np.asarray(dst_lons)
        self.dst_lats = np.asarray(dst_lats)
        self.k = k
        self.power = power
        self.metric = metric
        self.max_distance = max_distance
        self.eps = eps
        self.workers = workers

    def _apply(self, payload):
        lons, lats, values = payload
        return _knn.idw_to_points(
            lons,
            lats,
            values,
            self.dst_lons,
            self.dst_lats,
            k=self.k,
            power=self.power,
            metric=self.metric,
            max_distance=self.max_distance,
            eps=self.eps,
            workers=self.workers,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "dst_lons": self.dst_lons.tolist(),
            "dst_lats": self.dst_lats.tolist(),
            "k": self.k,
            "power": self.power,
            "metric": self.metric,
            "max_distance": self.max_distance,
            "eps": self.eps,
            "workers": self.workers,
        }

    def compute_output_signature(self, input_signature: Any) -> Signature:
        # Payload is a (lons, lats, values) tuple — pull dtype from values.
        if isinstance(input_signature, tuple) and len(input_signature) == 3:
            dtype = input_signature[2].dtype
        else:
            dtype = getattr(input_signature, "dtype", None)
        out_shape = np.broadcast_shapes(self.dst_lons.shape, self.dst_lats.shape)
        dims = (
            {"point": int(out_shape[0])}
            if len(out_shape) == 1
            else {f"dim_{i}": int(s) for i, s in enumerate(out_shape)}
        )
        return _sig.make(dims, dtype=dtype)


# ---------- grid → points --------------------------------------------------


class SampleAtPoints(Operator):
    """Wrap :func:`xrops.interpolate.sample_at_points`."""

    def __init__(
        self,
        points: xr.Dataset,
        *,
        coords: tuple[str, ...] = ("lat", "lon"),
        method: _grid_to_points.Method = "linear",
        fill_value: float | None = np.nan,
        bounds_error: bool = False,
        point_dim: str = "points",
    ):
        self.points = points
        self.coords = tuple(coords)
        self.method = method
        self.fill_value = fill_value
        self.bounds_error = bounds_error
        self.point_dim = point_dim

    def _apply(self, data):
        def _sample(da):
            return _grid_to_points.sample_at_points(
                da,
                self.points,
                coords=self.coords,
                method=self.method,
                fill_value=self.fill_value,
                bounds_error=self.bounds_error,
                point_dim=self.point_dim,
            )

        if isinstance(data, xr.Dataset):
            return data.map(_sample)
        return _sample(data)

    def get_config(self) -> dict[str, Any]:
        return {
            "points": f"<Dataset sizes={dict(self.points.sizes)!r}>",
            "coords": list(self.coords),
            "method": self.method,
            "fill_value": _json_fill_value(self.fill_value),
            "bounds_error": self.bounds_error,
            "point_dim": self.point_dim,
        }

    def fingerprint(self) -> dict[str, str]:
        """Digests of the coordinates of ``points``, which the config leaves out."""
        return coordinate_digests(self.points, self.coords)

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        dims = {
            dim: size
            for dim, size in _sig.sizes(input_signature).items()
            if dim not in self.coords
        }
        dims[self.point_dim] = self.points.sizes.get(self.point_dim)
        return _sig.make(dims, dtype=input_signature.dtype)


class AlongTrack(Operator):
    """Wrap :func:`xrops.interpolate.along_track`."""

    def __init__(
        self,
        track: xr.Dataset,
        *,
        coords: tuple[str, ...] = ("time", "lat", "lon"),
        method: _grid_to_points.Method = "linear",
        fill_value: float | None = np.nan,
        point_dim: str = "points",
        wrap_lon: str | None = None,
    ):
        self.track = track
        self.coords = tuple(coords)
        self.method = method
        self.fill_value = fill_value
        self.point_dim = point_dim
        self.wrap_lon = wrap_lon

    def _apply(self, data):
        def _sample(da):
            return _grid_to_points.along_track(
                da,
                self.track,
                coords=self.coords,
                method=self.method,
                fill_value=self.fill_value,
                point_dim=self.point_dim,
                wrap_lon=self.wrap_lon,
            )

        if isinstance(data, xr.Dataset):
            return data.map(_sample)
        return _sample(data)

    def get_config(self) -> dict[str, Any]:
        return {
            "track": f"<Dataset sizes={dict(self.track.sizes)!r}>",
            "coords": list(self.coords),
            "method": self.method,
            "fill_value": _json_fill_value(self.fill_value),
            "point_dim": self.point_dim,
            "wrap_lon": self.wrap_lon,
        }

    def fingerprint(self) -> dict[str, str]:
        """Digests of the coordinates of ``track``, which the config leaves out."""
        return coordinate_digests(self.track, self.coords)

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        dims = {
            dim: size
            for dim, size in _sig.sizes(input_signature).items()
            if dim not in self.coords
        }
        dims[self.point_dim] = self.track.sizes.get(self.point_dim)
        return _sig.make(dims, dtype=input_signature.dtype)


# ---------- smoothers ------------------------------------------------------


def _map_over_dataset_or_dataarray(
    data: xr.Dataset | xr.DataArray,
    dim: str | Sequence[str],
    fn,
) -> xr.Dataset | xr.DataArray:
    """Apply a DataArray-only smoother kernel to a Dataset or DataArray.

    Variables that don't carry every requested dim (or aren't numeric)
    pass through unchanged; everything else is run through ``fn``. The
    Dataset must itself carry every requested dim.
    """
    if isinstance(data, xr.DataArray):
        return fn(data)

    dims_required: tuple[str, ...] = (dim,) if isinstance(dim, str) else tuple(dim)
    missing = tuple(d for d in dims_required if d not in data.dims)
    if missing:
        if len(missing) == 1:
            raise ValueError(
                f"dim {missing[0]!r} not in Dataset dims {tuple(data.dims)}"
            )
        raise ValueError(
            f"dim entries {missing} not in Dataset dims {tuple(data.dims)}"
        )
    out_vars: dict[str, xr.DataArray] = {}
    for name, da in data.data_vars.items():
        carries_all = all(d in da.dims for d in dims_required)
        if not carries_all or not np.issubdtype(da.dtype, np.number):
            out_vars[str(name)] = da
            continue
        out_vars[str(name)] = fn(da)
    return xr.Dataset(out_vars, coords=data.coords, attrs=dict(data.attrs))


class MovingAverage(Operator):
    """Wrap :func:`xrops.interpolate._src.smooth.moving_average`."""

    def __init__(
        self,
        dim: str,
        window: int,
        *,
        center: bool = True,
        min_periods: int | None = None,
    ):
        if not isinstance(window, int) or isinstance(window, bool):
            raise TypeError(f"window must be an int, got {type(window).__name__}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if min_periods is not None and (
            not isinstance(min_periods, int) or min_periods < 0
        ):
            raise ValueError(
                f"min_periods must be a non-negative int or None, got {min_periods!r}"
            )
        self.dim = dim
        self.window = window
        self.center = bool(center)
        self.min_periods = min_periods

    def _apply(self, ds):
        def _fn(da: xr.DataArray) -> xr.DataArray:
            return _smooth.moving_average(
                da,
                dim=self.dim,
                window=self.window,
                center=self.center,
                min_periods=self.min_periods,
            )

        return _map_over_dataset_or_dataarray(ds, self.dim, _fn)

    def get_config(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "window": self.window,
            "center": self.center,
            "min_periods": self.min_periods,
        }


class GaussianSmooth(Operator):
    """Wrap :func:`xrops.interpolate._src.smooth.gaussian_smooth`."""

    def __init__(self, dim: str, sigma: float, *, truncate: float = 4.0):
        if sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        self.dim = dim
        self.sigma = float(sigma)
        self.truncate = float(truncate)

    def _apply(self, ds):
        def _fn(da: xr.DataArray) -> xr.DataArray:
            return _smooth.gaussian_smooth(
                da, dim=self.dim, sigma=self.sigma, truncate=self.truncate
            )

        return _map_over_dataset_or_dataarray(ds, self.dim, _fn)

    def get_config(self) -> dict[str, Any]:
        return {"dim": self.dim, "sigma": self.sigma, "truncate": self.truncate}


class GaussianSmoothMasked(Operator):
    """Wrap :func:`xrops.interpolate._src.smooth.gaussian_smooth_masked`."""

    def __init__(
        self,
        *,
        dim: str | Sequence[str],
        sigma: float | Mapping[str, float],
        truncate: float = 4.0,
        mode: str = "reflect",
        nan_aware: bool = True,
        min_weight: float = 1e-6,
    ):
        dims = _smooth._normalize_dims(dim)
        sigmas = _smooth._normalize_sigmas(sigma, dims)
        if truncate <= 0:
            raise ValueError(f"truncate must be > 0, got {truncate}")
        if min_weight < 0:
            raise ValueError(f"min_weight must be >= 0, got {min_weight}")

        self.dim: str | tuple[str, ...] = dim if isinstance(dim, str) else dims
        self.sigma: float | dict[str, float]
        if isinstance(sigma, Mapping):
            self.sigma = {d: sigmas[i] for i, d in enumerate(dims)}
        else:
            self.sigma = sigmas[0]
        self.truncate = float(truncate)
        self.mode = mode
        self.nan_aware = bool(nan_aware)
        self.min_weight = float(min_weight)

    def _apply(self, ds):
        def _fn(da: xr.DataArray) -> xr.DataArray:
            return _smooth.gaussian_smooth_masked(
                da,
                dim=self.dim,
                sigma=self.sigma,
                truncate=self.truncate,
                mode=self.mode,
                nan_aware=self.nan_aware,
                min_weight=self.min_weight,
            )

        return _map_over_dataset_or_dataarray(ds, self.dim, _fn)

    def get_config(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "sigma": self.sigma,
            "truncate": self.truncate,
            "mode": self.mode,
            "nan_aware": self.nan_aware,
            "min_weight": self.min_weight,
        }


class LowpassFilter(Operator):
    """Wrap :func:`xrops.interpolate._src.smooth.lowpass_filter`.

    For ``btype`` in ``{"low", "high", "lowpass", "highpass"}`` ``cutoff``
    is a scalar in ``(0, 1)``. For ``btype`` in
    ``{"bandpass", "bandstop"}`` it is a length-2 sequence. Validation
    is delegated to the private kernel.
    """

    def __init__(
        self,
        dim: str,
        cutoff: Any,
        *,
        order: int = 4,
        btype: str = "low",
    ):
        if not isinstance(order, int) or isinstance(order, bool):
            raise TypeError(f"order must be an int, got {type(order).__name__}")
        self.dim = dim
        if np.isscalar(cutoff):
            self.cutoff: Any = float(cutoff)
        else:
            pair = tuple(float(v) for v in cutoff)
            if len(pair) != 2:
                raise ValueError(f"cutoff sequence must have length 2, got {len(pair)}")
            self.cutoff = pair
        self.order = order
        self.btype = btype

    def _apply(self, ds):
        def _fn(da: xr.DataArray) -> xr.DataArray:
            return _smooth.lowpass_filter(
                da,
                dim=self.dim,
                cutoff=self.cutoff,
                order=self.order,
                btype=self.btype,
            )

        return _map_over_dataset_or_dataarray(ds, self.dim, _fn)

    def get_config(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "cutoff": (
                list(self.cutoff) if isinstance(self.cutoff, tuple) else self.cutoff
            ),
            "order": self.order,
            "btype": self.btype,
        }


# ---------- coord remap ----------------------------------------------------


class RemapAxis(Operator):
    """Generic axis remapping (D12).

    Replaces the ``source_axis`` dimension in the input Dataset with a
    new dimension whose coordinate values are ``target_axis``. Every
    numeric variable that carries ``source_axis`` is interpolated onto
    the target axis.

    Args:
        source_axis: Name of the existing dimension to remap.
        target_axis: Target coordinate values. If an :class:`xr.DataArray`,
            its ``.name`` becomes the new dim name; otherwise the new dim
            name defaults to ``target_name`` or ``source_axis``.
        target_name: Optional explicit new dim name.
        method: ``"linear"`` or ``"nearest"``.
        source_coords: Name of a coordinate on the input supplying
            per-column source axis values (e.g. ``"z_agl"`` on a
            terrain-following grid). It must carry ``source_axis`` and may
            vary along the other dims. ``None`` uses the 1-D dimension
            coordinate.
        extrapolate: ``"nan"`` (default) — targets outside a column's range
            become ``NaN``; ``"nearest"`` — they hold the column's end
            value.

    Example:
        Model-level temperature with a 4-D height-above-ground coordinate
        onto fixed heights, holding the end values beyond each column:

        ```pycon
        >>> import numpy as np, xarray as xr
        >>> from xrops.interpolate import ToHeight
        >>> level = np.arange(4)[None, :, None, None]
        >>> z_agl = 20.0 * (level + 1) + np.zeros((2, 4, 3, 3))
        >>> ds = xr.Dataset(
        ...     {"t": (("time", "level", "y", "x"), 300.0 - 0.01 * z_agl)},
        ...     coords={"z_agl": (("time", "level", "y", "x"), z_agl)},
        ... )
        >>> heights = np.array([10.0, 50.0, 90.0])
        >>> op = ToHeight(heights, source_coords="z_agl", extrapolate="nearest")
        >>> op(ds)["t"].dims
        ('time', 'height', 'y', 'x')

        ```
    """

    def __init__(
        self,
        source_axis: str,
        target_axis: xr.DataArray | np.ndarray | list,
        *,
        target_name: str | None = None,
        method: str = "linear",
        source_coords: str | None = None,
        extrapolate: Extrapolate = "nan",
    ):
        self.source_axis = source_axis
        if isinstance(target_axis, xr.DataArray):
            self._target_da = target_axis
            self._target_values: np.ndarray = np.asarray(
                target_axis.values, dtype=float
            )
            self._inferred_name = target_axis.name
        else:
            self._target_da = None
            self._target_values = np.asarray(target_axis, dtype=float)
            self._inferred_name = None
        self.target_name = target_name
        self.method = method
        self.source_coords = source_coords
        self.extrapolate = extrapolate

    def _apply(self, ds):
        target = self._target_da if self._target_da is not None else self._target_values

        def _fn(da: xr.DataArray) -> xr.DataArray:
            return _coord_remap.remap_axis(
                da,
                source_dim=self.source_axis,
                target_coords=target,
                target_name=self.target_name,
                method=self.method,
                source_coords=self.source_coords,
                extrapolate=self.extrapolate,
            )

        if isinstance(ds, xr.DataArray):
            return _fn(ds)

        if self.source_axis not in ds.dims:
            raise ValueError(
                f"source_dim {self.source_axis!r} not in Dataset dims {tuple(ds.dims)}"
            )
        new_name = self._resolve_target_name()
        tgt_values = self._target_values
        out_vars: dict[str, xr.DataArray] = {}
        for name, da in ds.data_vars.items():
            if self.source_axis not in da.dims:
                # Variable doesn't depend on the source axis — pass through.
                out_vars[str(name)] = da
                continue
            if not np.issubdtype(da.dtype, np.number):
                # A non-numeric variable that depends on source_axis cannot be
                # interpolated; passing it through would leave the output with a
                # phantom source_axis (and possibly incompatible sizes).
                raise TypeError(
                    f"variable {name!r} carries source_dim {self.source_axis!r} "
                    f"but has non-numeric dtype {da.dtype}; drop or convert it "
                    "before calling remap_axis"
                )
            out_vars[str(name)] = _fn(da)
        base_coords = {
            cname: c
            for cname, c in ds.coords.items()
            if self.source_axis not in c.dims and cname != self.source_axis
        }
        base_coords[new_name] = xr.DataArray(
            tgt_values, dims=(new_name,), name=new_name
        )
        return xr.Dataset(out_vars, coords=base_coords, attrs=dict(ds.attrs))

    def get_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "source_axis": self.source_axis,
            "target_axis": self._target_values.tolist(),
            "target_name": self._resolve_target_name(),
            "method": self.method,
        }
        # Emitted only when set, so configs written before these options
        # existed (1-D coordinate, NaN outside the range) stay identical.
        if self.source_coords is not None:
            cfg["source_coords"] = self.source_coords
        if self.extrapolate != "nan":
            cfg["extrapolate"] = self.extrapolate
        return cfg

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        target_name = self._resolve_target_name()
        dims = {}
        for name, size in _sig.sizes(input_signature).items():
            if name == self.source_axis:
                dims[target_name] = len(self._target_values)
            else:
                dims[name] = size
        return _sig.make(dims, dtype=input_signature.dtype)

    def _resolve_target_name(self) -> str:
        if self.target_name is not None:
            return self.target_name
        if self._inferred_name is not None:
            return str(self._inferred_name)
        return self.source_axis


# Vertical presets — thin specializations that pin convention names. The
# user supplies the target coordinate values; the preset names the new
# dim and the source dim conventionally.


class _VerticalPreset(RemapAxis):
    """Common base for vertical-axis presets — pins ``target_name`` only."""

    _DEFAULT_TARGET_NAME: str = ""
    _DEFAULT_SOURCE: str = "depth"

    def __init__(
        self,
        target_axis: xr.DataArray | np.ndarray | list,
        *,
        source_axis: str | None = None,
        target_name: str | None = None,
        method: str = "linear",
        source_coords: str | None = None,
        extrapolate: Extrapolate = "nan",
    ):
        super().__init__(
            source_axis=source_axis or self._DEFAULT_SOURCE,
            target_axis=target_axis,
            target_name=target_name or self._DEFAULT_TARGET_NAME,
            method=method,
            source_coords=source_coords,
            extrapolate=extrapolate,
        )


class ToSigma(_VerticalPreset):
    """Remap a depth axis to terrain-following ``sigma`` values."""

    _DEFAULT_TARGET_NAME = "sigma"
    _DEFAULT_SOURCE = "depth"


class FromSigma(_VerticalPreset):
    """Remap a ``sigma`` axis back to a fixed depth grid."""

    _DEFAULT_TARGET_NAME = "depth"
    _DEFAULT_SOURCE = "sigma"


class ToIsopycnal(_VerticalPreset):
    """Remap a depth axis to potential-density (isopycnal) levels."""

    _DEFAULT_TARGET_NAME = "sigma_theta"
    _DEFAULT_SOURCE = "depth"


class ToPressureLevels(_VerticalPreset):
    """Remap a height/depth axis to standard pressure levels."""

    _DEFAULT_TARGET_NAME = "pressure"
    _DEFAULT_SOURCE = "level"


class ToHeight(_VerticalPreset):
    """Remap a pressure or hybrid axis to geometric height."""

    _DEFAULT_TARGET_NAME = "height"
    _DEFAULT_SOURCE = "level"


class ToPhase(Operator):
    """Fold a time axis onto a phase axis by binning + averaging.

    Phase is computed as ``((t - epoch) / period) mod 1`` and binned
    into ``n_bins`` evenly-spaced bins on ``[0, 1)``.

    Parameters
    ----------
    time_dim
        Name of the time dimension.
    period
        Length of one cycle, in the same units as the time coordinate.
    n_bins
        Number of phase bins.
    epoch
        Reference time at which phase = 0.
    """

    def __init__(
        self,
        time_dim: str,
        period: float,
        n_bins: int,
        *,
        epoch: float = 0.0,
    ):
        if period <= 0:
            raise ValueError(f"period must be > 0, got {period}")
        if n_bins < 1:
            raise ValueError(f"n_bins must be >= 1, got {n_bins}")
        self.time_dim = time_dim
        self.period = float(period)
        self.n_bins = int(n_bins)
        self.epoch = float(epoch)

    def _apply(self, ds):
        def _fn(da: xr.DataArray) -> xr.DataArray:
            return _coord_remap.to_phase(
                da,
                time_dim=self.time_dim,
                period=self.period,
                n_bins=self.n_bins,
                epoch=self.epoch,
            )

        if isinstance(ds, xr.DataArray):
            return _fn(ds)

        if self.time_dim not in ds.dims:
            raise ValueError(
                f"time_dim {self.time_dim!r} not in Dataset dims {tuple(ds.dims)}"
            )
        if self.time_dim not in ds.coords:
            raise ValueError(
                f"Dataset must carry a coordinate named {self.time_dim!r} "
                "to compute phase"
            )
        edges = np.linspace(0.0, 1.0, self.n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        out_vars: dict[str, xr.DataArray] = {}
        for name, da in ds.data_vars.items():
            if self.time_dim not in da.dims:
                out_vars[str(name)] = da
                continue
            if not np.issubdtype(da.dtype, np.number):
                raise TypeError(
                    f"variable {name!r} carries time_dim {self.time_dim!r} but "
                    f"has non-numeric dtype {da.dtype}; drop or convert it "
                    "before calling to_phase"
                )
            out_vars[str(name)] = _fn(da)
        base_coords = {
            cname: c
            for cname, c in ds.coords.items()
            if self.time_dim not in c.dims and cname != self.time_dim
        }
        base_coords["phase"] = xr.DataArray(centers, dims=("phase",), name="phase")
        return xr.Dataset(out_vars, coords=base_coords, attrs=dict(ds.attrs))

    def compute_output_signature(self, input_signature: Signature) -> Signature:
        dims = {}
        for name, size in _sig.sizes(input_signature).items():
            if name == self.time_dim:
                dims["phase"] = self.n_bins
            else:
                dims[name] = size
        return _sig.make(dims, dtype=input_signature.dtype)


# ---------- learned resolution change --------------------------------------

# Re-export Downscale / Upscale from _src.downscale so all Layer-1 Operators
# are reachable from xrops.interpolate.operators.
Downscale = _downscale.Downscale
Upscale = _downscale.Upscale


class FillNaN(Operator):
    """Replace NaN values with a constant.

    Promotes the inline op used in the V1.5 PSD demo to a library
    primitive. ``xrops.interpolate._src`` provides
    *interpolating* NaN fillers (``FillNaNSpatial`` / ``FillNaNTemporal``);
    this op is the constant-fill counterpart — useful for zeroing land
    cells before PSD scoring so they contribute no spectral energy.

    Args:
        value: Constant to substitute for NaN. Default ``0.0``.
    """

    def __init__(self, value: float = 0.0) -> None:
        self.value = float(value)

    def _apply(self, ds):
        return ds.fillna(self.value)

    def get_config(self) -> dict[str, Any]:
        return {"value": self.value}


__all__ = [
    "AlongTrack",
    "Bin2D",
    "CleanMask",
    "Coarsen",
    "Downscale",
    "FillNaN",
    "FillNaNBiharmonic",
    "FillNaNClimatology",
    "FillNaNIDW",
    "FillNaNLaplacian",
    "FillNaNRBF",
    "FillNaNSpatial",
    "FillNaNTemporal",
    "FromSigma",
    "GaussianSmooth",
    "GaussianSmoothMasked",
    "Histogram2D",
    "IDWToGrid",
    "IDWToPoints",
    "KDEToGrid",
    "LowpassFilter",
    "MaskBinaryClosing",
    "MaskBinaryOpening",
    "MaskRemoveSmallHoles",
    "MaskRemoveSmallObjects",
    "MovingAverage",
    "PointsToGrid",
    "Refine",
    "RegridLike",
    "RemapAxis",
    "ResampleTime",
    "SampleAtPoints",
    "ToHeight",
    "ToIsopycnal",
    "ToPhase",
    "ToPressureLevels",
    "ToSigma",
    "Upscale",
]
