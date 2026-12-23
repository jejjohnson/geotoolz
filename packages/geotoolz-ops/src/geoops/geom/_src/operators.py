"""Tier-B Operators — carrier-aware geometry transforms.

Each Operator wraps either a primitive in
:mod:`geoops.geom._src.array`, a `geoarray` geometry function (slicing,
``read_window``, ``pad``), or a `georeader` engine function
(``read.read_to_crs``, ``mosaic.spatial_mosaic``, ``rasterize.*``,
``vectorize.get_polygons``, ``griddata.georreference``). Every engine call
goes through :mod:`geoops._src.engine` (``to_engine`` in, ``from_engine`` /
``adopt_attrs`` out), so no georeader ``GeoTensor`` ever leaves an
operator. The two-tier discipline (``_src/array.py`` for numpy
primitives, ``_src/operators.py`` for ``GeoArray`` wrappers) mirrors the
rest of geotoolz.

Operators that carry concrete ``GeoArray`` / ``GeoDataFrame`` /
``Affine`` references in their constructor — `ReprojectLike`,
`ResampleLike`, `RasterizeLike`, `Rasterize`, `Georeference`, and
`Stitch` with a pinned target grid — set
``forbid_in_yaml = True`` because those objects are not JSON-safe and
hydra-zen ``builds()`` cannot recreate them from ``get_config()``.
"""

from __future__ import annotations

import warnings
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, cast

import geoarray
import numpy as np
from affine import Affine
from geoarray import DIMS, FrozenAttrs, GeoArray, GeoPoints, GridMismatchError
from geoarray.coords import Vertical
from geophysix.earth import SPHERE, WGS84, geodetic_to_ecef, sphere
from pipekit_array import array_namespace
from pipekit_ops import Operator, Signature, backend_of, get_adapter, is_traced
from pyproj import CRS
from radiomax.geometry import (
    apparent_position,
    bowtie_detector_positions,
    scan_angles,
    scan_pixel_growth,
)
from scipy.ndimage import shift as ndi_shift

from geoops._src.bands import band_count
from geoops._src.blending import normalize_overlap_add, overlap_add
from geoops._src.config import as_tuple
from geoops._src.dtype import as_float
from geoops._src.engine import (
    from_engine,
    is_off_grid,
    reproject_onto,
    to_engine,
    warp_onto,
)
from geoops._src.geo import (
    affine_of,
    as_pixel_window,
    grid_matches,
    pixel_xy,
    reject_georeader,
    reject_geotensor,
    require_geoarray,
    require_grid_match,
)
from geoops._src.scattered import functax_module, x64
from geoops._src.shape import BAND_AXIS, over_frames, require_ndim, single_band
from geoops._src.signature import (
    float_like,
    insert_dim,
    regrid,
    resize_spatial,
    spatial,
    with_dtype,
)
from geoops._src.valid import (
    carried_fill,
    invalid_pixel_mask,
    invalid_values,
    mask_invalid_to_nan,
    valid_pixels,
    wrap_filled,
)
from geoops._src.wrap import adopt_attrs, rewrap_attrs, rewrap_dims, wrap_like
from geoops.geom._src.array import (
    adaptive_difference,
    adaptive_gradient_2d,
    center_offsets,
    difference,
    feather_weights,
    gradient_2d,
    interp_resampling,
    is_north_up,
    resolve_resampling,
    resolve_scheme,
    target_slices,
    valid_pixel_mask,
)
from geoops.geom._src.datum import ELLIPSOID_DATUM, GEOID_CRS, geoid_undulation
from geoops.geom._src.sampling import (
    check_args,
    interp_with_plan,
    plan_at,
)
from geoops.geom._src.sar import terrain_correct
from geoops.geom._src.stencils import difference_offsets
from geoops.geom._src.warp import target_coordinates, warp


#: attrs keys `AntimeridianSplit` reads longitudes from, in order.
_LON_KEYS: tuple[str, ...] = ("lons", "lon", "longitude")

#: attrs key holding a `SegmentStitch` segment's ``segment_index`` /
#: ``n_segments`` mapping.
_SEGMENT_META = "__geotoolz_segment_meta__"


if TYPE_CHECKING:
    import geopandas as gpd
    from shapely.geometry.base import BaseGeometry

from geoops._src.coupling import Coupling
from geoops._src.optional import optional_name, optional_root


if TYPE_CHECKING:
    import rasterio.windows


def _registration_band(values: np.ndarray, band: int, name: str) -> np.ndarray:
    """The ``(H, W)`` registration band of a 2-D map or ``(C, H, W)`` cube.

    Registration pairs one scene with one reference, so a ``(T, C, H, W)``
    stack is rejected (``ValueError`` naming the operator) rather than
    having a time slice taken as a band.
    """
    arr = np.asarray(values)
    if require_ndim(arr, (2, 3), name) == 2:
        return arr
    return np.take(arr, int(band), axis=BAND_AXIS)


def _mean_imputed(band: np.ndarray) -> np.ndarray:
    """``band`` with its ``NaN`` (nodata) pixels set to the valid mean.

    A fill value such as ``-9999`` dominates a cross-correlation; the mean
    is neutral in the mean-subtracted spectrum.
    """
    finite = np.isfinite(band)
    if finite.all():
        return band
    return np.where(finite, band, band[finite].mean() if finite.any() else 0.0)


def _read_window_boundless(
    arr: np.ndarray, window: rasterio.windows.Window
) -> np.ndarray:
    """Zero-padded boundless window read of a plain array.

    Slices the window from ``arr`` and zero-pads any part that extends
    past the bottom/right edges (a plain array has no
    ``fill_value`` to use as the pad sentinel).
    """
    height, width = arr.shape[-2:]
    row0, col0 = int(window.row_off), int(window.col_off)
    row1 = row0 + int(window.height)
    col1 = col0 + int(window.width)
    view = arr[..., row0 : min(row1, height), col0 : min(col1, width)]
    pad_y = row1 - min(row1, height)
    pad_x = col1 - min(col1, width)
    if pad_y == 0 and pad_x == 0:
        return view
    pad_width = [(0, 0)] * (arr.ndim - 2) + [(0, pad_y), (0, pad_x)]
    return np.pad(view, pad_width, mode="constant", constant_values=0)


def _require_carrier_list(items: Any, op_name: str, what: str) -> None:
    """Refuse a single carrier where a list of them is expected.

    Raises:
        TypeError: ``items`` is a georeader ``GeoTensor`` (naming
            ``from_georeader``) or a single `GeoArray` / array rather than
            a sequence of `GeoArray`s.
    """
    reject_geotensor(items, op_name)
    if isinstance(items, GeoArray | np.ndarray) or not isinstance(items, Sequence):
        raise TypeError(
            f"{op_name} takes a list of GeoArray {what}; got {type(items).__name__}."
        )


def _same_fill(a: float | int, b: float | int) -> bool:
    """Whether two fill values are the same (``NaN`` matches ``NaN``)."""
    return bool(a == b) or bool(np.isnan(a) and np.isnan(b))


def _resample_to_shape(
    gt: GeoArray, shape: tuple[int, int], resampling: str, feature: str
) -> GeoArray:
    """GDAL's warp of ``gt`` onto ``shape`` pixels over the same extent.

    The transform is rebuilt per axis, so the output keeps the input's
    geographic extent. Nodata follows the carrier: its fill, or NaN for a
    fill-less float carrier (every NaN is invalid); a fill-less integer
    carrier has no invalid pixels. Invalid pixels are left out of every
    kernel, and the output's fill is written only where no valid input
    pixel contributes.
    """
    height, width = gt.shape[-2:]
    out_h, out_w = int(shape[0]), int(shape[1])
    transform = affine_of(gt) * Affine.scale(width / out_w, height / out_h)
    fill = gt.fill_value
    nodata = fill
    if fill is None and np.issubdtype(np.dtype(gt.dtype), np.floating):
        nodata = np.nan
    resampled = warp_onto(
        gt,
        dst_transform=transform,
        shape=(out_h, out_w),
        resampling=resolve_resampling(resampling),
        nodata=nodata,
        feature=feature,
    )
    return wrap_like(gt, np.asarray(resampled), transform=transform, fill_value=fill)


def _copied_attrs(ref: GeoArray, values: np.ndarray) -> dict[str, Any]:
    """Fresh attrs for a new-grid output built from ``ref`` (see ``rewrap_attrs``)."""
    return rewrap_attrs(
        ref.attrs, in_bands=band_count(ref.shape), out_bands=band_count(values.shape)
    )


def _mosaic_frame(gts: Sequence[GeoArray]) -> tuple[Affine, rasterio.windows.Window]:
    """Union-of-bounds frame on the first input's pixel grid.

    Mirrors the frame :func:`georeader.mosaic.spatial_mosaic` builds
    (first raster's CRS + pixel grid, outer-rounded to cover every
    input) without warping any data. Returns the frame transform and the
    ``(0, 0, W, H)`` output window.
    """
    rasterio = optional_root("rasterio.windows", "raster", feature="geoops.geom")
    transform_bounds = optional_name(
        "rasterio.warp",
        "transform_bounds",
        "raster",
        feature="geoops.geom",
    )
    window_utils = optional_name(
        "georeader",
        "window_utils",
        "sensors",
        feature="geoops.geom",
    )
    first = gts[0]
    first_transform = affine_of(first)
    first_crs = CRS.from_user_input(first.crs)
    all_bounds = []
    for gt in gts:
        bounds = gt.bounds
        if CRS.from_user_input(gt.crs) != first_crs:
            bounds = transform_bounds(gt.crs, first.crs, *bounds)
        all_bounds.append(bounds)
    union = (
        min(bound[0] for bound in all_bounds),
        min(bound[1] for bound in all_bounds),
        max(bound[2] for bound in all_bounds),
        max(bound[3] for bound in all_bounds),
    )
    window = window_utils.round_outer_window(
        rasterio.windows.from_bounds(*union, transform=first_transform)
    )
    transform = rasterio.windows.transform(window, first_transform)
    return transform, rasterio.windows.Window(
        col_off=0, row_off=0, width=window.width, height=window.height
    )


def _nan_masked(gt: GeoArray) -> GeoArray:
    """Floating copy of ``gt`` with its fill sentinel replaced by NaN.

    NaN then serves as both source and destination nodata when warping
    onto the mosaic frame, which also covers inputs whose
    ``fill_value`` is ``None``. The copy is ``float32`` for bands that it
    holds exactly (8- and 16-bit integers, ``float16`` / ``float32``) and
    ``float64`` otherwise, so a ``uint32``, ``int32`` or ``float64`` value
    survives the round trip.
    """
    values = np.asarray(gt)
    dtype = np.result_type(values.dtype, np.float32)
    arr = values.astype(dtype)
    fill = gt.fill_value
    if fill is not None and not np.isnan(fill):
        arr = np.where(values == fill, dtype.type(np.nan), arr)
    return gt.with_data(arr, fill_value=np.nan)


def _cast_like_gdal(values: np.ndarray, dtype: np.dtype, fill: Any) -> np.ndarray:
    """``values`` (NaN where no input contributes) in ``dtype``, as GDAL writes it.

    The stacked mosaic path warps floating copies, so its output is
    converted here the way GDAL's warper writes a band: NaN becomes
    ``fill``; an integer is rounded half up and clamped to the dtype's
    range (instead of truncated by ``astype``), and a covered pixel whose
    value lands on an integer ``fill`` is moved off it by one, towards the
    dtype's range, so it is not read as nodata.
    """
    dtype = np.dtype(dtype)
    valid = ~np.isnan(values)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype.type)
        values = np.clip(np.floor(np.where(valid, values, 0) + 0.5), info.min, info.max)
        if fill is not None and info.min <= fill <= info.max:
            off_fill = fill + 1 if fill == info.min else fill - 1
            values = np.where(valid & (values == fill), off_fill, values)
    return np.where(valid, values, fill).astype(dtype, copy=False)


def _nan_first(stack: np.ndarray, axis: int = 0) -> np.ndarray:
    """First non-NaN value along ``axis`` (NaN where every entry is NaN)."""
    index = np.expand_dims(np.argmax(~np.isnan(stack), axis=axis), axis)
    return np.take_along_axis(stack, index, axis=axis).squeeze(axis)


class Reproject(Operator):
    """Reproject a `GeoArray` to a destination CRS or onto a target grid.

    Two engines. ``engine="gdal"`` (the default) wraps
    :func:`georeader.read.read_to_crs`: the destination grid is anchored to
    the input's bounding box reprojected into ``dst_crs``, and the
    resolution defaults to the input's pixel size expressed in the
    destination CRS; it runs on NumPy only (a JAX carrier goes to the host
    and back, and a trace is refused). ``engine="interp"`` warps onto ``target``
    through a functax plan (the ``[interp]`` extra): the target pixel
    centres go through pyproj to the source CRS once, a scheme plans the
    read-out H on the source grid, and every frame and band is H y. It runs
    on NumPy and on JAX, under ``jax.jit`` / ``eqx.filter_jit`` too, and the
    centres are computed once per source CRS and reused.

    Geo-dependent: requires a georeferenced ``GeoArray`` input
    (transform + CRS); plain arrays raise ``TypeError``.

    Args:
        dst_crs: Target CRS as a string (EPSG code, WKT, PROJ string, or
            anything :class:`pyproj.CRS.from_user_input` accepts). Give
            ``dst_crs`` or ``target``, not both.
        resolution: Optional ``(pixel_size_x, pixel_size_y)`` in
            destination-CRS units, with ``dst_crs``. ``None`` lets georeader
            derive it from the source pixel size. Honoured even when
            ``dst_crs`` equals the input CRS (the call then acts as a
            resample).
        resampling: One of ``"nearest"``, ``"bilinear"`` /
            ``"linear"``, ``"cubic"`` / ``"bicubic"``,
            ``"cubic_spline"``, ``"lanczos"``, ``"average"``, ``"mode"``.
            ``engine="interp"`` takes the first four: functax's
            ``Nearest``, ``Linear``, ``Cubic`` (Keys, a = −½) and
            ``BSpline(3)``.
        engine: ``"gdal"`` or ``"interp"``.
        target: The output grid (a hashable `geoarray.Grid`, CRS
            included, or its ``get_config()``), instead of ``dst_crs``;
            ``engine="interp"`` needs it.
            Target pixels off the source grid, or reading its nodata with a
            non-zero weight, hold the fill (NaN for a float input without
            one). ``"cubic_spline"`` fits its coefficients to the whole
            raster, so nodata is first filled from the valid pixels around
            it: the targets beside a hole move by a small fraction of the
            raster's step from one pixel to the next.

    Examples:
        >>> import geoops as gz
        >>> # Reproject a UTM scene into geographic coords for plotting.
        >>> reproj = gz.geom.Reproject(
        ...     dst_crs="EPSG:4326", resampling="bilinear"
        ... )
        >>> geographic = reproj(utm_scene)
        >>> # The same warp onto a fixed grid, on JAX and under jit.
        >>> import equinox as eqx
        >>> import geoarray as ga
        >>> target = ga.Grid((0.001, 0.0, -104.0, 0.0, -0.001, 32.0), "EPSG:4326", (500, 500))
        >>> warp = eqx.filter_jit(
        ...     gz.geom.Reproject(target=target, resampling="bilinear", engine="interp")
        ... )
        >>> frames = warp(utm_scene.to_jax())  # (T, C, H, W) -> (T, C, 500, 500)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # resampled onto a new grid
    coupling: ClassVar[Coupling] = Coupling(
        couples={"space"}, effects={"space": "regrid"}, reach=None
    )

    def __init__(
        self,
        *,
        dst_crs: str | None = None,
        resolution: tuple[float, float] | None = None,
        resampling: str = "bilinear",
        engine: Literal["gdal", "interp"] = "gdal",
        target: geoarray.Grid | Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(target, Mapping):
            # a Grid's get_config, as from_state and YAML hand it back
            target = geoarray.Grid.from_config(dict(target.items()))
        if engine not in ("gdal", "interp"):
            raise ValueError(f"Reproject.engine is 'gdal' or 'interp', got {engine!r}")
        if (dst_crs is None) == (target is None):
            raise ValueError("Reproject takes dst_crs or target, not both or neither")
        if target is not None and resolution is not None:
            raise ValueError("Reproject: target fixes the resolution; drop resolution")
        if target is not None and not isinstance(target, geoarray.Grid):
            raise TypeError(
                f"Reproject.target is a geoarray.Grid, got {type(target).__name__}"
            )
        if engine == "interp":
            if target is None:
                raise ValueError("Reproject(engine='interp') needs target=")
            interp_resampling(resampling)
        self.dst_crs = dst_crs
        self.resolution = resolution
        self.resampling = resampling
        self.engine = engine
        self.target = target
        # runtime only: X_* = φ(target centres) per source CRS, not config
        self._coordinates: dict[Any, np.ndarray] = {}

    def _place_inputs(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        backends: tuple[str, ...] | None = None,
    ) -> tuple[tuple[Any, ...], dict[str, Any], bool]:
        # the functax engine runs on NumPy and JAX; GDAL on NumPy only
        if self.engine == "interp":
            return args, kwargs, False
        return super()._place_inputs(args, kwargs, backends)

    def compute_output_signature(self, input_signature: Any) -> Any:
        """The grid of ``target``, or one in ``dst_crs`` sized at run time."""
        if self.target is not None and not isinstance(self.target, Mapping):
            target = self.target
            return regrid(
                input_signature,
                target.height,
                target.width,
                crs=target.crs,
                res=target.res,
            )
        return regrid(
            input_signature, None, None, crs=self.dst_crs, res=self.resolution
        )

    def _apply(self, gt: GeoArray) -> GeoArray:
        if self.engine == "interp":
            require_geoarray(gt, "Reproject")
            return self._warp(gt)
        read = optional_name(
            "georeader", "read", "sensors", feature="geoops.geom.Reproject"
        )
        require_geoarray(gt, "Reproject")
        resampling = resolve_resampling(self.resampling)
        if self.target is not None:
            target = self.target
            return adopt_attrs(
                gt,
                reproject_onto(
                    gt,
                    dst_crs=None if target.crs is None else target.crs.to_string(),
                    dst_transform=target.affine,
                    shape=(target.height, target.width),
                    resampling=resampling,
                    feature="geoops.geom.Reproject",
                ),
            )
        engine_gt = to_engine(gt)
        if self.resolution is None:
            return adopt_attrs(
                gt, read.read_to_crs(engine_gt, self.dst_crs, resampling=resampling)
            )
        # ``read_to_crs`` returns its input untouched when the CRS already
        # matches, silently dropping ``resolution``; build the destination
        # grid explicitly so a same-CRS call still resamples.
        window, dst_transform = read.calculate_transform_window(
            engine_gt, self.dst_crs, self.resolution
        )
        return adopt_attrs(
            gt,
            reproject_onto(
                gt,
                dst_crs=self.dst_crs,
                dst_transform=dst_transform,
                shape=(int(window.height), int(window.width)),
                resampling=resampling,
                feature="geoops.geom.Reproject",
            ),
        )

    def _warp(self, gt: GeoArray) -> GeoArray:
        """The functax engine: f̂(X_*) = H y onto ``target``."""
        target = self.target
        assert target is not None  # the constructor requires it
        scheme, boundary = resolve_scheme(self.resampling)
        import jax

        coordinates = self._coordinates.get(gt.crs)
        if coordinates is None:
            coordinates = target_coordinates(target, gt.crs)
            self._coordinates[gt.crs] = coordinates
        host = gt.backend == "numpy"
        with x64("geoops.geom.Reproject") if host else nullcontext():
            values, fill = warp(gt, target, scheme, boundary, coordinates)
            if host:
                values = jax.device_get(values)
                transform: Any = np.asarray(target.transform)
            else:
                transform = jax.numpy.asarray(target.transform, dtype=jax.numpy.float64)
        return wrap_like(
            gt, values, transform=transform, fill_value=fill, crs=target.crs
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "dst_crs": self.dst_crs,
            "resolution": (None if self.resolution is None else list(self.resolution)),
            "resampling": self.resampling,
            "engine": self.engine,
            "target": None if self.target is None else self.target.get_config(),
        }


class ReprojectLike(Operator):
    """Reproject a `GeoArray` onto another `GeoArray`'s CRS + grid.

    Wraps :func:`georeader.read.read_reproject` onto ``like``'s grid
    (`geoops._src.engine.reproject_onto`): the output has the
    same CRS, transform, and spatial shape as ``like``. Useful for
    aligning auxiliary data (DEMs, masks, predictions from another
    sensor) onto a reference scene grid before downstream pipelines.

    Geo-dependent: requires a georeferenced ``GeoArray`` input
    (transform + CRS); plain arrays raise ``TypeError``.

    Note:
        ``like`` is a concrete ``GeoArray``, so this Operator is
        flagged ``forbid_in_yaml = True``.

    Args:
        like: The reference `GeoArray` whose grid (CRS + transform +
            spatial shape) is matched.
        resampling: See :class:`Reproject`.

    Examples:
        >>> import geoops as gz
        >>> # Align a coarse cloud mask onto the scene grid.
        >>> aligned_mask = gz.geom.ReprojectLike(
        ...     like=scene, resampling="nearest"
        ... )(coarse_mask)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # resampled onto another grid
    coupling: ClassVar[Coupling] = Coupling(
        couples={"space"}, effects={"space": "regrid"}, reach=None
    )

    forbid_in_yaml: ClassVar[bool] = True

    def __init__(self, *, like: GeoArray, resampling: str = "bilinear") -> None:
        self.like = like
        self.resampling = resampling

    def _apply(self, gt: GeoArray) -> GeoArray:
        name = type(self).__name__
        require_geoarray(gt, name)
        reject_georeader(self.like, f"{name} (like)")
        like = self.like
        return adopt_attrs(
            gt,
            reproject_onto(
                gt,
                dst_crs=like.crs,
                dst_transform=affine_of(like),
                shape=like.shape[-2:],
                resampling=resolve_resampling(self.resampling),
                feature=f"geoops.geom.{name}",
            ),
        )

    def get_config(self) -> dict[str, Any]:
        return {"like": repr(self.like), "resampling": self.resampling}


class ResampleLike(ReprojectLike):
    """Resample a `GeoArray` onto another `GeoArray`'s spatial grid.

    Alias of :class:`ReprojectLike`. The intent of the rename is purely
    pipeline-readability: in workflows where both inputs already share a
    CRS, ``ResampleLike`` reads as "match this grid" rather than
    "warp into a new projection".

    Examples:
        >>> import geoops as gz
        >>> # Downsample a 10 m S2 band onto a 20 m reference grid.
        >>> rs = gz.geom.ResampleLike(like=s2_20m, resampling="average")
        >>> b04_20m = rs(b04_10m)
    """


class PhaseAlign(Operator):
    """Sub-pixel image registration via phase cross-correlation.

    Arrays are interpreted as ``(H, W)`` or channel-first ``(C, H, W)``;
    the selected registration band is taken from the band axis (``-3``).
    A 4-D ``(T, C, H, W)`` stack raises ``ValueError``: register each
    frame separately. The estimated
    ``(dy, dx)`` shift (nodata pixels of either registration band set to
    that band's valid mean, so a fill value never drives the
    correlation) is applied with linear interpolation
    (``scipy.ndimage.shift``) when ``apply=True``.

    The registration math is pixel-space, so plain ``np.ndarray`` inputs
    are supported: they come back as plain shifted arrays. For
    ``GeoArray`` input the shifted array keeps the input's affine
    transform (which must share the reference's grid), so a feature at
    pixel ``(r, c)`` of the output sits at the same world coordinate as
    pixel ``(r, c)`` of the reference. Nodata pixels (fill or
    non-finite) are shifted as nodata, and edge pixels the shift uncovers
    have no data either: every output pixel interpolated from one holds
    the input's fill value (``NaN`` for a fill-less float input), so a
    sub-pixel shift grows a nodata region by up to one pixel. An integer
    input without a ``fill_value`` cannot mark nodata; its
    uncovered edge repeats the nearest edge pixel.

    Called as ``op(moving, reference)``: ``reference`` is the fixed scene
    the input is registered against, on the input's pixel grid
    (``ValueError`` otherwise).

    Args:
        upsample_factor: Sub-pixel upsampling factor passed to
            :func:`skimage.registration.phase_cross_correlation`.
        band: Band index (along the band axis) used for registration on
            3-D inputs.
        apply: If ``True`` (default), return the shifted image; if
            ``False``, return the raw ``(shift_y, shift_x, error)``
            tuple instead; the operator is then terminal (last step
            only) in a ``Sequential``.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # a shift estimated by cross-correlation over the scene, then applied
    coupling: ClassVar[Coupling] = Coupling(couples={"space"}, reach=None)

    def __init__(
        self,
        *,
        upsample_factor: int = 10,
        band: int = 0,
        apply: bool = True,
    ) -> None:
        self.upsample_factor = upsample_factor
        self.band = band
        self.apply = apply

    @property
    def _terminal(self) -> bool:  # ty: ignore[invalid-attribute-override]
        """The ``apply=False`` tuple breaks carrier-in / carrier-out."""
        return not self.apply

    def _apply(
        self, gt: GeoArray | np.ndarray, reference: GeoArray | np.ndarray
    ) -> GeoArray | np.ndarray | tuple[float, float, float]:
        phase_cross_correlation = optional_name(
            "skimage.registration",
            "phase_cross_correlation",
            "morph",
            feature="geoops.geom.PhaseAlign",
        )
        require_grid_match(gt, reference, "PhaseAlign", names=("moving", "reference"))
        arr = np.asarray(gt)
        mov_band = _mean_imputed(
            _registration_band(
                mask_invalid_to_nan(gt, dtype=np.float64), self.band, "PhaseAlign"
            )
        )
        ref_band = _mean_imputed(
            _registration_band(
                mask_invalid_to_nan(reference, dtype=np.float64),
                self.band,
                "PhaseAlign reference",
            )
        )
        shift, error, _phase = phase_cross_correlation(
            ref_band,
            mov_band,
            upsample_factor=self.upsample_factor,
        )
        shift_y = float(shift[0])
        shift_x = float(shift[1])
        if not self.apply:
            return shift_y, shift_x, float(error)
        # Shift the validity alongside the values so the linear
        # interpolation never blends a fill value into valid data: an
        # output pixel that draws any weight from a nodata pixel -- or from
        # beyond the edge -- is nodata. An integer carrier without a fill
        # value cannot mark nodata, so its uncovered edge repeats the edge
        # pixels instead.
        inexact = np.issubdtype(arr.dtype, np.inexact)
        fill = carried_fill(gt, arr.dtype)
        in_valid = valid_pixels(gt)
        values = np.where(in_valid, arr.astype(np.float64), 0.0)
        spatial_shift = (shift_y, shift_x)
        shifted = ndi_shift(
            values,
            shift=(0.0, *spatial_shift) if arr.ndim == 3 else spatial_shift,
            order=1,
            mode="nearest",
        )
        weight = ndi_shift(
            in_valid.astype(np.float64),
            shift=spatial_shift,
            order=1,
            mode="constant" if inexact or fill is not None else "nearest",
            cval=0.0,
        )
        valid = weight > 1.0 - 1e-9
        out = (
            shifted.astype(arr.dtype) if inexact else np.rint(shifted).astype(arr.dtype)
        )
        # The array shift already moves the content onto the reference
        # grid; keep the original transform (translating it as well would
        # cancel the alignment in world coordinates, #118).
        return wrap_filled(gt, out, fill_value=fill, valid=valid)


def _wrap_flow(gt: Any, reference: Any, flow: np.ndarray) -> Any:
    """Rewrap a ``(2, H, W)`` displacement field with ``NaN`` as its nodata.

    A displacement is a new quantity: pixels that are nodata in either
    scene (non-finite or equal to that scene's ``fill_value``)
    hold ``NaN`` and the output declares ``fill_value=NaN``.
    """
    valid = valid_pixels(gt) & valid_pixels(reference)
    return wrap_filled(gt, flow, fill_value=np.nan, valid=valid)


class OpticalFlowTVL1(Operator):
    """Dense per-pixel displacement via TV-L1 optical flow.

    Wraps :func:`skimage.registration.optical_flow_tvl1` on the selected
    registration band. The output is a ``(2, H, W)`` displacement field
    (``[dy, dx]`` per pixel) on the input's carrier: pixel-space math,
    so both ``GeoArray`` and plain ``np.ndarray`` inputs are supported
    and returned in kind. Pixels that are nodata in either scene are
    ``NaN`` (``fill_value=NaN``). Inputs are ``(H, W)`` or
    ``(C, H, W)``; a 4-D ``(T, C, H, W)`` stack raises ``ValueError``
    (compute the flow of each frame separately).

    Called as ``op(moving, reference)``: ``reference`` is the fixed scene
    the input is registered against, on the input's pixel grid
    (``ValueError`` otherwise).

    Args:
        band: Band index (along the band axis) used for registration on
            3-D inputs.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # a flow field between two frames, from a global variational fit
    coupling: ClassVar[Coupling] = Coupling(couples={"space", "time"}, reach=None)

    def __init__(self, *, band: int = 0) -> None:
        self.band = band

    def compute_output_signature(self, input_signature: Any) -> Any:
        """A ``(2, y, x)`` ``float32`` displacement field."""
        return insert_dim(spatial(input_signature, "float32"), "band", 2)

    def _apply(
        self, gt: GeoArray | np.ndarray, reference: GeoArray | np.ndarray
    ) -> GeoArray | np.ndarray:
        optical_flow_tvl1 = optional_name(
            "skimage.registration",
            "optical_flow_tvl1",
            "morph",
            feature="geoops.geom.OpticalFlowTVL1",
        )
        name = type(self).__name__
        require_grid_match(gt, reference, name, names=("moving", "reference"))
        flow = np.asarray(
            optical_flow_tvl1(
                _registration_band(
                    np.asarray(reference), self.band, f"{name} reference"
                ),
                _registration_band(np.asarray(gt), self.band, name),
            )
        )
        return _wrap_flow(gt, reference, flow)


class OpticalFlowILK(OpticalFlowTVL1):
    """Dense per-pixel displacement via iterative Lucas-Kanade optical flow.

    Same contract as :class:`OpticalFlowTVL1` (both carriers supported),
    delegating to :func:`skimage.registration.optical_flow_ilk`.
    """

    def compute_output_signature(self, input_signature: Any) -> Any:
        """A ``(2, y, x)`` ``float32`` displacement field."""
        return insert_dim(spatial(input_signature, "float32"), "band", 2)

    def _apply(
        self, gt: GeoArray | np.ndarray, reference: GeoArray | np.ndarray
    ) -> GeoArray | np.ndarray:
        optical_flow_ilk = optional_name(
            "skimage.registration",
            "optical_flow_ilk",
            "morph",
            feature="geoops.geom.OpticalFlowILK",
        )
        name = type(self).__name__
        require_grid_match(gt, reference, name, names=("moving", "reference"))
        flow = np.asarray(
            optical_flow_ilk(
                _registration_band(
                    np.asarray(reference), self.band, f"{name} reference"
                ),
                _registration_band(np.asarray(gt), self.band, name),
            )
        )
        return _wrap_flow(gt, reference, flow)


class Resize(Operator):
    """Resize a `GeoArray` to a target spatial shape.

    GDAL's warp (``rasterio.warp.reproject``, through the engine boundary)
    onto ``shape`` pixels over the input's geographic extent: the affine
    transform is re-based per axis while the pixel grid is densified or
    coarsened. ``"nearest"`` returns input values only, ``"average"`` is
    the mean of the valid input pixels under each output pixel, and the
    interpolating kernels widen when coarsening, so no separate
    anti-aliasing filter is needed.

    Nodata: invalid input pixels (the fill, or NaN for a fill-less float
    carrier) are left out of every kernel, and the fill is written only
    where no valid input pixel contributes. Integer bands keep their
    values and dtype.

    Geo-dependent (transform-updating): requires a georeferenced
    ``GeoArray`` input; plain arrays raise ``TypeError``.

    Args:
        shape: Target spatial shape ``(H, W)`` in pixels.
        resampling: Any :class:`rasterio.enums.Resampling` name
            (``"nearest"``, ``"bilinear"``, ``"cubic"``, ``"average"``,
            ``"mode"``, ``"lanczos"``, …), or the aliases ``"linear"`` and
            ``"bicubic"``. Default ``"bilinear"``.

    Examples:
        >>> import geoops as gz
        >>> tile = gz.geom.Resize(shape=(256, 256))(scene)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    coupling: ClassVar[Coupling] = Coupling(
        couples={"space"}, effects={"space": "regrid"}, reach=None
    )

    def __init__(
        self,
        *,
        shape: tuple[int, int],
        resampling: str = "bilinear",
    ) -> None:
        self.shape = shape
        self.resampling = resampling

    def compute_output_signature(self, input_signature: Any) -> Any:
        """The grid resampled to ``shape``."""
        return regrid(input_signature, *self.shape)

    def _apply(self, gt: GeoArray) -> GeoArray:
        require_geoarray(gt, "Resize")
        return _resample_to_shape(gt, self.shape, self.resampling, "geoops.geom.Resize")

    def get_config(self) -> dict[str, Any]:
        return {"shape": list(self.shape), "resampling": self.resampling}


class Resample(Operator):
    """Resample a `GeoArray` to a target spatial resolution.

    The output shape is derived per axis from the ratio of the input
    pixel size to the requested resolution,
    ``(round(H * res_y / dst_y), round(W * res_x / dst_x))``, and the
    pixels are GDAL's warp onto that grid, as in `Resize` (same kernels,
    same nodata handling, integer bands kept). The geographic extent is
    preserved, so the achieved pixel size matches ``resolution`` exactly
    only when it divides the extent.

    Geo-dependent: the target resolution is expressed in CRS units, so
    a georeferenced ``GeoArray`` input is required; plain arrays raise
    ``TypeError``.

    Args:
        resolution: Target ``(pixel_size_x, pixel_size_y)`` in
            input-CRS units.
        resampling: Any :class:`rasterio.enums.Resampling` name, or the
            aliases ``"linear"`` and ``"bicubic"`` (see `Resize`). Default
            ``"bilinear"``.

    Examples:
        >>> import geoops as gz
        >>> # Downsample a 10 m raster to 30 m, averaging the valid pixels.
        >>> coarse = gz.geom.Resample(resolution=(30.0, 30.0), resampling="average")(
        ...     fine_10m
        ... )
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    coupling: ClassVar[Coupling] = Coupling(
        couples={"space"}, effects={"space": "regrid"}, reach=None
    )

    def __init__(
        self,
        *,
        resolution: tuple[float, float],
        resampling: str = "bilinear",
    ) -> None:
        self.resolution = resolution
        self.resampling = resampling

    def compute_output_signature(self, input_signature: Any) -> Any:
        """The grid at ``resolution``, sized at run time."""
        return regrid(input_signature, None, None, res=self.resolution)

    def _apply(self, gt: GeoArray) -> GeoArray:
        require_geoarray(gt, "Resample")
        res_x, res_y = gt.res
        dst_x, dst_y = self.resolution
        height, width = gt.shape[-2:]
        shape = (
            max(round(height * res_y / abs(dst_y)), 1),
            max(round(width * res_x / abs(dst_x)), 1),
        )
        return _resample_to_shape(gt, shape, self.resampling, "geoops.geom.Resample")

    def get_config(self) -> dict[str, Any]:
        return {"resolution": list(self.resolution), "resampling": self.resampling}


class PadTo(Operator):
    """Pad a `GeoArray` up to a target spatial shape.

    Pads the spatial axes (``"y"``, ``"x"``) symmetrically so the output
    has *at least* ``shape`` pixels along each spatial axis. If the
    input already exceeds the target on an axis, that axis is left
    alone (no truncation — pair with :class:`CropTo` for that).

    The affine transform is re-based (``geoarray.pad`` for a constant
    pad with the carrier's own fill) so the *geographic* position of the
    existing data does not move; new rows appear to the top/bottom and
    new columns to the left/right. The output keeps the input's
    ``fill_value``.

    Pixel-space padding: plain ``np.ndarray`` inputs are supported and
    padded with :func:`numpy.pad` (returned as plain arrays); the
    transform bookkeeping only happens for ``GeoArray`` input.

    Args:
        shape: Target minimum spatial shape ``(H, W)``.
        mode: Numpy pad mode. ``"constant"`` (default), ``"edge"``,
            ``"reflect"``, ``"symmetric"``, ...
        fill_value: Constant value when ``mode == "constant"``. ``None``
            falls back to the carrier's ``fill_value``, or ``0``
            when the carrier has none (and for plain-array input).

    Examples:
        >>> import geoops as gz
        >>> # Pad to a multiple of 256 before tiling.
        >>> snug = gz.geom.PadTo(shape=(2048, 2048), fill_value=0)(scene)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(effects={"space": "regrid"})

    def __init__(
        self,
        *,
        shape: tuple[int, int],
        mode: str = "constant",
        fill_value: float | None = None,
    ) -> None:
        self.shape = shape
        self.mode = mode
        self.fill_value = fill_value

    def _apply(self, gt: GeoArray | np.ndarray) -> GeoArray | np.ndarray:
        reject_geotensor(gt, "PadTo")
        height, width = gt.shape[-2:]
        pad_y = max(self.shape[0] - height, 0)
        pad_x = max(self.shape[1] - width, 0)
        if pad_y == 0 and pad_x == 0:
            return gt
        pad_yx = (
            (pad_y // 2, pad_y - pad_y // 2),
            (pad_x // 2, pad_x - pad_x // 2),
        )
        carrier_fill = gt.fill_value if isinstance(gt, GeoArray) else None
        constant = self.fill_value
        if constant is None:
            # No explicit constant: the carrier's fill, else 0.
            constant = 0 if carrier_fill is None else carrier_fill
        if (
            isinstance(gt, GeoArray)
            and self.mode == "constant"
            and carrier_fill is not None
            and _same_fill(constant, carrier_fill)
        ):
            # Padding with the carrier's own fill is geoarray's ``pad``.
            return geoarray.pad(gt, pad_yx)
        data = gt.data if isinstance(gt, GeoArray) else np.asarray(gt)
        xp = gt.xp if isinstance(gt, GeoArray) else np
        pad_width = [(0, 0)] * (data.ndim - 2) + list(pad_yx)
        if self.mode == "constant":
            padded = xp.pad(data, pad_width, mode="constant", constant_values=constant)
        else:
            # `mode` is user-supplied (a numpy / jax.numpy pad-mode name);
            # the stubs only accept the literal names, so widen it for ty.
            padded = xp.pad(data, pad_width, mode=cast("Any", self.mode))
        if not isinstance(gt, GeoArray):
            return padded
        # geoarray's pad moves the transform on either backend (and under
        # jax.jit); the pixels are the ones padded above
        moved = geoarray.pad(gt.replace(fill_value=None), pad_yx, fill_value=0)
        return moved.with_data(padded, fill_value=carrier_fill)

    def get_config(self) -> dict[str, Any]:
        return {
            "shape": list(self.shape),
            "mode": self.mode,
            "fill_value": self.fill_value,
        }


class CropTo(Operator):
    """Crop a `GeoArray` to a target spatial shape.

    Anchors either at the centre (default) or upper-left corner of the
    input. The affine transform is updated by slicing the `GeoArray`, so
    the geographic extent of the surviving pixels is preserved.

    Pixel-space cropping: plain ``np.ndarray`` inputs are supported
    (sliced and returned as plain arrays); the transform bookkeeping
    only happens for ``GeoArray`` input.

    Args:
        shape: Target spatial shape ``(H, W)``. Must be ``<=`` the
            input shape; oversize crops raise ``ValueError``.
        anchor: ``"center"`` (default) or ``"upper_left"``.

    Examples:
        >>> import geoops as gz
        >>> # Centre-crop a 1024×1024 scene to a 512×512 chip.
        >>> chip = gz.geom.CropTo(shape=(512, 512))(scene)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(effects={"space": "regrid"})

    def __init__(self, *, shape: tuple[int, int], anchor: str = "center") -> None:
        self.shape = shape
        self.anchor = anchor

    def compute_output_signature(self, input_signature: Any) -> Any:
        """The grid cropped to ``shape``."""
        return resize_spatial(input_signature, *self.shape)

    def _apply(self, gt: GeoArray | np.ndarray) -> GeoArray | np.ndarray:
        reject_geotensor(gt, "CropTo")
        height, width = gt.shape[-2:]
        if self.shape[0] > height or self.shape[1] > width:
            raise ValueError(f"Cannot crop shape {(height, width)} to {self.shape}.")
        if self.anchor == "center":
            row_off, col_off = center_offsets((height, width), self.shape)
        elif self.anchor == "upper_left":
            row_off, col_off = 0, 0
        else:
            raise ValueError("anchor must be 'center' or 'upper_left'.")
        rows = slice(row_off, row_off + self.shape[0])
        cols = slice(col_off, col_off + self.shape[1])
        if not isinstance(gt, GeoArray):
            return np.asarray(gt)[..., rows, cols]
        return gt[..., rows, cols]

    def get_config(self) -> dict[str, Any]:
        return {"shape": list(self.shape), "anchor": self.anchor}


class CropToBounds(Operator):
    """Crop a `GeoArray` to a geographic bounding box.

    Thin wrapper over :func:`georeader.read.read_from_bounds` with
    ``boundless=False``: ``bounds`` are reprojected into the carrier's
    CRS if ``crs`` differs from it, the pixel window is rounded
    *outward* (every pixel the bounds touch, even partially, is kept —
    matching georeader's readers), and the intersection with the carrier
    is read. Non-intersecting bounds raise
    :class:`rasterio.windows.WindowError`.

    Geo-dependent: requires a georeferenced ``GeoArray`` input
    (transform + CRS); plain arrays raise ``TypeError``.

    Args:
        bounds: ``(minx, miny, maxx, maxy)`` in CRS units of ``crs``.
        crs: CRS of ``bounds``. ``None`` (default) means "same as the
            carrier".

    Examples:
        >>> import geoops as gz
        >>> # Crop a global mosaic to a small AOI in geographic coords.
        >>> aoi = gz.geom.CropToBounds(
        ...     bounds=(-10.0, 35.0, -8.0, 36.5), crs="EPSG:4326"
        ... )
        >>> patch = aoi(global_scene)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    coupling: ClassVar[Coupling] = Coupling(effects={"space": "regrid"})

    def __init__(
        self,
        *,
        bounds: tuple[float, float, float, float],
        crs: str | None = None,
    ) -> None:
        self.bounds = bounds
        self.crs = crs

    def _apply(self, gt: GeoArray) -> GeoArray:
        rasterio = optional_root(
            "rasterio.windows", "raster", feature="geoops.geom.CropToBounds"
        )
        read = optional_name(
            "georeader", "read", "sensors", feature="geoops.geom.CropToBounds"
        )
        require_geoarray(gt, "CropToBounds")
        cropped = read.read_from_bounds(
            to_engine(gt), tuple(self.bounds), crs_bounds=self.crs, boundless=False
        )
        if cropped is None:
            # georeader signals an empty intersection with ``None``.
            raise rasterio.windows.WindowError(
                f"CropToBounds: bounds {tuple(self.bounds)!r} (crs={self.crs!r}) "
                f"do not intersect the carrier's bounds {gt.bounds!r}."
            )
        return adopt_attrs(gt, cropped)

    def get_config(self) -> dict[str, Any]:
        return {"bounds": list(self.bounds), "crs": self.crs}


class Tile(Operator):
    """Split a `GeoArray` into spatial tiles.

    Wraps :func:`georeader.slices.create_windows` (with
    ``trim_incomplete=False``) and then reads each window with
    ``boundless=True`` so the trailing-edge tiles match ``size``
    exactly. Out-of-bounds areas are padded with the carrier's
    ``fill_value``; use :func:`Stitch` (which masks the
    sentinel) to recover the original extent. A ``GeoArray`` with
    ``fill_value=None`` is zero-padded instead — ``Stitch``
    cannot tell that padding from data, so pin its ``target_shape`` /
    ``target_transform`` to the source grid to drop it.

    Pixel-space tiling: plain ``np.ndarray`` inputs are supported and
    yield a list of plain arrays (out-of-bounds areas zero-padded, since
    a plain array carries no ``fill_value``). Note that
    :class:`Stitch` cannot reassemble plain-array tiles — it needs each
    tile's transform to place it.

    Args:
        size: Tile spatial shape ``(H, W)``.
        stride: Step between consecutive tile origins ``(sy, sx)``. The
            implied overlap is ``size - stride``. ``None`` (default)
            means non-overlapping tiles (``stride == size``).
        include_incomplete: Whether to keep edge tiles that don't fully
            fit (still emitted at ``size`` shape, padded as above).
            ``False`` drops them, so the trailing rows / columns that no
            full tile covers are not emitted at all.

    Examples:
        >>> import geoops as gz
        >>> # 512x512 tiles with 64-pixel overlap.
        >>> tiles = gz.geom.Tile(size=(512, 512), stride=(448, 448))(scene)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    coupling: ClassVar[Coupling] = Coupling(effects={"space": "split"}, kind="fan-out")

    def __init__(
        self,
        *,
        size: tuple[int, int],
        stride: tuple[int, int] | None = None,
        include_incomplete: bool = True,
    ) -> None:
        self.size = size
        self.stride = stride
        self.include_incomplete = include_incomplete

    def _apply(self, gt: GeoArray | np.ndarray) -> list[GeoArray] | list[np.ndarray]:
        rasterio = optional_root(
            "rasterio.windows", "raster", feature="geoops.geom.Tile"
        )
        slices = optional_name(
            "georeader",
            "slices",
            "sensors",
            feature="geoops.geom.Tile",
        )
        overlap: tuple[int, int] | None = None
        if self.stride is not None:
            overlap = (self.size[0] - self.stride[0], self.size[1] - self.stride[1])
            if overlap[0] < 0 or overlap[1] < 0:
                raise ValueError("stride must be less than or equal to size.")
        # ``trim_incomplete=False`` keeps every window at ``size`` so the
        # trailing tiles extend past the raster and get padded below
        # (georeader's default trims them to the raster bounds instead).
        windows = slices.create_windows(
            gt.shape[-2:],
            self.size,
            overlap=overlap,
            include_incomplete=self.include_incomplete,
            trim_incomplete=False,
        )
        reject_geotensor(gt, type(self).__name__)
        if not isinstance(gt, GeoArray):
            arr = np.asarray(gt)
            return [_read_window_boundless(arr, window) for window in windows]
        if gt.fill_value is not None:
            return [
                gt.read_window(as_pixel_window(window), boundless=True)
                for window in windows
            ]
        # ``read_window(boundless=True)`` refuses to pad without a fill
        # value; zero-pad like the plain-array path (the fill stays None).
        transform = affine_of(gt)
        return [
            wrap_like(
                gt,
                _read_window_boundless(np.asarray(gt), window),
                transform=rasterio.windows.transform(window, transform),
            )
            for window in windows
        ]

    def get_config(self) -> dict[str, Any]:
        return {
            "size": list(self.size),
            "stride": None if self.stride is None else list(self.stride),
            "include_incomplete": self.include_incomplete,
        }


class SlidingWindow(Tile):
    """Split a `GeoArray` into overlapping sliding-window tiles.

    Convenience subclass of :class:`Tile` that takes a scalar
    ``overlap`` (in pixels) and derives the stride. Equivalent to
    ``Tile(size=size, stride=(size[0] - overlap, size[1] - overlap))``.

    Args:
        size: Tile spatial shape ``(H, W)``.
        overlap: Overlap in pixels along both axes. Default ``0``.

    Examples:
        >>> import geoops as gz
        >>> # 256x256 tiles, 32-pixel overlap on every side.
        >>> tiles = gz.geom.SlidingWindow(size=(256, 256), overlap=32)(scene)
    """

    def __init__(self, *, size: tuple[int, int], overlap: int = 0) -> None:
        self.overlap = overlap
        super().__init__(
            size=size,
            stride=(size[0] - overlap, size[1] - overlap),
            include_incomplete=True,
        )

    def get_config(self) -> dict[str, Any]:
        return {"size": list(self.size), "overlap": self.overlap}


class Stitch(Operator):
    r"""Stitch georeferenced tiles back into one `GeoArray`.

    Blends a ``list[GeoArray]`` (typically the output of :class:`Tile`)
    onto a unioning north-up grid, masking out the
    ``fill_value`` sentinels that :class:`Tile` introduces
    along the bottom / right edges with ``boundless=True``.

    Supported blend modes:

    - ``"average"`` — unweighted mean of overlapping pixels.
    - ``"feather"`` — overlap-add with triangular edge weights, kernel from
      :func:`geoops.geom._src.array.feather_weights`.
    - ``"first"`` — first tile wins on overlap.
    - ``"max"`` — element-wise maximum across overlapping tiles.

    The mathematical model for ``"average"`` / ``"feather"`` is the
    standard overlap-add reconstruction:

    .. math::

        \hat{x}_{ij} \;=\; \frac{\sum_k w_k(i, j)\, m_k(i, j)\, x_k(i, j)}
                                {\sum_k w_k(i, j)\, m_k(i, j)}

    where ``m_k`` is the validity mask of tile ``k`` and ``w_k`` is the
    weight kernel (1 everywhere for ``"average"``, the feather kernel
    otherwise). Pixels with no valid contributor are filled with
    ``fill_value`` (default: the first tile's ``fill_value``).

    Unless ``target_shape`` is pinned, trailing bottom rows / right
    columns with no valid contributor (the sentinel padding
    :class:`Tile` adds to its edge tiles) are cropped off, so a
    ``Tile`` → ``Stitch`` round trip recovers the source extent. Pin
    ``target_shape`` to keep them.

    Geo-dependent: every tile must be a georeferenced ``GeoArray`` —
    the tile transforms place each tile on the output grid. Plain-array
    tiles raise ``TypeError``. Every tile must be north-up
    (``b == d == 0``, ``a > 0``, ``e < 0``) and share the first tile's
    pixel size; otherwise ``ValueError`` is raised.

    Args:
        blend: Blend mode (see above). Default ``"average"``.
        feather_width: Pixel ramp width for ``"feather"`` blending.
        target_shape: Optional ``(H, W)`` override for the output grid.
        target_transform: Optional :class:`affine.Affine` override for
            the output grid origin, or its first six coefficients
            ``[a, b, c, d, e, f]`` (the form ``get_config`` emits). Must
            be north-up with the tiles' pixel size.
        target_crs: Optional CRS override for the output. Defaults to
            the first tile's CRS.
        fill_value: Output fill value. ``None`` (default) inherits from the
            first tile.

    Examples:
        >>> import geoops as gz
        >>> # Round-trip a tiled inference pipeline.
        >>> tiles = gz.geom.Tile(size=(256, 256))(scene)
        >>> predictions = [model(tile) for tile in tiles]
        >>> stitched = gz.geom.Stitch(blend="feather", feather_width=16)(
        ...     predictions
        ... )
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # tiles joined onto one grid, overlaps blended
    coupling: ClassVar[Coupling] = Coupling(effects={"space": "join"})

    def __init__(
        self,
        *,
        blend: str = "average",
        feather_width: int = 16,
        target_shape: tuple[int, int] | None = None,
        target_transform: Affine | Sequence[float] | None = None,
        target_crs: str | None = None,
        fill_value: float | int | None = None,
    ) -> None:
        self.blend = blend
        self.feather_width = feather_width
        self.target_shape = as_tuple(target_shape)
        if target_transform is not None and not isinstance(target_transform, Affine):
            target_transform = Affine(*target_transform[:6])
        self.target_transform = target_transform
        self.target_crs = target_crs
        self.fill_value = fill_value

    def _apply(self, tiles: list[GeoArray]) -> GeoArray:
        _require_carrier_list(tiles, "Stitch", "tiles")
        if len(tiles) == 0:
            raise ValueError("Stitch requires at least one tile.")
        if self.blend not in {"average", "feather", "max", "first"}:
            raise ValueError("blend must be 'average', 'feather', 'max', or 'first'.")
        first = tiles[0]
        for index, tile in enumerate(tiles):
            require_geoarray(tile, "Stitch", arg=f"tile at index {index}")
            if not is_north_up(affine_of(tile)):
                raise ValueError(
                    f"Stitch only supports north-up, non-rotated GeoArrays; "
                    f"tile {index} has a rotated/sheared or flipped transform "
                    f"({tuple(np.asarray(tile.transform).tolist())})."
                )
            # ``target_slices`` places tiles by origin only and assumes one
            # pixel size, so a coarser/finer tile would be pasted at the
            # wrong scale.
            if not np.allclose(tile.res, first.res):
                raise ValueError(
                    f"Stitch requires every tile to share the first tile's "
                    f"resolution {tuple(first.res)}; tile {index} has "
                    f"{tuple(tile.res)}."
                )
        if self.target_transform is not None and not (
            is_north_up(self.target_transform)
            and np.allclose(
                (self.target_transform.a, -self.target_transform.e), first.res
            )
        ):
            raise ValueError(
                f"target_transform must be north-up with the tiles' resolution "
                f"{tuple(first.res)}; got {tuple(self.target_transform)[:6]}."
            )
        transform, shape = self._target_grid(tiles)
        fill = first.fill_value if self.fill_value is None else self.fill_value
        dtype = first.dtype if self.blend in {"first", "max"} else np.float32
        out_shape = first.shape[:-2] + shape
        if self.blend == "max":
            values = np.full(out_shape, fill, dtype=dtype)
            covered = np.zeros(shape, dtype=bool)
            self._stitch_max(tiles, transform, values, covered, fill)
        elif self.blend == "first":
            values = np.full(out_shape, fill, dtype=dtype)
            covered = np.zeros(shape, dtype=bool)
            self._stitch_first(tiles, transform, values, covered, fill)
        else:  # average / feather
            values = np.zeros(out_shape, dtype=dtype)
            weights = np.zeros(shape, dtype=np.float32)
            self._stitch_average(tiles, transform, values, weights, fill)
            covered = weights > 0
            normalize_overlap_add(values, weights, fill)
        if self.target_shape is None:
            # Drop the trailing rows / columns that only :class:`Tile`'s
            # sentinel padding reached, recovering the source extent.
            rows = np.flatnonzero(covered.any(axis=1))
            cols = np.flatnonzero(covered.any(axis=0))
            if rows.size and cols.size:
                values = values[..., : rows[-1] + 1, : cols[-1] + 1]
        return GeoArray(
            values,
            transform,
            self.target_crs or first.crs,
            fill_value=fill,
            # a carrier's attrs, carried: the 0.2 per-band keys stay as they are
            attrs=FrozenAttrs(_copied_attrs(first, values)),
            dims=DIMS[-values.ndim :],
        )

    def _target_grid(
        self,
        tiles: list[GeoArray],
    ) -> tuple[Affine, tuple[int, int]]:
        first = tiles[0]
        if self.target_transform is not None:
            transform = self.target_transform
        else:
            bounds = [tile.bounds for tile in tiles]
            minx = min(bound[0] for bound in bounds)
            maxy = max(bound[3] for bound in bounds)
            first_transform = affine_of(first)
            transform = Affine(
                first_transform.a, 0.0, minx, 0.0, first_transform.e, maxy
            )
        if self.target_shape is not None:
            return transform, self.target_shape
        bounds = [tile.bounds for tile in tiles]
        maxx = max(bound[2] for bound in bounds)
        miny = min(bound[1] for bound in bounds)
        height = round((transform.f - miny) / abs(transform.e))
        width = round((maxx - transform.c) / abs(transform.a))
        return transform, (height, width)

    def _stitch_average(
        self,
        tiles: list[GeoArray],
        transform: Affine,
        values: np.ndarray,
        weights: np.ndarray,
        fill: float | int | None,
    ) -> None:
        for tile in tiles:
            arr = np.asarray(tile)
            out_slices, tile_slices = target_slices(
                affine_of(tile), tile.shape[-2:], transform, weights.shape
            )
            mask_tile = valid_pixel_mask(arr, fill)
            kernel = (
                feather_weights(tile.shape[-2:], self.feather_width)
                if self.blend == "feather"
                else np.ones(tile.shape[-2:], dtype=np.float32)
            )
            overlap_add(
                values, weights, arr, out_slices, tile_slices, kernel, mask_tile
            )

    def _stitch_first(
        self,
        tiles: list[GeoArray],
        transform: Affine,
        values: np.ndarray,
        filled: np.ndarray,
        fill: float | int | None,
    ) -> None:
        for tile in tiles:
            arr = np.asarray(tile)
            out_slices, tile_slices = target_slices(
                affine_of(tile), tile.shape[-2:], transform, filled.shape
            )
            mask_tile = valid_pixel_mask(arr, fill)[tile_slices]
            mask = (~filled[out_slices]) & mask_tile
            values_window = values[..., out_slices[0], out_slices[1]]
            tile_window = arr[..., tile_slices[0], tile_slices[1]]
            values_window[..., mask] = tile_window[..., mask]
            filled[out_slices] |= mask

    def _stitch_max(
        self,
        tiles: list[GeoArray],
        transform: Affine,
        values: np.ndarray,
        filled: np.ndarray,
        fill: float | int | None,
    ) -> None:
        for tile in tiles:
            arr = np.asarray(tile)
            out_slices, tile_slices = target_slices(
                affine_of(tile), tile.shape[-2:], transform, filled.shape
            )
            mask_tile = valid_pixel_mask(arr, fill)[tile_slices]
            values_window = values[..., out_slices[0], out_slices[1]]
            tile_window = arr[..., tile_slices[0], tile_slices[1]]
            both = filled[out_slices] & mask_tile
            only_tile = (~filled[out_slices]) & mask_tile
            values_window[..., both] = np.maximum(
                values_window[..., both],
                tile_window[..., both],
            )
            values_window[..., only_tile] = tile_window[..., only_tile]
            filled[out_slices] |= mask_tile

    def get_config(self) -> dict[str, Any]:
        return {
            "blend": self.blend,
            "feather_width": self.feather_width,
            "target_shape": (
                None if self.target_shape is None else list(self.target_shape)
            ),
            "target_transform": (
                None
                if self.target_transform is None
                else list(self.target_transform)[:6]
            ),
            "target_crs": self.target_crs,
            "fill_value": self.fill_value,
        }


#: Mean Earth radius R₁ (km), IUGG / Moritz (2000), "Geodetic Reference
#: System 1980", J. Geodesy 74:128-133 (geophysix's ``SPHERE``).
_EARTH_MEAN_RADIUS_KM: float = SPHERE.semi_major / 1000.0

# MODIS: 10 / 20 / 40 detectors per scan at 1 km / 500 m / 250 m; 1354 /
# 2708 / 5416 frames over ±55°; Terra/Aqua nominal altitude 705 km.
# Barnes, Pagano & Salomonson (1998), IEEE TGRS 36(4):1088-1100;
# Wolfe et al. (2002), Remote Sens. Environ. 83:31-49; MCST MODIS Level 1B
# Product User's Guide.
_MODIS_DETECTORS: dict[int, int] = {1000: 10, 500: 20, 250: 40}
_MODIS_MAX_SCAN_ANGLE_DEG = 55.0
_MODIS_ALTITUDE_KM = 705.0

# VIIRS: 16 M-band / 32 I-band detectors per scan over ±56.28°, S-NPP /
# JPSS nominal altitude 824 km, three along-scan aggregation zones per
# half-scan (nadir → 31.72°: 3 native samples per pixel; → 44.86°: 2;
# → 56.28°: 1), i.e. 1776 + 736 + 640 native M-band samples giving
# 592 + 368 + 640 pixels (3200 per scan; I-band doubles every count, 6400).
# NOAA Technical Report NESDIS 142, "VIIRS Sensor Data Record (SDR) User's
# Guide" (Cao et al.), §2.1-2.2 and Fig. 3.
_VIIRS_DETECTORS: dict[str, int] = {"M": 16, "I": 32}
_VIIRS_MAX_SCAN_ANGLE_DEG = 56.28
_VIIRS_ALTITUDE_KM = 824.0
_VIIRS_M_ZONES: tuple[tuple[int, int], ...] = ((1776, 3), (736, 2), (640, 1))


class BowtieCorrection(Operator):
    """Remove whiskbroom bowtie overlap by resampling each scan along track.

    A whiskbroom scanner (MODIS, VIIRS) images ``N`` detector rows per
    mirror scan. The along-track footprint of a detector grows with scan
    angle θ, while the satellite advances by the same distance every scan,
    so consecutive scans overlap along track towards the swath edges: the
    same ground appears in the last rows of scan ``j`` and the first rows of
    scan ``j + 1`` (the "bowtie" effect). This operator removes that
    duplication, per column, from the scan geometry alone.

    **Geometry** (spherical Earth, radius ``R``; altitude ``h``; see
    `radiomax.geometry.scan_pixel_growth`)::

        β(θ) = arcsin(((R + h)/R)·sin θ) − θ          Earth central angle
        s(θ) = (R + h)·cos θ − √(R² − (R + h)²·sin² θ)  slant range
        g(θ) = s / (h·cos β)                          along-track growth

    ``g`` is the along-track size of a detector, measured in orbit angle
    (the coordinate in which every scan advances by the same amount),
    relative to nadir; ``g(0) = 1`` and the flat-Earth limit is
    ``1 / cos θ``. The column scan angles ``θ_c`` follow the constant
    mirror rate (see `radiomax.geometry.scan_angles`),
    including VIIRS along-scan aggregation when ``aggregation_zones`` is
    given.

    **De-overlap.** In units of one nadir detector, scans are contiguous
    at nadir (scan ``j`` spans rows ``j·N … j·N + N − 1``) and detector
    ``k`` of scan ``j`` lies at ``y = j·N + (N − 1)/2 + (k − (N − 1)/2)·g``.
    Output row ``r = j·N + m`` is the ground at ``y = r`` — a uniform
    along-track grid, identical to the input grid at nadir — sampled from
    the scan whose centre is nearest (scan ``j``) at fractional detector
    ``k₀ = (N − 1)/2 + (m − (N − 1)/2)/g`` (nearest or linear in ``k``).
    Each scan is therefore shrunk about its centre by ``1/g`` so the rows
    it shares with a neighbour are taken once, from the nearer scan. If
    that sample is nodata, the overlapping neighbour scan ``j ± 1`` is
    used instead when its footprint covers ``y = r``; otherwise the output
    is fill.

    **Output grid.** Same shape, transform and CRS as the input; only
    along-track values change. Columns are never moved (cross-track pixel
    growth is left for a swath-to-grid resampler: grid the corrected swath
    with :class:`~geoops.geom.coregister.SwathToGrid`) and the along-track
    extent is conserved.

    **Assumptions / limitations.** Spherical Earth, circular orbit at a
    constant altitude, no terrain; scans exactly contiguous at nadir;
    detectors equally spaced along track (first order in the detector
    angle, error ~ (N·IFOV)² ≈ 10⁻⁴ of a row); the along-track shift of a
    scan line caused by satellite motion and Earth rotation during a scan
    is common to all scans of a column and does not change the overlap, so
    it is ignored. Input rows must be whole scans (``H % N == 0``) with
    row 0 the first detector of a scan.

    **VIIRS.** On-board aggregation makes the columns non-uniform in angle;
    pass ``aggregation_zones`` (the ``viirs`` preset does). On-board
    *bowtie deletion* (1 row per scan edge in the 2-sample zone, 2 in the
    unaggregated zone, M-band; doubled for I-bands) delivers the duplicated
    rows as fill: they are nodata here, so the neighbouring scan's copy of
    that ground is used and no gap remains.

    Nodata: a pixel is invalid when any band is non-finite or equals the
    carrier's fill; invalid samples never contribute to an output pixel,
    and output pixels without a valid source hold the output's fill
    (``carried_fill``: the input's fill for ``"nearest"``; ``NaN`` for
    ``"linear"`` on integer input, which is promoted to float).
    ``(T, C, H, W)`` stacks are corrected frame by frame.

    Pixel-space resampling (driven entirely by the scan-geometry
    constructor arguments): both ``GeoArray`` and plain ``np.ndarray``
    inputs are supported and returned in kind.

    Args:
        detectors_per_scan: Detector rows per scan ``N``.
        max_scan_angle_deg: Scan-edge angle ``θ_max`` in degrees (outer edge
            of the outermost native sample); ``0`` is the identity.
        altitude_km: Orbit altitude ``h`` (km).
        earth_radius_km: Earth radius ``R`` (km); defaults to the mean
            radius 6371.0088 km.
        aggregation_zones: Optional along-scan aggregation table,
            ``(native_samples, factor)`` per zone from nadir outward for one
            half-scan (VIIRS); ``None`` means one column per native sample.
        method: ``"nearest"`` (dtype-preserving, safe for masks / QA) or
            ``"linear"`` interpolation between detectors.

    Examples:
        >>> import geoops as gz
        >>> debowtie = gz.geom.BowtieCorrection.modis()  # 1 km bands
        >>> viirs = gz.geom.BowtieCorrection.viirs(band="M", method="linear")
        >>> custom = gz.geom.BowtieCorrection(
        ...     detectors_per_scan=10, max_scan_angle_deg=55.0, altitude_km=705.0
        ... )
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # each scan resampled along track
    coupling: ClassVar[Coupling] = Coupling(couples={"space"}, reach=None)

    def __init__(
        self,
        *,
        detectors_per_scan: int,
        max_scan_angle_deg: float,
        altitude_km: float,
        earth_radius_km: float = _EARTH_MEAN_RADIUS_KM,
        aggregation_zones: Sequence[Sequence[int]] | None = None,
        method: str = "nearest",
    ) -> None:
        if detectors_per_scan < 1:
            raise ValueError("detectors_per_scan must be >= 1.")
        if altitude_km <= 0 or earth_radius_km <= 0:
            raise ValueError("altitude_km and earth_radius_km must be > 0.")
        horizon = np.rad2deg(
            np.arcsin(earth_radius_km / (earth_radius_km + altitude_km))
        )
        if not 0.0 <= max_scan_angle_deg < horizon:
            raise ValueError(
                f"max_scan_angle_deg must be in [0, {horizon:.2f}) — the horizon "
                f"seen from {altitude_km} km."
            )
        if method not in {"nearest", "linear"}:
            raise ValueError("method must be 'nearest' or 'linear'.")
        self.detectors_per_scan = int(detectors_per_scan)
        self.max_scan_angle_deg = max_scan_angle_deg
        self.altitude_km = altitude_km
        self.earth_radius_km = earth_radius_km
        self.aggregation_zones = (
            None
            if aggregation_zones is None
            else tuple(
                (int(native), int(factor)) for native, factor in aggregation_zones
            )
        )
        self.method = method

    @classmethod
    def modis(
        cls, resolution_m: int = 1000, *, method: str = "nearest"
    ) -> BowtieCorrection:
        """MODIS (Terra / Aqua) preset.

        10 / 20 / 40 detectors per scan at 1 km / 500 m / 250 m, ±55°,
        705 km (Barnes et al. 1998; Wolfe et al. 2002).

        Args:
            resolution_m: Band resolution: ``1000``, ``500`` or ``250``.
            method: ``"nearest"`` or ``"linear"``.

        Returns:
            The configured operator.

        Examples:
            >>> BowtieCorrection.modis().detectors_per_scan
            10
            >>> BowtieCorrection.modis(250).detectors_per_scan
            40
        """
        if resolution_m not in _MODIS_DETECTORS:
            raise ValueError(f"resolution_m must be one of {sorted(_MODIS_DETECTORS)}.")
        return cls(
            detectors_per_scan=_MODIS_DETECTORS[resolution_m],
            max_scan_angle_deg=_MODIS_MAX_SCAN_ANGLE_DEG,
            altitude_km=_MODIS_ALTITUDE_KM,
            method=method,
        )

    @classmethod
    def viirs(cls, band: str = "M", *, method: str = "nearest") -> BowtieCorrection:
        """VIIRS (S-NPP / JPSS) preset for aggregated SDR swaths.

        16 M-band (3200 columns) or 32 I-band (6400 columns) detectors per
        scan, ±56.28°, 824 km, with the three on-board aggregation zones
        (NOAA NESDIS 142, VIIRS SDR User's Guide). Bowtie-deleted rows are
        expected as fill and are refilled from the overlapping scan.

        Args:
            band: ``"M"`` (750 m) or ``"I"`` (375 m).
            method: ``"nearest"`` or ``"linear"``.

        Returns:
            The configured operator.

        Examples:
            >>> BowtieCorrection.viirs().detectors_per_scan
            16
            >>> BowtieCorrection.viirs("I").aggregation_zones[0]
            (3552, 3)
        """
        if band not in _VIIRS_DETECTORS:
            raise ValueError(f"band must be one of {sorted(_VIIRS_DETECTORS)}.")
        scale = 2 if band == "I" else 1
        return cls(
            detectors_per_scan=_VIIRS_DETECTORS[band],
            max_scan_angle_deg=_VIIRS_MAX_SCAN_ANGLE_DEG,
            altitude_km=_VIIRS_ALTITUDE_KM,
            aggregation_zones=tuple(
                (native * scale, factor) for native, factor in _VIIRS_M_ZONES
            ),
            method=method,
        )

    @over_frames
    def _apply(self, gt: GeoArray | np.ndarray) -> GeoArray | np.ndarray:
        require_ndim(gt, (2, 3), "BowtieCorrection")
        n = self.detectors_per_scan
        height, width = gt.shape[-2:]
        if height % n:
            raise ValueError(
                f"BowtieCorrection needs whole scans: {height} rows is not a "
                f"multiple of detectors_per_scan={n}."
            )
        theta = scan_angles(width, self.max_scan_angle_deg, self.aggregation_zones)
        _, growth, _ = scan_pixel_growth(
            theta, 1e3 * self.altitude_km, radius=1e3 * self.earth_radius_km
        )
        k0, k1, step = bowtie_detector_positions(growth, n)

        values = np.asarray(gt)
        if self.method == "linear":
            values = as_float(values)
        valid = valid_pixels(gt)
        rows = np.arange(height)
        scan = rows // n
        m = rows % n
        n_scans = height // n
        # Primary source: the scan whose nadir rows contain the output row.
        out, ok = self._sample_scan(values, valid, scan, k0[m], n)
        # Fallback: the overlapping neighbour scan, where the primary is nodata.
        neighbour = scan + step[m]
        in_granule = (neighbour >= 0) & (neighbour < n_scans)
        alt, alt_ok = self._sample_scan(
            values, valid, np.clip(neighbour, 0, n_scans - 1), k1[m], n
        )
        use_alt = ~ok & alt_ok & in_granule[:, None]
        out = np.where(use_alt, alt, out)
        filled = ok | use_alt
        fill = carried_fill(gt, out.dtype)
        return wrap_filled(gt, out, fill_value=fill, valid=filled)

    def _sample_scan(
        self,
        values: np.ndarray,
        valid: np.ndarray,
        scan: np.ndarray,
        k: np.ndarray,
        n: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample ``values`` at fractional detector ``k`` of scan ``scan``.

        Returns the ``(..., H, W)`` samples and the ``(H, W)`` mask of
        samples inside the scan footprint (``−½ ≤ k ≤ N − ½``) whose
        contributing input pixels are all valid.
        """
        cols = np.arange(k.shape[-1])[None, :]
        base = (scan * n)[:, None]
        inside = (k >= -0.5) & (k <= n - 0.5)
        kc = np.clip(k, 0.0, n - 1.0)
        if self.method == "nearest":
            row = base + np.rint(kc).astype(int)
            return values[..., row, cols], inside & valid[row, cols]
        # Linear in k: v = v[k₀] + w·(v[k₀ + 1] − v[k₀]), w = k − k₀ (exact when
        # the two detectors agree, so a cross-track ramp maps to itself).
        lo = np.minimum(np.floor(kc).astype(int), max(n - 2, 0))
        hi = np.minimum(lo + 1, n - 1)
        weight = (kc - lo).astype(values.dtype)
        row_lo, row_hi = base + lo, base + hi
        valid_lo, valid_hi = valid[row_lo, cols], valid[row_hi, cols]
        # Zero-weight neighbours may be nodata without spoiling the sample.
        ok = inside & (valid_lo | (weight == 1)) & (valid_hi | (weight == 0))
        v_lo = np.where(valid_lo, values[..., row_lo, cols], 0)
        v_hi = np.where(valid_hi, values[..., row_hi, cols], 0)
        return v_lo + weight * (v_hi - v_lo), ok


class AntimeridianSplit(Operator):
    """Split a geographic swath at a longitude wrap.

    Longitudes are read from ``gt.attrs["lons"]`` / ``gt.attrs["lon"]`` /
    ``gt.attrs["longitude"]`` when present -- one value per column (a 1-D
    tuple) or one per pixel (nested ``(H, W)`` tuples such as
    ``lons.tolist()``; attrs cannot hold a 2-D array) -- otherwise they are
    derived from the affine grid for geographic CRSs. If no jump larger
    than ``tolerance_deg`` is found, the output is a single-item list
    containing the input unchanged.

    Each part carries its normalised longitudes (in ``[-180, 180)``) under
    ``attrs["lons"]``, in the form they were read: per column when the
    input gave one value per column (or the grid-derived longitudes are
    constant along rows), else per pixel as nested tuples.

    Geo-dependent: requires a georeferenced ``GeoArray`` input (attrs /
    geographic grid); plain arrays raise ``TypeError``.

    Args:
        crs: Geographic CRS used to interpret longitudes.
        tolerance_deg: Absolute longitude jump threshold in degrees.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # one carrier per side of the longitude wrap
    coupling: ClassVar[Coupling] = Coupling(effects={"space": "split"}, kind="fan-out")

    def __init__(self, *, crs: str = "EPSG:4326", tolerance_deg: float = 90.0) -> None:
        self.crs = crs
        self._parsed_crs = CRS.from_user_input(crs)
        self.tolerance_deg = tolerance_deg

    def _apply(self, gt: GeoArray) -> list[GeoArray]:
        require_geoarray(gt, "AntimeridianSplit")
        lons = _longitude_grid(gt, self._parsed_crs)
        if lons is None:
            raise ValueError(
                "AntimeridianSplit requires geographic longitudes in attrs['lons'] "
                "or an affine geographic grid."
            )
        diffs = np.abs(np.diff(lons, axis=1))
        if diffs.size == 0 or np.nanmax(diffs) <= self.tolerance_deg:
            return [gt]
        # Reject swaths with more than one longitude discontinuity (e.g. polar
        # passes that wrap twice). The single-split heuristic below cannot
        # represent multi-jump cases correctly.
        per_col_max = np.nanmax(diffs, axis=0)
        n_jumps = int(np.sum(per_col_max > self.tolerance_deg))
        if n_jumps > 1:
            raise ValueError(
                f"AntimeridianSplit found {n_jumps} longitude jumps above "
                f"tolerance_deg={self.tolerance_deg}; only single-discontinuity "
                "swaths are supported."
            )
        # The diff at column i is the jump between i and i + 1.
        split_col = int(np.nanargmax(per_col_max)) + 1
        per_column = _per_column(gt, lons)
        left = _with_sliced_longitudes(
            gt[..., :, :split_col], lons[:, :split_col], per_column
        )
        right = _with_sliced_longitudes(
            gt[..., :, split_col:], lons[:, split_col:], per_column
        )
        left_mean = float(np.nanmean(_normalise_longitudes(lons[:, :split_col])))
        right_mean = float(np.nanmean(_normalise_longitudes(lons[:, split_col:])))
        return [left, right] if left_mean < right_mean else [right, left]


class GeostationaryParallaxCorrect(Operator):
    """Shift pixels from apparent geostationary view position to nadir.

    For each output ground pixel, the operator finds where an elevated target
    would appear to a geostationary satellite, on the ellipsoid
    (`radiomax.geometry.apparent_position`), and samples the input there,
    treating each input value as located at its pixel centre.
    ``target_height_m=0`` is an exact identity. Pixels without an apparent
    position (the target is above the limb or behind it) are filled with
    ``gt.fill_value`` (``0`` when it is ``None``).

    Geo-dependent: requires a georeferenced ``GeoArray`` input on an
    EPSG:4326 grid; plain arrays raise ``TypeError``.

    Args:
        satellite_lon_deg: Sub-satellite longitude.
        satellite_height_m: Satellite height above the equator.
        target_height_m: Scalar height, same-grid array, or same-grid GeoArray.
        earth_radius_m: Radius of a spherical Earth; ``None`` (the default)
            is the WGS84 ellipsoid, which the grid's latitudes refer to.
        method: ``"nearest"`` or ``"bilinear"``.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # pixels moved by a height-dependent shift, resampled
    coupling: ClassVar[Coupling] = Coupling(couples={"space"}, reach=None)

    forbid_in_yaml: ClassVar[bool] = True

    def __init__(
        self,
        *,
        satellite_lon_deg: float,
        satellite_height_m: float = 35_786_023.0,
        target_height_m: float | np.ndarray | GeoArray = 0.0,
        earth_radius_m: float | None = None,
        method: str = "bilinear",
    ) -> None:
        self.satellite_lon_deg = satellite_lon_deg
        self.satellite_height_m = satellite_height_m
        self.target_height_m = target_height_m
        self.earth_radius_m = earth_radius_m
        self.method = method

    def _apply(self, gt: GeoArray) -> GeoArray:
        require_geoarray(gt, "GeostationaryParallaxCorrect")
        if self.method not in {"nearest", "bilinear"}:
            raise ValueError("method must be 'nearest' or 'bilinear'.")
        reject_geotensor(
            self.target_height_m, "GeostationaryParallaxCorrect (target_height_m)"
        )
        heights = _height_array(self.target_height_m, gt.shape[-2:])
        if np.all(heights == 0):
            return gt
        lons_lats = _lonlat_centres(gt)
        if lons_lats is None:
            raise ValueError("GeostationaryParallaxCorrect requires EPSG:4326 grids.")
        lons, lats = lons_lats
        earth = WGS84 if self.earth_radius_m is None else sphere(self.earth_radius_m)
        satellite = geodetic_to_ecef(
            self.satellite_lon_deg, 0.0, self.satellite_height_m, earth=earth
        )
        apparent_lon, apparent_lat, visible = apparent_position(
            lons, lats, heights, *satellite, earth=earth
        )
        inv = ~affine_of(gt)
        # a hidden pixel has no position; its own is as good, being filled below
        src_cols, src_rows = inv * (
            np.where(visible, apparent_lon, lons),
            np.where(visible, apparent_lat, lats),
        )
        # ``~transform`` yields continuous pixel coordinates in which pixel
        # ``(r, c)`` is centred at ``(r + 0.5, c + 0.5)``; the samplers index
        # ``arr[r]`` at coordinate ``r``, so shift to centre-indexed space.
        sampled = _sample_array(
            np.asarray(gt),
            np.asarray(src_rows) - 0.5,
            np.asarray(src_cols) - 0.5,
            method=self.method,
            fill=gt.fill_value,
        )
        if not np.all(visible):
            sampled = _apply_invalid_fill(sampled, visible, gt.fill_value)
        return wrap_like(gt, sampled)

    def get_config(self) -> dict[str, Any]:
        target: float | str
        if np.isscalar(self.target_height_m):
            target = float(self.target_height_m)
        else:
            target = f"<{type(self.target_height_m).__name__}>"
        return {
            "satellite_lon_deg": self.satellite_lon_deg,
            "satellite_height_m": self.satellite_height_m,
            "target_height_m": target,
            "earth_radius_m": self.earth_radius_m,
            "method": self.method,
        }


class SegmentStitch(Operator):
    """Assemble indexed sensor segments into one contiguous ``GeoArray``.

    Segment order is read from each input's
    ``attrs["__geotoolz_segment_meta__"]`` mapping (a nested dict, frozen
    by the carrier) with ``segment_index`` and ``n_segments`` keys. Both zero-based
    (``0..n_segments-1``) and one-based (``1..n_segments``) indexing are
    accepted. One-based indexing is selected only when an index equal to
    ``n_segments`` is present; ambiguous missing-edge cases default to
    zero-based. Missing segments are filled with ``fill_value``.

    Geo-dependent: every segment must be a georeferenced ``GeoArray``
    (attrs metadata + transform bookkeeping); plain arrays raise
    ``TypeError``.

    Args:
        direction: Stitching direction: ``"scan"`` / ``"y"`` for
            along-track, or ``"sample"`` / ``"x"`` for cross-track.
        fill_value: Value used for missing segments. ``None`` (default) means
            ``NaN``; a ``NaN`` argument is stored as ``None`` so the config
            stays strict JSON.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # segments joined into one carrier
    coupling: ClassVar[Coupling] = Coupling(effects={"space": "join"})

    def __init__(
        self, *, direction: str = "scan", fill_value: float | None = None
    ) -> None:
        self.direction = direction
        self.fill_value = (
            None if fill_value is None or np.isnan(fill_value) else fill_value
        )

    def _apply(self, segments: list[GeoArray]) -> GeoArray:
        _require_carrier_list(segments, "SegmentStitch", "segments")
        if len(segments) == 0:
            raise ValueError("SegmentStitch requires at least one segment.")
        for segment in segments:
            require_geoarray(segment, "SegmentStitch")
        axis_num = _segment_axis(self.direction)
        metas = [_segment_meta(segment) for segment in segments]
        n_segments = metas[0][1]
        if any(n != n_segments for _, n in metas):
            raise ValueError("All segments must declare the same n_segments.")
        index_offset = 1 if max(index for index, _ in metas) == n_segments else 0
        by_index: dict[int, GeoArray] = {}
        for (index, _), segment in zip(metas, segments, strict=True):
            normalised = index - index_offset
            if normalised in by_index:
                raise ValueError(
                    f"Duplicate segment_index {index} after index_offset "
                    f"normalisation; each segment must declare a unique index."
                )
            by_index[normalised] = segment
        if any(index < 0 or index >= n_segments for index in by_index):
            raise ValueError("segment_index is outside the declared n_segments range.")
        first_index = min(by_index)
        first = by_index[first_index]
        for segment in segments:
            _validate_segment_compatible(first, segment, axis_num)
        # Choose a fill that is representable in the segment dtype: integer
        # tensors cannot hold NaN, so fall back to the first segment's own
        # fill (or zero) when the requested fill is non-finite.
        fill = np.nan if self.fill_value is None else self.fill_value
        segment_fill = _coerce_segment_fill(fill, first)
        pieces: list[np.ndarray] = []
        segment_shape = first.shape
        for index in range(n_segments):
            if index in by_index:
                pieces.append(np.asarray(by_index[index]))
            else:
                pieces.append(np.full(segment_shape, segment_fill, dtype=first.dtype))
        values = np.concatenate(pieces, axis=axis_num)
        row_before = first_index * segment_shape[-2] if axis_num == -2 else 0
        col_before = first_index * segment_shape[-1] if axis_num == -1 else 0
        transform = affine_of(first) * Affine.translation(-col_before, -row_before)
        out = wrap_like(first, values, transform=transform, fill_value=segment_fill)
        return out.with_attrs(
            **{
                _SEGMENT_META: {
                    "segment_index": 0,
                    "n_segments": 1,
                    "source_n_segments": n_segments,
                }
            }
        )


class Mosaic(Operator):
    r"""Mosaic multiple `GeoArray`s onto a single grid.

    For ``method="first"`` this is a thin wrapper around
    :func:`georeader.mosaic.spatial_mosaic`: rasters are processed in
    order and the first valid pixel wins. For all other methods the
    *frame* is the union of the input bounds on the first raster's pixel
    grid (its CRS / dtype), every input is reprojected onto that frame
    (its fill sentinel becoming NaN) and the per-pixel reduction is
    applied:

    .. math::

        \hat{x}_{ij} \;=\; \mathrm{agg}\!\left(
            \{ x^{(k)}_{ij} \;|\; x^{(k)}_{ij} \neq \text{fill} \}
        \right)

    with ``agg`` chosen from ``mean``, ``median``, ``max``, ``min``.
    Pixels no input covers get the first raster's ``fill_value``;
    when that is ``None`` they get NaN (float dtypes) or ``0`` (integer
    dtypes), and ``"first"`` also takes this stacked path because
    ``spatial_mosaic`` cannot pad fill-less inputs.

    Geo-dependent: every input must be a georeferenced ``GeoArray``
    (transform + CRS drive the mosaic frame); plain arrays raise
    ``TypeError``.

    Args:
        method: ``"first"`` (default), ``"mean"`` / ``"average"``,
            ``"median"``, ``"max"``, ``"min"``.
        resampling: Resampling mode used for reprojection onto the
            mosaic frame.

    Examples:
        >>> import geoops as gz
        >>> # Median-composite a stack of overlapping S2 scenes.
        >>> composite = gz.geom.Mosaic(method="median")(s2_scene_list)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # several rasters resampled onto one grid; the first valid value wins
    coupling: ClassVar[Coupling] = Coupling(
        couples={"space", "time"},
        effects={"space": "regrid", "time": "reduce"},
        reach=None,
    )

    _REDUCERS: ClassVar[dict[str, Any]] = {
        "first": _nan_first,
        "mean": np.nanmean,
        "average": np.nanmean,
        "median": np.nanmedian,
        "max": np.nanmax,
        "min": np.nanmin,
    }

    def __init__(self, *, method: str = "first", resampling: str = "bilinear") -> None:
        self.method = method
        self.resampling = resampling

    def _apply(self, gts: list[GeoArray]) -> GeoArray:
        mosaic = optional_name(
            "georeader",
            "mosaic",
            "sensors",
            feature="geoops.geom.Mosaic",
        )
        _require_carrier_list(gts, "Mosaic", "rasters")
        for gt in gts:
            require_geoarray(gt, "Mosaic")
        if self.method not in self._REDUCERS:
            raise ValueError(
                "method must be 'first', 'mean', 'median', 'max', or 'min'."
            )
        first = gts[0]
        transform, window = _mosaic_frame(gts)
        shape = (int(window.height), int(window.width))
        # ``spatial_mosaic`` cannot pad inputs that carry no fill value, and
        # it places a tile that is a fraction of a pixel off the frame's
        # grid one pixel out (see `reproject_onto`), so ``"first"`` over
        # such inputs goes through the stacked path below.
        if (
            self.method == "first"
            and all(gt.fill_value is not None for gt in gts)
            and not any(
                is_off_grid(gt, first.crs, transform, "geoops.geom.Mosaic")
                for gt in gts
            )
        ):
            return adopt_attrs(
                first,
                mosaic.spatial_mosaic(
                    [to_engine(gt) for gt in gts],
                    resampling=resolve_resampling(self.resampling),
                ),
            )
        arrays = [
            np.asarray(
                reproject_onto(
                    _nan_masked(gt),
                    dst_crs=first.crs,
                    dst_transform=transform,
                    shape=shape,
                    resampling=resolve_resampling(self.resampling),
                    dst_nodata=np.nan,
                    feature="geoops.geom.Mosaic",
                )
            )
            for gt in gts
        ]
        stack = np.stack(arrays, axis=0)
        # Pixels no input covers are all-NaN slices; numpy warns about
        # them, but they are expected here and refilled below.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            values = self._REDUCERS[self.method](stack, axis=0)
        fill = first.fill_value
        if fill is None:
            fill = np.nan if np.issubdtype(first.dtype, np.floating) else 0
        return wrap_like(
            first,
            _cast_like_gdal(values, first.dtype, fill),
            transform=transform,
            fill_value=fill,
        )


class Georeference(Operator):
    """Georeference swath data using a GLT (geolocation lookup table) `GeoArray`.

    Thin wrapper around :func:`georeader.griddata.georreference` (note
    the upstream spelling), called through the engine boundary. The GLT (Geolocation Lookup Table) maps
    output-grid pixels to source-sensor pixels for fast, exact
    orthorectification with no resampling artifacts.

    The input is sensor-space swath data, so plain ``np.ndarray`` input
    is accepted alongside ``GeoArray``; the output is always a
    georeferenced ``GeoArray`` whose geometry comes from the GLT.

    Args:
        glt: GLT `GeoArray` of shape ``(2, H_out, W_out)``. ``glt[0]``
            holds source columns; ``glt[1]`` holds source rows.
        valid_glt: Optional boolean mask of valid GLT pixels.

    Note:
        Carries a concrete `GeoArray` and (optionally) a numpy array
        reference, so flagged ``forbid_in_yaml = True``.

    Examples:
        >>> import geoops as gz
        >>> # Orthorectify a hyperspectral scene predicted in sensor space.
        >>> ortho = gz.geom.Georeference(glt=glt)(prediction_swath)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # a lookup table moves each sensor pixel onto the map grid
    coupling: ClassVar[Coupling] = Coupling(effects={"space": "regrid"})

    forbid_in_yaml: ClassVar[bool] = True

    def __init__(self, *, glt: GeoArray, valid_glt: np.ndarray | None = None) -> None:
        self.glt = glt
        self.valid_glt = valid_glt

    def _apply(self, gt: GeoArray | np.ndarray) -> GeoArray:
        griddata = optional_name(
            "georeader",
            "griddata",
            "sensors",
            feature="geoops.geom.Georeference",
        )
        reject_geotensor(gt, "Georeference")
        reject_georeader(self.glt, "Georeference (glt)")
        reject_geotensor(self.valid_glt, "Georeference (valid_glt)")
        fill = gt.fill_value if isinstance(gt, GeoArray) else None
        return from_engine(
            griddata.georreference(
                to_engine(self.glt),
                np.asarray(gt),
                valid_glt=self.valid_glt,
                fill_value_default=fill,
            )
        )

    def get_config(self) -> dict[str, Any]:
        return {"glt": repr(self.glt), "valid_glt": None}


class Rasterize(Operator):
    """Rasterize geometries onto the input `GeoArray`'s grid.

    Burns ``geometries`` into a fresh array aligned with the input's
    CRS and transform. Accepts either:

    - a ``list`` of shapely geometries (each gets value ``1``); or
    - a :class:`geopandas.GeoDataFrame` (the ``column`` argument
      selects which attribute supplies the burn-in value; without one
      every geometry burns ``1``, as for a list).

    Delegates to :func:`georeader.rasterize.rasterize_geopandas_like`
    or :func:`georeader.rasterize.rasterize_geometry_like`.

    Geo-dependent: requires a georeferenced ``GeoArray`` input (its
    transform + CRS define the burn grid); plain arrays raise
    ``TypeError``.

    The output is one ``(H, W)`` raster whatever the input's rank: every
    band and every frame of a ``(T, C, H, W)`` stack share the grid, so
    one burn serves them all. Its ``fill_value`` is ``fill_value``
    in the output dtype (``0`` for the default ``uint8`` burn), and
    pixels that are nodata in the input (in any band or frame) hold it.

    Note:
        Carries Python-level geometry objects (shapely / geopandas),
        so flagged ``forbid_in_yaml = True``.

    Args:
        geometries: Shapely geometries or a `GeoDataFrame`.
        column: For `GeoDataFrame` inputs, the column with burn-in
            values. ``None`` means "burn ``1``".
        all_touched: Whether to mark every pixel the geometry touches
            (vs. only those whose centre is inside).
        fill_value: Background value. Default ``0``. Without a
            ``column`` the output is ``uint8`` when ``fill_value`` is an
            integer in ``[0, 255]`` and ``float32`` otherwise (e.g.
            ``np.nan``).

    Examples:
        >>> import geoops as gz
        >>> from shapely.geometry import box
        >>> aoi_mask = gz.geom.Rasterize(geometries=[box(*aoi_bounds)])(scene)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # depends only on the grid and the geometries
    coupling: ClassVar[Coupling] = Coupling(reads_values=False)

    forbid_in_yaml: ClassVar[bool] = True

    def __init__(
        self,
        *,
        geometries: list[BaseGeometry] | gpd.GeoDataFrame,
        column: str | None = None,
        all_touched: bool = False,
        fill_value: float = 0.0,
    ) -> None:
        self.geometries = geometries
        self.column = column
        self.all_touched = all_touched
        self.fill_value = fill_value

    def compute_output_signature(self, input_signature: Any) -> Any:
        """A map of the grid; the burned values decide the dtype."""
        return spatial(with_dtype(input_signature, None))

    def _apply(self, gt: GeoArray) -> GeoArray:
        require_geoarray(gt, "Rasterize")
        return _burn_onto(
            self.geometries,
            gt,
            column=self.column,
            fill=self.fill_value,
            all_touched=self.all_touched,
            nodata_from=(gt,),
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "geometries": f"<{type(self.geometries).__name__} n={len(self.geometries)}>",
            "column": self.column,
            "all_touched": self.all_touched,
            "fill_value": self.fill_value,
        }


class RasterizeLike(Operator):
    """Rasterize geometries onto a stored reference grid.

    Same as :class:`Rasterize` but the reference grid is pinned at
    construction (``like``) rather than supplied per call. The
    operator takes *no* positional input (it is a producer) -- useful as
    the head of a `Sequential` pipeline that consumes the burned mask --
    or a `GeoArray` on ``like``'s grid (``ValueError`` otherwise), whose
    nodata pixels then hold the fill as in :class:`Rasterize` (``like``
    only supplies the grid). The output is one ``(H, W)`` raster whatever
    the input's rank.

    Note:
        Flagged ``forbid_in_yaml = True``.

    Args:
        like: Reference `GeoArray` whose CRS + transform + shape define
            the output grid.
        geometries: Shapely geometries or a `GeoDataFrame`.
        column: Attribute column for the burn-in value, or ``None``.
        all_touched: As in :class:`Rasterize`.
        fill_value: Background value.

    Examples:
        >>> import geoops as gz
        >>> burner = gz.geom.RasterizeLike(
        ...     like=ref_scene, geometries=polygons_gdf, column="class_id"
        ... )
        >>> labels = burner()
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # depends only on the grid and the geometries
    coupling: ClassVar[Coupling] = Coupling(reads_values=False)

    forbid_in_yaml: ClassVar[bool] = True

    def __init__(
        self,
        *,
        like: GeoArray,
        geometries: gpd.GeoDataFrame,
        column: str | None = None,
        all_touched: bool = False,
        fill_value: float = 0.0,
    ) -> None:
        self.like = like
        self.geometries = geometries
        self.column = column
        self.all_touched = all_touched
        self.fill_value = fill_value

    def compute_output_signature(self, input_signature: Any) -> Any:
        """A map on ``like``'s grid; the burned values decide the dtype."""
        grid = self.like
        base = spatial(with_dtype(input_signature, None))
        if base is None:
            dims = (("y", grid.height), ("x", grid.width))
            return Signature(dims=dims, carrier=type(grid).__name__)
        return regrid(base, grid.height, grid.width, crs=grid.crs, res=grid.res)

    def _apply(self, gt: GeoArray | None = None) -> GeoArray:
        reject_georeader(self.like, "RasterizeLike (like)")
        if gt is not None:
            reject_geotensor(gt, "RasterizeLike")
        if gt is not None and not grid_matches(gt, self.like):
            raise ValueError(
                "RasterizeLike: the input is not on `like`'s grid (spatial "
                "shape, transform, CRS); call it with no input, or use "
                "Rasterize to burn onto the input's own grid."
            )
        return _burn_onto(
            self.geometries,
            self.like,
            column=self.column,
            fill=self.fill_value,
            all_touched=self.all_touched,
            nodata_from=() if gt is None else (gt,),
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "like": repr(self.like),
            "geometries": f"<{type(self.geometries).__name__} n={len(self.geometries)}>",
            "column": self.column,
            "all_touched": self.all_touched,
            "fill_value": self.fill_value,
        }


class Vectorize(Operator):
    """Vectorize non-zero regions of a mask `GeoArray` into polygons.

    Wraps :func:`georeader.vectorize.get_polygons`. The carrier's
    transform is used to express polygons in geographic coordinates.
    Polygons with area below ``min_area_px`` (in square pixels of the
    mask) are dropped.

    Geo-dependent: requires a georeferenced ``GeoArray`` input (the
    transform maps pixels to polygon coordinates); plain arrays raise
    ``TypeError``. The mask must be single-band, ``(H, W)`` or
    ``(1, H, W)``; other shapes raise ``ValueError``.

    Args:
        min_area_px: Minimum polygon area in square *pixels*. Default
            ``25.5`` (~5×5 px), matching the georeader default.
        simplify_tolerance: Optional post-hoc :meth:`shapely.simplify`
            tolerance (in CRS units). ``None`` (default) leaves the
            staircase pixel boundaries intact.

    Examples:
        >>> import geoops as gz
        >>> polys = gz.geom.Vectorize(min_area_px=100.0)(water_mask)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # polygons from connected regions
    coupling: ClassVar[Coupling] = Coupling(
        couples={"space"}, reach=None, kind="conversion"
    )

    _terminal: ClassVar[bool] = True

    def __init__(
        self,
        *,
        min_area_px: float = 25.5,
        simplify_tolerance: float | None = None,
    ) -> None:
        self.min_area_px = min_area_px
        self.simplify_tolerance = simplify_tolerance

    def _apply(self, gt: GeoArray) -> list[BaseGeometry]:
        vectorize = optional_name(
            "georeader",
            "vectorize",
            "sensors",
            feature="geoops.geom.Vectorize",
        )
        require_geoarray(gt, "Vectorize")
        # ``get_polygons`` asserts a 2-D mask; squeeze the canonical
        # ``(1, H, W)`` band axis and pass the transform explicitly.
        mask = single_band(np.asarray(gt), name="Vectorize")
        polygons = vectorize.get_polygons(
            mask, min_area=self.min_area_px, tolerance=0.0, transform=affine_of(gt)
        )
        if self.simplify_tolerance is None:
            return polygons
        return [polygon.simplify(self.simplify_tolerance) for polygon in polygons]


def _rasterize_like(
    geometries: list[BaseGeometry] | gpd.GeoDataFrame,
    like: GeoArray,
    *,
    column: str | None,
    fill: float,
    all_touched: bool,
) -> GeoArray:
    """Dispatch onto the right `georeader.rasterize` API for the inputs.

    Picks :func:`rasterize_geopandas_like` for `GeoDataFrame` inputs
    (synthesising a unit-value column when none is provided) and falls
    back to :func:`rasterize_geometry_like` over the union of shapely
    geometries otherwise.
    """
    # A unit burn is ``uint8``, which cannot hold a NaN / negative /
    # fractional / >255 background; widen to ``float32`` for those.
    rasterize = optional_name(
        "georeader",
        "rasterize",
        "sensors",
        feature="geoops.geom",
    )
    unary_union = optional_name(
        "shapely.ops",
        "unary_union",
        "vector",
        feature="geoops.geom",
    )
    fill_value = float(fill)
    fits_uint8 = fill_value.is_integer() and 0 <= fill_value <= 255
    unit_dtype = np.uint8 if fits_uint8 else np.float32
    if hasattr(geometries, "geometry"):
        dataframe = geometries
        column_name = column or "__geotoolz_value__"
        if column is None:
            dataframe = geometries.assign(
                **{column_name: np.ones(len(geometries), dtype=unit_dtype)}
            )
        return from_engine(
            rasterize.rasterize_geopandas_like(
                dataframe,
                to_engine(like),
                column=column_name,
                fill=fill,
                all_touched=all_touched,
            )
        )
    return from_engine(
        rasterize.rasterize_geometry_like(
            unary_union(geometries),
            to_engine(like),
            value=1,
            dtype=unit_dtype,
            fill=fill,
            all_touched=all_touched,
        )
    )


def _burn_onto(
    geometries: list[BaseGeometry] | gpd.GeoDataFrame,
    like: GeoArray,
    *,
    column: str | None,
    fill: float,
    all_touched: bool,
    nodata_from: Sequence[Any],
) -> GeoArray:
    """Burn ``geometries`` onto ``like``'s grid with a dtype-true background fill.

    The background ``fill`` doubles as the output's nodata, declared in the
    burn raster's dtype (``0``, not ``0.0``, for a ``uint8`` raster), and
    every pixel that is nodata in any of ``nodata_from`` (in any band or
    frame) holds it too: a burn over a scene says nothing where the scene
    has no data.
    """
    burned = _rasterize_like(
        geometries, like, column=column, fill=fill, all_touched=all_touched
    )
    values = np.asarray(burned)
    fill_value: float | int = float(fill)
    if not np.issubdtype(values.dtype, np.inexact) and float(fill).is_integer():
        fill_value = int(fill)
    valid = np.ones(values.shape[-2:], dtype=bool)
    for carrier in nodata_from:
        valid &= valid_pixels(carrier)
    return wrap_filled(burned, values, fill_value=fill_value, valid=valid)


def _sample_array(
    arr: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    method: str,
    fill: float | int | None,
) -> np.ndarray:
    if method == "nearest":
        return _sample_nearest(arr, rows, cols, fill)
    return _sample_bilinear(arr, rows, cols, fill)


def _sample_nearest(
    arr: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    fill: float | int | None,
) -> np.ndarray:
    height, width = arr.shape[-2:]
    row_idx = np.rint(rows).astype(int)
    col_idx = np.rint(cols).astype(int)
    valid = (row_idx >= 0) & (row_idx < height) & (col_idx >= 0) & (col_idx < width)
    safe_rows = np.clip(row_idx, 0, height - 1)
    safe_cols = np.clip(col_idx, 0, width - 1)
    sampled = arr[..., safe_rows, safe_cols]
    return _apply_invalid_fill(sampled, valid, fill)


def _sample_bilinear(
    arr: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    fill: float | int | None,
) -> np.ndarray:
    height, width = arr.shape[-2:]
    # ``rows`` / ``cols`` are centre-indexed: ``arr[r]`` sits at coordinate
    # ``r`` and pixel ``r`` covers ``[r - 0.5, r + 0.5]``. A sample is valid
    # whenever it lies inside that raster footprint; in the outer half-pixel
    # ring (between the edge centres and the footprint boundary) the
    # coordinate is clamped to the edge centre, returning the edge value.
    valid = (
        (rows >= -0.5) & (rows <= height - 0.5) & (cols >= -0.5) & (cols <= width - 0.5)
    )
    rows = np.clip(rows, 0, height - 1)
    cols = np.clip(cols, 0, width - 1)
    row0 = np.floor(rows).astype(int)
    col0 = np.floor(cols).astype(int)
    row1 = row0 + 1
    col1 = col0 + 1
    # Clamping the upper neighbour below keeps the bilinear formula well
    # defined at the trailing edge — its weight is zero there, so the edge
    # value is returned exactly.
    safe_row0 = np.clip(row0, 0, height - 1)
    safe_row1 = np.clip(row1, 0, height - 1)
    safe_col0 = np.clip(col0, 0, width - 1)
    safe_col1 = np.clip(col1, 0, width - 1)
    row_weight = (
        (rows - row0).astype(arr.dtype, copy=False)
        if np.issubdtype(arr.dtype, np.floating)
        else rows - row0
    )
    col_weight = (
        (cols - col0).astype(arr.dtype, copy=False)
        if np.issubdtype(arr.dtype, np.floating)
        else cols - col0
    )
    one = arr.dtype.type(1) if np.issubdtype(arr.dtype, np.floating) else 1.0
    top_left = arr[..., safe_row0, safe_col0]
    top_right = arr[..., safe_row0, safe_col1]
    bottom_left = arr[..., safe_row1, safe_col0]
    bottom_right = arr[..., safe_row1, safe_col1]
    sampled = (
        top_left * (one - row_weight) * (one - col_weight)
        + top_right * (one - row_weight) * col_weight
        + bottom_left * row_weight * (one - col_weight)
        + bottom_right * row_weight * col_weight
    )
    if np.issubdtype(arr.dtype, np.floating) and sampled.dtype != arr.dtype:
        sampled = sampled.astype(arr.dtype, copy=False)
    return _apply_invalid_fill(sampled, valid, fill)


def _apply_invalid_fill(
    sampled: np.ndarray,
    valid: np.ndarray,
    fill: float | int | None,
) -> np.ndarray:
    """Fill samples that fall outside the input grid.

    ``GeoArray.fill_value`` can be ``None``; in that case this
    internal resampler uses ``0`` for invalid samples.
    """
    if valid.all():
        return sampled
    fill_value = 0 if fill is None else fill
    # ``valid`` is a 2D (H, W) mask; ``sampled`` may have leading band
    # dimensions. ``np.where`` broadcasts the mask across them, while
    # boolean indexing with a 2D mask collapses those trailing axes.
    return np.where(valid, sampled, np.asarray(fill_value, dtype=sampled.dtype))


def _longitude_grid(gt: GeoArray, expected_crs: str | CRS) -> np.ndarray | None:
    attrs = gt.attrs
    spatial_shape = gt.shape[-2:]
    for key in _LON_KEYS:
        if key in attrs:
            lons = np.asarray(attrs[key], dtype=np.float64)
            if lons.ndim == 1:
                if lons.shape[0] != spatial_shape[1]:
                    raise ValueError(
                        f"attrs['{key}'] has length {lons.shape[0]} but the "
                        f"GeoArray has width {spatial_shape[1]}."
                    )
                return np.broadcast_to(lons[None, :], spatial_shape)
            if lons.shape != spatial_shape:
                raise ValueError(
                    f"attrs['{key}'] has shape {lons.shape} but the GeoArray "
                    f"spatial shape is {spatial_shape}."
                )
            return lons
    parsed_expected = (
        expected_crs
        if isinstance(expected_crs, CRS)
        else CRS.from_user_input(expected_crs)
    )
    if CRS.from_user_input(gt.crs) != parsed_expected:
        return None
    centres = _lonlat_centres(gt)
    if centres is None:
        return None
    return centres[0]


def _lonlat_centres(gt: GeoArray) -> tuple[np.ndarray, np.ndarray] | None:
    if CRS.from_user_input(gt.crs) != CRS.from_epsg(4326):
        return None
    height, width = gt.shape[-2:]
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    return pixel_xy(gt, rows, cols)


def _normalise_longitudes(lons: np.ndarray) -> np.ndarray:
    return ((lons + 180.0) % 360.0) - 180.0


def _per_column(gt: GeoArray, lons: np.ndarray) -> bool:
    """Whether a part's ``attrs["lons"]`` is written per column (1-D).

    Per column when the input's longitudes were given that way, or when
    they come from the grid and are constant along rows (a north-up
    geographic grid); otherwise per pixel.
    """
    for key in _LON_KEYS:
        if key in gt.attrs:
            return np.ndim(gt.attrs[key]) == 1
    return bool(np.all(lons == lons[:1]))


def _with_sliced_longitudes(
    part: GeoArray, lons: np.ndarray, per_column: bool
) -> GeoArray:
    """``part`` with its normalised longitudes under ``attrs["lons"]``.

    attrs hold hashable values only, so per-column longitudes are a 1-D
    tuple and per-pixel ones nested ``(H, W)`` tuples.
    """
    normalised = _normalise_longitudes(lons)
    return part.with_attrs(
        lons=tuple(normalised[0].tolist()) if per_column else normalised.tolist()
    )


def _height_array(
    target_height_m: float | np.ndarray | GeoArray, shape: tuple[int, int]
) -> np.ndarray:
    if isinstance(target_height_m, GeoArray):
        heights = np.asarray(target_height_m, dtype=np.float64)
    elif np.isscalar(target_height_m):
        return np.full(shape, float(target_height_m), dtype=np.float64)
    else:
        heights = np.asarray(target_height_m, dtype=np.float64)
    if heights.shape[-2:] != shape:
        raise ValueError(
            f"target_height_m shape {heights.shape[-2:]} does not match {shape}."
        )
    if heights.ndim > 2:
        heights = heights.reshape(-1, *shape)[0]
    return heights


def _segment_axis(direction: str) -> int:
    if direction in {"scan", "y"}:
        return -2
    if direction in {"sample", "x"}:
        return -1
    raise ValueError("direction must be 'scan'/'y' or 'sample'/'x'.")


def _coerce_segment_fill(fill: float | int, first: GeoArray) -> float | int:
    """Return a fill value that is representable in ``first.dtype``.

    Integer-typed sensor segments cannot hold ``NaN``; in that case fall back
    to the segment's own ``fill_value`` (when finite) or ``0``.
    """
    dtype = np.asarray(first).dtype
    if np.issubdtype(dtype, np.floating):
        return fill
    try:
        is_nan = bool(np.isnan(fill))
    except TypeError:
        is_nan = False
    if not is_nan:
        return fill
    existing = first.fill_value
    if existing is not None:
        try:
            if not bool(np.isnan(existing)):
                return existing
        except TypeError:
            return existing
    return 0


def _segment_meta(segment: GeoArray) -> tuple[int, int]:
    meta = segment.attrs.get(_SEGMENT_META)
    if not isinstance(meta, Mapping):
        raise ValueError("Each segment must define attrs['__geotoolz_segment_meta__'].")
    try:
        return int(meta["segment_index"]), int(meta["n_segments"])
    except KeyError as exc:
        raise ValueError(
            "Segment metadata requires segment_index and n_segments."
        ) from exc


def _validate_segment_compatible(
    first: GeoArray,
    segment: GeoArray,
    axis_num: int,
) -> None:
    if CRS.from_user_input(segment.crs) != CRS.from_user_input(first.crs):
        raise ValueError("All segments must share a CRS.")
    if axis_num == -2 and (
        segment.shape[:-2] != first.shape[:-2] or segment.shape[-1] != first.shape[-1]
    ):
        raise ValueError("All scan segments must share band and sample dimensions.")
    if axis_num == -1 and (
        segment.shape[:-2] != first.shape[:-2] or segment.shape[-2] != first.shape[-2]
    ):
        raise ValueError("All sample segments must share band and scan dimensions.")
    segment_transform, first_transform = affine_of(segment), affine_of(first)
    if not np.isclose(segment_transform.a, first_transform.a) or not np.isclose(
        segment_transform.e,
        first_transform.e,
    ):
        raise ValueError("All segments must share pixel size.")


def _calculus_reach(op: Any, derivative: int) -> int | None:
    """A calculus operator's reach; ``None`` when x wraps (``periodic_x``).

    A periodic axis joins column 0 to column W - 1, so a patch's own edges
    would be joined: no overlap makes a patch agree with the whole scene.
    """
    if getattr(op, "periodic_x", False) or getattr(op, "periodic", False):
        return None
    return _stencil_reach(derivative, op.accuracy)


def _stencil_reach(derivative: int, accuracy: int) -> int:
    """The widest offset of any stencil the mask-aware policy may pick."""
    # central where the data allow it, else forward or backward (adaptive_difference)
    return max(
        abs(offset)
        for method in ("central", "forward", "backward")
        for offset in difference_offsets(
            derivative=derivative, accuracy=accuracy, method=method
        )
    )


class Gradient2D(Operator):
    r"""Diagnostic gradient of a gridded field in map axes, NaN- and mask-aware (OP-O7).

    **Masks.** ``nan_policy`` decides what a masked cell costs:

    - ``"propagate"`` (default): the plain stencil; a masked cell (non-finite,
      the carrier's fill, or ``True`` in ``mask``) makes every derivative
      whose stencil reads it ``NaN``, a halo of about ``accuracy`` cells;
    - ``"adaptive"``: per point, the widest stencil lying wholly on valid
      data (central, then forward, then backward, at decreasing accuracy),
      so valid cells next to land keep a one-order-lower estimate and only
      masked cells are ``NaN``.

    The arithmetic is the public L1 primitives, so the same maths is
    available without a carrier: :func:`geoops.geom.gradient_2d` /
    :func:`geoops.geom.adaptive_gradient_2d` over :func:`geoops.geom.difference`
    / :func:`geoops.geom.adaptive_difference`, whose stencils come from
    :func:`geoops.geom.difference_offsets` and :func:`geoops.geom.difference_coeffs`.

    **Geometry**, derived from the carrier. The row and column derivatives
    map to the CRS's ``x`` and ``y`` through the transform's Jacobian
    (:math:`x = a\,j + b\,i + c,\; y = d\,j + e\,i + f`),

    .. math::

        \begin{pmatrix} \partial_x f \\ \partial_y f \end{pmatrix}
        = \frac{1}{ae - bd}
          \begin{pmatrix} e & -d \\ -b & a \end{pmatrix}
          \begin{pmatrix} \partial_j f \\ \partial_i f \end{pmatrix},

    exact for a linear field on north-up, flipped and rotated grids. On a
    geographic CRS its angular unit (degrees, grads) becomes metres on the CRS's ellipsoid at each
    pixel's latitude :math:`\varphi`:
    :math:`\partial_{\mathrm{north}} f = \partial_\varphi f / (M(\varphi)\,\pi/180)`,
    :math:`\partial_{\mathrm{east}} f = \partial_\lambda f / (N(\varphi)\cos\varphi\,\pi/180)`,
    with :math:`M`, :math:`N` the meridional and prime-vertical radii.

    The result gains a ``component`` dim just before ``y x`` holding
    ``(∂f/∂y, ∂f/∂x)``, per CRS unit (per metre on a geographic CRS), and
    declares ``fill_value=NaN``. A plain array is differentiated in pixel
    units, rows then columns. A diagnostic: model-grade calculus on
    staggered grids stays in finitevolX. A geometry operator, so a
    ``DataArray`` is refused: lift it with ``xrops.lift``, or call the L1
    primitives with coordinate spacings.

    Args:
        accuracy: Accuracy order of the one-sided stencils (the centred one
            is one order higher); ``1`` is ``numpy.gradient``'s scheme.
        nan_policy: ``"propagate"`` or ``"adaptive"`` (above).
        periodic_x: The columns wrap, for a global longitude grid.

    Examples:
        >>> import geoops as gz
        >>> grad = gz.Gradient2D()(ssh_map)                 # (component, y, x)
        >>> grad = gz.Gradient2D(nan_policy="adaptive")(ssh_map, land)  # keeps the coast
        >>> step = jax.jit(gz.Gradient2D())                 # one trace across transforms
        >>> d_y, d_x = gz.geom.adaptive_gradient_2d(ssh, dy, dx, mask=land)  # arrays only
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(couples={"space"}, reach=1)

    def spatial_reach(self) -> int | None:
        """The spatial reach in pixels: the widest stencil the mask-aware policy may use; None when x is periodic."""
        return _calculus_reach(self, 1)

    def __init__(
        self,
        *,
        accuracy: int = 1,
        nan_policy: str = "propagate",
        periodic_x: bool = False,
    ) -> None:
        if nan_policy not in ("propagate", "adaptive"):
            raise ValueError(
                f"nan_policy must be 'propagate' or 'adaptive'; got {nan_policy!r}"
            )
        if accuracy < 1:
            raise ValueError(f"accuracy must be at least 1; got {accuracy}")
        self.accuracy = accuracy
        self.nan_policy = nan_policy
        self.periodic_x = periodic_x

    def compute_output_signature(self, input_signature: Any) -> Any:
        """``(∂/∂y, ∂/∂x)`` on a new ``component`` dim, as floats."""
        return insert_dim(float_like(input_signature), "component", 2)

    def _apply(self, gt: Any, mask: Any = None) -> Any:
        reject_geotensor(gt, "Gradient2D")
        if type(gt).__module__.startswith("xarray."):
            raise TypeError(
                "Gradient2D is a geometry operator and takes a GeoArray: lift it "
                "over a DataArray cube with xrops.lift(Gradient2D(), dim=...), or "
                "call geoops.geom.gradient_2d / adaptive_gradient with coordinate "
                "spacings."
            )
        if mask is not None and isinstance(gt, GeoArray) and isinstance(mask, GeoArray):
            # geoarray's own grid check: exact, and deferred to run time under jit
            try:
                get_adapter(gt).check_compatible(gt, mask)
            except GridMismatchError as exc:
                raise GridMismatchError(
                    f"Gradient2D: the mask is not on the field's pixel grid ({exc})"
                ) from exc
        if not isinstance(gt, GeoArray):
            # a plain array (NumPy or JAX): pixel units, on its own backend
            field = as_float(gt if hasattr(gt, "dtype") else np.asarray(gt))
            xp = array_namespace(field)
            grad = self._pixel_gradient(field, xp, _mask_data(mask, xp))
            return xp.moveaxis(grad, 0, -3)
        if gt.batch_dims:
            raise ValueError(
                f"Gradient2D: the carrier is batched over {gt.batch_dims} (one "
                "transform per item); map it per item with "
                f"geoarray.map_over(x, Gradient2D(...), {gt.batch_dims[0]!r})."
            )
        xp = gt.xp
        data = as_float(gt.data)
        # geoops' pixel nodata rule (any invalid band), on the carrier's backend
        invalid = invalid_pixel_mask(gt, mask=_aligned_mask(mask, gt, xp))
        mask_data = invalid
        field = xp.where(invalid, xp.nan, data)
        d_row, d_col = self._pixel_gradient(field, xp, mask_data)
        d_y, d_x = _map_axes(gt, d_row, d_col)
        # an invalid input pixel has no derivative, whatever its neighbours hold
        grad = xp.where(invalid[..., None, :, :], xp.nan, xp.stack([d_y, d_x], axis=-3))
        dims = (*gt.dims[:-2], "component", *gt.dims[-2:])
        return rewrap_dims(gt, grad, dims, fill_value=np.nan)

    def _pixel_gradient(self, field: Any, xp: Any, mask: Any) -> Any:
        """``(∂f/∂i, ∂f/∂j)`` per pixel step, through the L1 primitives."""
        if self.nan_policy == "adaptive":
            return adaptive_gradient_2d(
                field, mask=mask, accuracy=self.accuracy, periodic_x=self.periodic_x
            )
        if mask is not None:
            field = xp.where(mask, xp.nan, field)
        out = gradient_2d(field, accuracy=self.accuracy, periodic_x=self.periodic_x)
        if mask is not None:
            out = xp.where(mask, xp.nan, out)
        return out


_CALCULUS_POLICIES = ("propagate", "adaptive")


class Divergence2D(Operator):
    r"""Divergence of a gridded 2-D vector field in map axes, NaN- and mask-aware.

    .. math::

        \nabla \cdot \mathbf{u} = \frac{\partial u}{\partial x}
                                + \frac{\partial v}{\partial y}

    ``u`` and ``v`` are two positional carriers on one grid, the components
    along the CRS's ``x`` and ``y`` (eastward and northward on a geographic
    CRS). The geometry, ``nan_policy`` and mask follow :class:`Gradient2D`:
    pixel derivatives map to map axes through the transform's Jacobian, so
    north-up, flipped and rotated grids are exact for a linear field. On a
    geographic CRS the divergence uses the CRS ellipsoid's radii
    :math:`M(\varphi)` and :math:`N(\varphi)`, as ``Gradient2D`` does,

    .. math::

        \nabla \cdot \mathbf{u} = \frac{1}{N \cos\varphi}
            \frac{\partial u}{\partial \lambda}
          + \frac{1}{M N \cos\varphi}
            \frac{\partial (N \cos\varphi\, v)}{\partial \varphi},

    which is the spherical form on a sphere (:math:`M = N = R`). A cell is
    dropped where either component is nodata (non-finite, or its carrier's
    fill) or ``mask`` is ``True``. The result is on the input grid, per CRS
    unit (per metre on a geographic CRS), with ``fill_value=NaN``. A plain
    array is differentiated in pixel units, rows then columns; a
    ``DataArray`` is refused (lift it with ``xrops.lift``, or call
    :func:`geoops.geom.divergence_2d` with coordinate spacings).

    Args:
        accuracy: Accuracy order of the one-sided stencils.
        nan_policy: ``"propagate"`` or ``"adaptive"`` (see :class:`Gradient2D`).
        periodic_x: The columns wrap, for a global longitude grid.

    Examples:
        >>> import geoops as gz
        >>> div = gz.Divergence2D()(u, v)                              # (y, x)
        >>> div = gz.Divergence2D(nan_policy="adaptive")(u, v, land)   # keeps the coast
        >>> div = gz.geom.adaptive_divergence_2d(u, v, dy, dx, mask=land)  # arrays only
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(couples={"space"}, reach=1)

    def spatial_reach(self) -> int | None:
        """The spatial reach in pixels: the widest stencil the mask-aware policy may use; None when x is periodic."""
        return _calculus_reach(self, 1)

    def __init__(
        self,
        *,
        accuracy: int = 1,
        nan_policy: str = "propagate",
        periodic_x: bool = False,
    ) -> None:
        _check_calculus(accuracy, nan_policy)
        self.accuracy = accuracy
        self.nan_policy = nan_policy
        self.periodic_x = periodic_x

    def _apply(self, u: Any, v: Any, mask: Any = None) -> Any:
        prepared = _calculus_inputs("Divergence2D", (u, v), mask)
        return prepared.finish(_horizontal_divergence(self, prepared, *prepared.fields))


class Curl2D(Operator):
    r"""Curl (relative vorticity) of a gridded 2-D vector field in map axes.

    .. math::

        \zeta = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}

    Inputs, geometry, masks and outputs as :class:`Divergence2D`. On a
    geographic CRS, with the CRS ellipsoid's radii,

    .. math::

        \zeta = \frac{1}{N \cos\varphi} \frac{\partial v}{\partial \lambda}
              - \frac{1}{M N \cos\varphi}
                \frac{\partial (N \cos\varphi\, u)}{\partial \varphi}.

    Args:
        accuracy: Accuracy order of the one-sided stencils.
        nan_policy: ``"propagate"`` or ``"adaptive"`` (see :class:`Gradient2D`).
        periodic_x: The columns wrap, for a global longitude grid.

    Examples:
        >>> import geoops as gz
        >>> zeta = gz.Curl2D()(u, v)                               # (y, x)
        >>> zeta = gz.Curl2D(nan_policy="adaptive")(u, v, land)    # up to the coast
        >>> zeta = gz.geom.curl_2d(u, v, dy, dx)                   # arrays only, jittable
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(couples={"space"}, reach=1)

    def spatial_reach(self) -> int | None:
        """The spatial reach in pixels: the widest stencil the mask-aware policy may use; None when x is periodic."""
        return _calculus_reach(self, 1)

    def __init__(
        self,
        *,
        accuracy: int = 1,
        nan_policy: str = "propagate",
        periodic_x: bool = False,
    ) -> None:
        _check_calculus(accuracy, nan_policy)
        self.accuracy = accuracy
        self.nan_policy = nan_policy
        self.periodic_x = periodic_x

    def _apply(self, u: Any, v: Any, mask: Any = None) -> Any:
        prepared = _calculus_inputs("Curl2D", (u, v), mask)
        return prepared.finish(_horizontal_curl(self, prepared, *prepared.fields))


class Laplacian2D(Operator):
    r"""Laplacian of a gridded field in 2-D map axes, NaN- and mask-aware.

    .. math::

        \nabla^2 f = \frac{\partial^2 f}{\partial x^2}
                   + \frac{\partial^2 f}{\partial y^2}

    Second-derivative stencils (``derivative=2``) along the pixel axes. The
    Laplacian is rotation-invariant, so on a grid with perpendicular axes
    (north-up, flipped or rotated) it is
    :math:`f_{jj} / |\mathbf{a}_j|^2 + f_{ii} / |\mathbf{a}_i|^2`, with
    :math:`\mathbf{a}_j = (a, d)` and :math:`\mathbf{a}_i = (b, e)` the
    column and row steps; a quadratic stays exact up to the edges. On a
    geographic CRS (rows and columns along latitude and longitude), with the
    CRS ellipsoid's radii :math:`M(\varphi)` and :math:`N(\varphi)`,

    .. math::

        \nabla^2 f = \frac{1}{N^2 \cos^2\varphi}
                     \frac{\partial^2 f}{\partial \lambda^2}
                   + \frac{1}{M^2} \frac{\partial^2 f}{\partial \varphi^2}
                   + \frac{1}{M N \cos\varphi}
                     \frac{d}{d\varphi}\!\left(\frac{N \cos\varphi}{M}\right)
                     \frac{\partial f}{\partial \varphi},

    which on a sphere has the last term :math:`-\tan\varphi / R^2\,
    \partial f / \partial \varphi`. A sheared grid (or a rotated geographic
    one) raises, naming :class:`Reproject`; under ``jax.jit``, where the
    transform is traced, such a grid gives ``NaN`` instead. Units per CRS
    unit squared (per square metre on a geographic CRS); masks, nodata and
    carriers as :class:`Gradient2D`.

    Args:
        accuracy: Accuracy order of the one-sided stencils.
        nan_policy: ``"propagate"`` or ``"adaptive"`` (see :class:`Gradient2D`).
        periodic_x: The columns wrap, for a global longitude grid.

    Examples:
        >>> import geoops as gz
        >>> lap = gz.Laplacian2D()(ssh_map)                          # (y, x)
        >>> lap = gz.Laplacian2D(nan_policy="adaptive")(ssh_map, land)
        >>> lap = gz.geom.laplacian_2d(ssh, dy, dx)                  # arrays only
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(couples={"space"}, reach=2)

    def spatial_reach(self) -> int | None:
        """The spatial reach in pixels: the widest stencil the mask-aware policy may use; None when x is periodic."""
        return _calculus_reach(self, 2)

    def __init__(
        self,
        *,
        accuracy: int = 1,
        nan_policy: str = "propagate",
        periodic_x: bool = False,
    ) -> None:
        _check_calculus(accuracy, nan_policy)
        self.accuracy = accuracy
        self.nan_policy = nan_policy
        self.periodic_x = periodic_x

    def _apply(self, f: Any, mask: Any = None) -> Any:
        prepared = _calculus_inputs("Laplacian2D", (f,), mask)
        (field,) = prepared.fields
        return prepared.finish(
            _horizontal_laplacian(self, prepared, field, "Laplacian2D")
        )


class Gradient1D(Operator):
    r"""Derivative of a gridded field along one dim, NaN- and mask-aware.

    ``along`` names the dim, and its spacing comes from the carrier:

    - ``"x"`` or ``"y"``: the transform's column or row step, on a grid whose
      rows and columns follow the CRS's axes (a rotated or sheared grid
      raises, naming :class:`Reproject`; ``NaN`` under ``jax.jit``). On a
      geographic CRS the derivative is per metre of arc on the CRS ellipsoid,
      eastward along a parallel or northward along a meridian, as
      :class:`Gradient2D`'s components are;
    - ``"level"``: the ``VerticalAxis`` values on the ``level`` dim, unevenly
      spaced or not (depth or height in metres, pressure in its units);
    - ``"time"``: the ``TimeAxis`` stamps, per second.

    Masks, nodata and outputs as :class:`Gradient2D`, on the input's dims; a
    plain array is differentiated in pixel units along ``"x"`` (its last
    axis) or ``"y"``.

    Args:
        along: ``"x"``, ``"y"``, ``"level"`` or ``"time"``.
        accuracy: Accuracy order of the one-sided stencils.
        nan_policy: ``"propagate"`` or ``"adaptive"`` (see :class:`Gradient2D`).
        periodic: The dim wraps (``along="x"`` on a global longitude grid).

    Examples:
        >>> import geoops as gz
        >>> dtdz = gz.Gradient1D(along="level")(temperature)   # (level, y, x), per metre
        >>> dfdt = gz.Gradient1D(along="time")(ssh_series)     # per second
        >>> dfdx = gz.geom.gradient_1d(f, dx)                  # arrays only
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(couples={"space"}, reach=1)

    def spatial_reach(self) -> int | None:
        """The spatial reach in pixels: the widest stencil the mask-aware policy may use; None when x is periodic."""
        return _calculus_reach(self, 1)

    def __init__(
        self,
        *,
        along: str = "x",
        accuracy: int = 1,
        nan_policy: str = "propagate",
        periodic: bool = False,
    ) -> None:
        _check_calculus(accuracy, nan_policy, along=along)
        self.along = along
        self.accuracy = accuracy
        self.nan_policy = nan_policy
        self.periodic = periodic

    def _apply(self, f: Any, mask: Any = None) -> Any:
        prepared = _calculus_inputs("Gradient1D", (f,), mask)
        (field,) = prepared.fields
        return prepared.finish(_along(self, prepared, field, 1, "Gradient1D"))


class Divergence1D(Operator):
    r"""Divergence of a flux along one dim, :math:`\partial u / \partial s`.

    In one dimension the divergence of a flux is its derivative, so this is
    :class:`Gradient1D` read as a conservation term: ``∂F/∂z`` of a vertical
    flux on ``"level"``, ``∂q/∂x`` along a channel. ``along``, spacing, masks
    and outputs as :class:`Gradient1D`.

    Args:
        along: ``"x"``, ``"y"``, ``"level"`` or ``"time"``.
        accuracy: Accuracy order of the one-sided stencils.
        nan_policy: ``"propagate"`` or ``"adaptive"`` (see :class:`Gradient2D`).
        periodic: The dim wraps.

    Examples:
        >>> import geoops as gz
        >>> heating = gz.Divergence1D(along="level")(heat_flux)  # (level, y, x)
        >>> ddiv = gz.geom.divergence_1d(flux, coords=depth, axis=-3)  # arrays only
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(couples={"space"}, reach=1)

    def spatial_reach(self) -> int | None:
        """The spatial reach in pixels: the widest stencil the mask-aware policy may use; None when x is periodic."""
        return _calculus_reach(self, 1)

    def __init__(
        self,
        *,
        along: str = "x",
        accuracy: int = 1,
        nan_policy: str = "propagate",
        periodic: bool = False,
    ) -> None:
        _check_calculus(accuracy, nan_policy, along=along)
        self.along = along
        self.accuracy = accuracy
        self.nan_policy = nan_policy
        self.periodic = periodic

    def _apply(self, u: Any, mask: Any = None) -> Any:
        prepared = _calculus_inputs("Divergence1D", (u,), mask)
        (field,) = prepared.fields
        return prepared.finish(_along(self, prepared, field, 1, "Divergence1D"))


class Laplacian1D(Operator):
    r"""Second derivative of a gridded field along one dim, NaN- and mask-aware.

    :math:`\partial^2 f / \partial s^2` with second-derivative stencils;
    ``along``, spacing, masks and outputs as :class:`Gradient1D`. On a
    geographic CRS it is per square metre of arc: along a parallel
    :math:`f_{\lambda\lambda} / (N \cos\varphi)^2`, along a meridian
    :math:`f_{\varphi\varphi} / M^2 - M' f_\varphi / M^3` (the meridian's
    radius of curvature changes with latitude).

    Args:
        along: ``"x"``, ``"y"``, ``"level"`` or ``"time"``.
        accuracy: Accuracy order of the one-sided stencils.
        nan_policy: ``"propagate"`` or ``"adaptive"`` (see :class:`Gradient2D`).
        periodic: The dim wraps.

    Examples:
        >>> import geoops as gz
        >>> curvature = gz.Laplacian1D(along="level")(temperature)  # per m²
        >>> d2f = gz.geom.laplacian_1d(f, coords=depth, axis=-3)    # arrays only
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(couples={"space"}, reach=2)

    def spatial_reach(self) -> int | None:
        """The spatial reach in pixels: the widest stencil the mask-aware policy may use; None when x is periodic."""
        return _calculus_reach(self, 2)

    def __init__(
        self,
        *,
        along: str = "x",
        accuracy: int = 1,
        nan_policy: str = "propagate",
        periodic: bool = False,
    ) -> None:
        _check_calculus(accuracy, nan_policy, along=along)
        self.along = along
        self.accuracy = accuracy
        self.nan_policy = nan_policy
        self.periodic = periodic

    def _apply(self, f: Any, mask: Any = None) -> Any:
        prepared = _calculus_inputs("Laplacian1D", (f,), mask)
        (field,) = prepared.fields
        return prepared.finish(_along(self, prepared, field, 2, "Laplacian1D"))


class Gradient3D(Operator):
    r"""Gradient of a gridded field on vertical levels, NaN- and mask-aware.

    ``(∂f/∂z, ∂f/∂y, ∂f/∂x)``: the horizontal components as
    :class:`Gradient2D` (map axes, the ellipsoid on a geographic CRS), and
    the vertical one along the carrier's ``level`` dim with the spacing of its
    ``VerticalAxis``, unevenly spaced levels included. ``z`` is the level
    coordinate as stored (depth, height or pressure), so ``∂f/∂z`` is per
    unit of it. On a geographic CRS this is the thin-shell form: the
    horizontal metric does not change with height.

    The result gains a ``component`` dim before ``y x`` holding
    ``(∂f/∂z, ∂f/∂y, ∂f/∂x)``, with ``fill_value=NaN``. A plain array is
    differentiated in pixel units over its last three axes.

    Args:
        accuracy: Accuracy order of the one-sided stencils.
        nan_policy: ``"propagate"`` or ``"adaptive"`` (see :class:`Gradient2D`).
        periodic_x: The columns wrap, for a global longitude grid.

    Examples:
        >>> import geoops as gz
        >>> grad = gz.Gradient3D()(temperature)          # (level, component, y, x)
        >>> grad = gz.Gradient3D(nan_policy="adaptive")(temperature, seabed)
        >>> d_z, d_y, d_x = gz.geom.gradient_3d(t, dz, dy, dx, z=depth)  # arrays only
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(couples={"level", "space"}, reach=1)

    def spatial_reach(self) -> int | None:
        """The spatial reach in pixels: the widest stencil the mask-aware policy may use; None when x is periodic."""
        return _calculus_reach(self, 1)

    def __init__(
        self,
        *,
        accuracy: int = 1,
        nan_policy: str = "propagate",
        periodic_x: bool = False,
    ) -> None:
        _check_calculus(accuracy, nan_policy)
        self.accuracy = accuracy
        self.nan_policy = nan_policy
        self.periodic_x = periodic_x

    def compute_output_signature(self, input_signature: Any) -> Any:
        """``(∂/∂z, ∂/∂y, ∂/∂x)`` on a new ``component`` dim, as floats."""
        return insert_dim(float_like(input_signature), "component", 3)

    def _apply(self, f: Any, mask: Any = None) -> Any:
        prepared = _calculus_inputs("Gradient3D", (f,), mask)
        (field,) = prepared.fields
        d_z = _vertical(self, prepared, field, 1, "Gradient3D")
        d_y, d_x = _map_gradient(self, prepared, field)
        return prepared.finish_components((d_z, d_y, d_x))


class Divergence3D(Operator):
    r"""Divergence of a gridded 3-D vector field on vertical levels.

    .. math::

        \nabla \cdot \mathbf{u} = \nabla_h \cdot \mathbf{u}_h
                                + \frac{\partial w}{\partial z}

    The horizontal part as :class:`Divergence2D` (the ellipsoid's flux form on
    a geographic CRS, thin-shell), plus ``∂w/∂z`` along the ``level`` dim with
    its ``VerticalAxis`` spacing. ``w`` is the component along increasing
    level values, so on pressure levels this is the pressure-coordinate
    divergence with :math:`\omega` in ``w``; on depth levels ``w`` points
    down. ``u``, ``v`` and ``w`` are three positional carriers with one grid
    and one ``level`` axis.

    Args:
        accuracy: Accuracy order of the one-sided stencils.
        nan_policy: ``"propagate"`` or ``"adaptive"`` (see :class:`Gradient2D`).
        periodic_x: The columns wrap, for a global longitude grid.

    Examples:
        >>> import geoops as gz
        >>> div = gz.Divergence3D()(u, v, omega)       # (level, y, x)
        >>> div = gz.geom.divergence_3d(u, v, w, dz, dy, dx, z=depth)  # arrays only
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(couples={"level", "space"}, reach=1)

    def spatial_reach(self) -> int | None:
        """The spatial reach in pixels: the widest stencil the mask-aware policy may use; None when x is periodic."""
        return _calculus_reach(self, 1)

    def __init__(
        self,
        *,
        accuracy: int = 1,
        nan_policy: str = "propagate",
        periodic_x: bool = False,
    ) -> None:
        _check_calculus(accuracy, nan_policy)
        self.accuracy = accuracy
        self.nan_policy = nan_policy
        self.periodic_x = periodic_x

    def _apply(self, u: Any, v: Any, w: Any, mask: Any = None) -> Any:
        prepared = _calculus_inputs("Divergence3D", (u, v, w), mask)
        fu, fv, fw = prepared.fields
        horizontal = _horizontal_divergence(self, prepared, fu, fv)
        return prepared.finish(
            horizontal + _vertical(self, prepared, fw, 1, "Divergence3D")
        )


class Curl3D(Operator):
    r"""Curl (vorticity vector) of a gridded 3-D vector field on vertical levels.

    .. math::

        \omega_z = \partial_x v - \partial_y u, \quad
        \omega_y = \partial_z u - \partial_x w, \quad
        \omega_x = \partial_y w - \partial_z v

    :math:`\omega_z` is :class:`Curl2D`'s relative vorticity; the horizontal
    derivatives of ``w`` are :class:`Gradient2D`'s (thin-shell on a
    geographic CRS), and ``∂/∂z`` runs along the ``level`` dim with its
    ``VerticalAxis`` spacing. ``z`` is the level coordinate as stored and
    ``w`` its component: on a ``positive="down"`` axis (depth, pressure)
    ``(x, y, z)`` is left-handed, so :math:`\omega_y` and :math:`\omega_x`
    have the opposite sign of the curl in upward height. The result gains a
    ``component`` dim before ``y x`` holding ``(ω_z, ω_y, ω_x)``, in axis
    order as :class:`Gradient3D`.

    Args:
        accuracy: Accuracy order of the one-sided stencils.
        nan_policy: ``"propagate"`` or ``"adaptive"`` (see :class:`Gradient2D`).
        periodic_x: The columns wrap, for a global longitude grid.

    Examples:
        >>> import geoops as gz
        >>> omega = gz.Curl3D()(u, v, w)               # (level, component, y, x)
        >>> omega = gz.geom.curl_3d(u, v, w, dz, dy, dx, z=height)  # arrays only
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(couples={"level", "space"}, reach=1)

    def spatial_reach(self) -> int | None:
        """The spatial reach in pixels: the widest stencil the mask-aware policy may use; None when x is periodic."""
        return _calculus_reach(self, 1)

    def __init__(
        self,
        *,
        accuracy: int = 1,
        nan_policy: str = "propagate",
        periodic_x: bool = False,
    ) -> None:
        _check_calculus(accuracy, nan_policy)
        self.accuracy = accuracy
        self.nan_policy = nan_policy
        self.periodic_x = periodic_x

    def compute_output_signature(self, input_signature: Any) -> Any:
        """The three curl components on a new ``component`` dim, as floats."""
        return insert_dim(float_like(input_signature), "component", 3)

    def _apply(self, u: Any, v: Any, w: Any, mask: Any = None) -> Any:
        prepared = _calculus_inputs("Curl3D", (u, v, w), mask)
        fu, fv, fw = prepared.fields
        omega_z = _horizontal_curl(self, prepared, fu, fv)
        dw_y, dw_x = _map_gradient(self, prepared, fw)
        du_z = _vertical(self, prepared, fu, 1, "Curl3D")
        dv_z = _vertical(self, prepared, fv, 1, "Curl3D")
        return prepared.finish_components((omega_z, du_z - dw_x, dw_y - dv_z))


class Laplacian3D(Operator):
    r"""Laplacian of a gridded field on vertical levels, NaN- and mask-aware.

    .. math::

        \nabla^2 f = \nabla_h^2 f + \frac{\partial^2 f}{\partial z^2}

    The horizontal part as :class:`Laplacian2D` (its grid conditions and the
    ellipsoid's metric, thin-shell), plus the second derivative along the
    ``level`` dim with its ``VerticalAxis`` spacing, unevenly spaced levels
    included. Units: the horizontal part per CRS unit squared (per square
    metre on a geographic CRS), the vertical one per level unit squared, so
    mix them only where those agree (heights or depths in metres).

    Args:
        accuracy: Accuracy order of the one-sided stencils.
        nan_policy: ``"propagate"`` or ``"adaptive"`` (see :class:`Gradient2D`).
        periodic_x: The columns wrap, for a global longitude grid.

    Examples:
        >>> import geoops as gz
        >>> lap = gz.Laplacian3D()(temperature)                  # (level, y, x)
        >>> lap = gz.geom.laplacian_3d(t, dz, dy, dx, z=depth)    # arrays only
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    coupling: ClassVar[Coupling] = Coupling(couples={"level", "space"}, reach=2)

    def spatial_reach(self) -> int | None:
        """The spatial reach in pixels: the widest stencil the mask-aware policy may use; None when x is periodic."""
        return _calculus_reach(self, 2)

    def __init__(
        self,
        *,
        accuracy: int = 1,
        nan_policy: str = "propagate",
        periodic_x: bool = False,
    ) -> None:
        _check_calculus(accuracy, nan_policy)
        self.accuracy = accuracy
        self.nan_policy = nan_policy
        self.periodic_x = periodic_x

    def _apply(self, f: Any, mask: Any = None) -> Any:
        prepared = _calculus_inputs("Laplacian3D", (f,), mask)
        (field,) = prepared.fields
        horizontal = _horizontal_laplacian(self, prepared, field, "Laplacian3D")
        return prepared.finish(
            horizontal + _vertical(self, prepared, field, 2, "Laplacian3D")
        )


# ---------------------------------------------------------------------------
# The calculus operators' shared maths: horizontal parts in map axes, the
# vertical derivative along `level`, and a derivative along one named dim.
# ---------------------------------------------------------------------------

_ALONG = ("x", "y", "level", "time")


def _horizontal_divergence(op: Any, p: _CalculusInputs, fu: Any, fv: Any) -> Any:
    """``∂u/∂x + ∂v/∂y`` in map axes (the ellipsoid's flux form on a geographic CRS)."""
    if p.carrier is None:
        return _pixel_derivative(p, fu, -1, 1, op) + _pixel_derivative(p, fv, -2, 1, op)
    metric = _geographic_metric(p.carrier)
    if metric is not None:
        fv = fv * metric.parallel  # ∂(N cos φ v)/∂φ, the flux form
    _, du_x = _jacobian_axes(p.carrier, *_pixel_pair(op, p, fu))
    dv_y, _ = _jacobian_axes(p.carrier, *_pixel_pair(op, p, fv))
    if metric is None:
        return du_x + dv_y
    east = du_x / (metric.parallel * metric.per_unit)
    north = dv_y / (metric.parallel * metric.meridional * metric.per_unit)
    return east + north


def _horizontal_curl(op: Any, p: _CalculusInputs, fu: Any, fv: Any) -> Any:
    """``∂v/∂x − ∂u/∂y`` in map axes (the ellipsoid's flux form on a geographic CRS)."""
    if p.carrier is None:
        return _pixel_derivative(p, fv, -1, 1, op) - _pixel_derivative(p, fu, -2, 1, op)
    metric = _geographic_metric(p.carrier)
    if metric is not None:
        fu = fu * metric.parallel  # ∂(N cos φ u)/∂φ, the flux form
    _, dv_x = _jacobian_axes(p.carrier, *_pixel_pair(op, p, fv))
    du_y, _ = _jacobian_axes(p.carrier, *_pixel_pair(op, p, fu))
    if metric is None:
        return dv_x - du_y
    east = dv_x / (metric.parallel * metric.per_unit)
    north = du_y / (metric.parallel * metric.meridional * metric.per_unit)
    return east - north


def _horizontal_laplacian(op: Any, p: _CalculusInputs, field: Any, name: str) -> Any:
    """``∂²f/∂x² + ∂²f/∂y²`` in map axes (see `Laplacian2D` for the conditions)."""
    f_ii = _pixel_derivative(p, field, -2, 2, op)
    f_jj = _pixel_derivative(p, field, -1, 2, op)
    if p.carrier is None:
        return f_ii + f_jj
    gt = p.carrier
    xp = p.xp
    a, b, _, d, e, _ = (gt.transform[k] for k in range(6))
    metric = _geographic_metric(gt)
    if metric is None:
        col2, row2 = a * a + d * d, b * b + e * e
        bad = xp.abs(a * b + d * e) > 1e-12 * xp.sqrt(col2 * row2)
        out = f_jj / col2 + f_ii / row2
        return _require_grid(p, bad, out, name, "its pixel axes are not perpendicular")
    f_i = _pixel_derivative(p, field, -2, 1, op)
    pu = metric.per_unit
    sin, cos = xp.sin(metric.lat), xp.cos(metric.lat)
    w2 = 1.0 - metric.e2 * sin**2
    # (1 / (M N cos φ)) d/dφ (N cos φ / M), from N = a / w and M = a (1 - e²) / w³
    slope = (
        -sin
        * (w2 + 2.0 * metric.e2 * cos**2)
        / ((1.0 - metric.e2) * metric.prime_vertical * metric.meridional * cos)
    )
    out = (
        f_jj / (a * a * pu * pu * metric.parallel**2)
        + f_ii / (e * e * pu * pu * metric.meridional**2)
        + slope * f_i / (e * pu)
    )
    return _require_grid(p, (b != 0) | (d != 0), out, name, _NOT_LONLAT)


def _map_gradient(op: Any, p: _CalculusInputs, field: Any) -> tuple[Any, Any]:
    """``(∂f/∂y, ∂f/∂x)`` in map axes, per metre on a geographic CRS (`Gradient2D`)."""
    d_row, d_col = _pixel_pair(op, p, field)
    if p.carrier is None:
        return d_row, d_col
    return _map_axes(p.carrier, d_row, d_col)


def _pixel_pair(op: Any, p: _CalculusInputs, field: Any) -> tuple[Any, Any]:
    """``(∂f/∂i, ∂f/∂j)`` per pixel step."""
    return _pixel_derivative(p, field, -2, 1, op), _pixel_derivative(
        p, field, -1, 1, op
    )


def _vertical(
    op: Any, p: _CalculusInputs, field: Any, derivative: int, name: str
) -> Any:
    """The derivative along the ``level`` dim, with its ``VerticalAxis`` spacing."""
    if p.carrier is None:
        if field.ndim < 3:
            raise ValueError(
                f"{name}: a plain array needs levels, rows and columns last (3-D or "
                f"more); got {field.ndim}-D"
            )
        return _pixel_derivative(p, field, field.ndim - 3, derivative, op)
    axis, coords = _level_coords(p, name)
    return _pixel_derivative(p, field, axis, derivative, op, coords=coords)


def _level_coords(p: _CalculusInputs, name: str) -> tuple[int, Any]:
    """The ``level`` axis of ``p``'s carrier and its levels as positions."""
    gt = p.carrier
    if gt is None or "level" not in gt.dims:
        dims = None if gt is None else gt.dims
        raise ValueError(
            f"{name}: the carrier needs a 'level' dim with a geoarray VerticalAxis; "
            f"its dims are {dims}"
        )
    coord = gt.coord("level")
    vertical = getattr(coord, "vertical", None)
    if vertical is None:
        raise ValueError(
            f"{name}: the 'level' dim has no VerticalAxis to space it; attach one "
            "(geoarray.coords.VerticalAxis) with the levels' depths, heights or "
            "pressures"
        )
    if vertical.units == "1":
        raise ValueError(
            f"{name}: the levels are model levels in units '1', with no physical "
            "spacing; attach a VerticalAxis in metres or pressure units"
        )
    return gt.dims.index("level"), p.xp.asarray(
        np.asarray(coord.values, dtype=np.float64)
    )


def _along(op: Any, p: _CalculusInputs, field: Any, derivative: int, name: str) -> Any:
    """The derivative along ``op.along``, with that dim's spacing (`Gradient1D`)."""
    along = op.along
    xp = p.xp
    gt = p.carrier
    if gt is None:
        if along not in ("x", "y"):
            raise ValueError(
                f"{name}: a plain array is differentiated along 'x' or 'y' only; "
                f"pass a GeoArray to differentiate along {along!r}"
            )
        return _pixel_derivative(
            p, field, -1 if along == "x" else -2, derivative, op, periodic=op.periodic
        )
    if along == "level":
        axis, coords = _level_coords(p, name)
        return _pixel_derivative(p, field, axis, derivative, op, coords=coords)
    if along == "time":
        if "time" not in gt.dims or gt.coord("time") is None:
            raise ValueError(
                f"{name}: the carrier needs a 'time' dim with a geoarray TimeAxis; "
                f"its dims are {gt.dims}"
            )
        stamps = gt.coord("time").stamps
        if isinstance(stamps, np.ndarray) and stamps.dtype.kind == "M":
            stamps = stamps.astype("datetime64[ns]").astype(np.int64)
        seconds = xp.astype(stamps - stamps[0], xp.float64) * 1e-9
        axis = gt.dims.index("time")
        return _pixel_derivative(p, field, axis, derivative, op, coords=seconds)
    axis = -1 if along == "x" else -2
    pixel = _pixel_derivative(p, field, axis, derivative, op, periodic=op.periodic)
    a, b, _, d, e, _ = (gt.transform[k] for k in range(6))
    step = a if along == "x" else e
    aligned = (b != 0) | (d != 0)
    metric = _geographic_metric(gt)
    if metric is None:
        out = pixel / step**derivative
        return _require_grid(p, aligned, out, name, "its rows and columns are rotated")
    radians = step * metric.per_unit
    if along == "x":  # arc along a parallel: N cos φ is constant on it
        out = pixel / (radians * metric.parallel) ** derivative
    elif derivative == 1:
        out = pixel / (radians * metric.meridional)
    else:  # arc along a meridian, whose radius M changes: f_φφ / M² − M' f_φ / M³
        f_phi = _pixel_derivative(p, field, axis, 1, op) / radians
        sin, cos = xp.sin(metric.lat), xp.cos(metric.lat)
        dm_dphi = (
            3.0 * metric.meridional * metric.e2 * sin * cos / (1.0 - metric.e2 * sin**2)
        )
        out = (pixel / radians**2) / metric.meridional**2 - dm_dphi * f_phi / (
            metric.meridional**3
        )
    return _require_grid(p, aligned, out, name, _NOT_LONLAT)


_NOT_LONLAT = "its rows and columns do not follow latitude and longitude"


def _require_grid(p: _CalculusInputs, bad: Any, out: Any, name: str, why: str) -> Any:
    """Raise on a grid the formula does not hold on; ``NaN`` when the transform is traced."""
    if isinstance(p.carrier.transform, np.ndarray):
        if bool(bad):
            raise ValueError(
                f"{name}: the carrier's grid cannot be differentiated this way: "
                f"{why}. Resample it onto an axis-aligned grid with "
                "geoops.geom.Reproject first."
            )
        return out
    # traced under jax.jit: the transform's values are unknown here
    return p.xp.where(bad, p.xp.nan, out)


def _check_calculus(
    accuracy: int, nan_policy: str, *, along: str | None = None
) -> None:
    """Validate the shared constructor arguments of the calculus operators."""
    if nan_policy not in _CALCULUS_POLICIES:
        raise ValueError(
            f"nan_policy must be 'propagate' or 'adaptive'; got {nan_policy!r}"
        )
    if accuracy < 1:
        raise ValueError(f"accuracy must be at least 1; got {accuracy}")
    if along is not None and along not in _ALONG:
        raise ValueError(f"along must be one of {_ALONG}; got {along!r}")


class _CalculusInputs(NamedTuple):
    """The fields of a calculus operator, NaN where dropped, and how to finish."""

    xp: Any
    fields: tuple[Any, ...]
    dropped: Any  # True where a cell is dropped (any field's nodata, or the mask)
    carrier: GeoArray | None  # None for plain arrays (pixel units)

    def finish(self, out: Any) -> Any:
        """``NaN`` on dropped cells; on the first carrier's grid, ``fill_value=NaN``."""
        if self.dropped is not None:
            out = self.xp.where(self.dropped, self.xp.nan, out)
        if self.carrier is None:
            return out
        return rewrap_dims(self.carrier, out, self.carrier.dims, fill_value=np.nan)

    def finish_components(self, components: tuple[Any, ...]) -> Any:
        """Stack ``components`` on a ``component`` dim before ``y x`` and finish."""
        xp = self.xp
        out = xp.stack(components, axis=-3)
        if self.dropped is not None:
            out = xp.where(self.dropped[..., None, :, :], xp.nan, out)
        if self.carrier is None:
            return out
        dims = (*self.carrier.dims[:-2], "component", *self.carrier.dims[-2:])
        return rewrap_dims(self.carrier, out, dims, fill_value=np.nan)


def _snake(name: str) -> str:
    """``"Divergence2D"`` as its L1 primitive's name, ``"divergence_2d"``."""
    return f"{name[:-2].lower()}_{name[-2:].lower()}"


def _calculus_inputs(name: str, fields: tuple[Any, ...], mask: Any) -> _CalculusInputs:
    """Check and prepare the carriers (and mask) of a calculus operator."""
    for field in fields:
        reject_geotensor(field, name)
        if type(field).__module__.startswith("xarray."):
            raise TypeError(
                f"{name} is a geometry operator and takes a GeoArray: lift it over "
                f"a DataArray cube with xrops.lift({name}(), dim=...), or call "
                f"geoops.geom.{_snake(name)} / adaptive_{_snake(name)} with "
                "coordinate spacings."
            )
    first = fields[0]
    if len({isinstance(field, GeoArray) for field in fields}) > 1:
        raise TypeError(f"{name}: pass all GeoArrays or all plain arrays")
    if not isinstance(first, GeoArray):
        data = [as_float(f if hasattr(f, "dtype") else np.asarray(f)) for f in fields]
        if len({tuple(d.shape) for d in data}) > 1:
            raise ValueError(
                f"{name}: the inputs must share a shape; got {[d.shape for d in data]}"
            )
        xp = array_namespace(data[0])
        dropped = _mask_data(mask, xp)
        for values in data:
            bad = ~xp.isfinite(values)
            dropped = bad if dropped is None else dropped | bad
        fields_out = tuple(xp.where(dropped, xp.nan, values) for values in data)
        return _CalculusInputs(xp, fields_out, dropped, None)
    others = [*fields[1:], *([mask] if isinstance(mask, GeoArray) else [])]
    for other in others:
        # geoarray's own grid check: exact, and deferred to run time under jit
        try:
            get_adapter(first).check_compatible(first, other)
        except GridMismatchError as exc:
            raise GridMismatchError(
                f"{name}: the inputs are not on one pixel grid ({exc})"
            ) from exc
    for field in fields[1:]:
        if field.dims != first.dims or tuple(field.shape) != tuple(first.shape):
            raise ValueError(
                f"{name}: the components must share dims and shape; got "
                f"{first.dims} {tuple(first.shape)} and {field.dims} {tuple(field.shape)}"
            )
    if first.batch_dims:
        raise ValueError(
            f"{name}: the carrier is batched over {first.batch_dims} (one "
            "transform per item); map it per item with "
            f"geoarray.map_over(x, {name}(...), {first.batch_dims[0]!r})."
        )
    xp = first.xp
    dropped = None
    for field in fields:
        # geoops' pixel nodata rule (any invalid band), on the carrier's backend
        bad = invalid_pixel_mask(field, mask=_aligned_mask(mask, field, xp))
        dropped = bad if dropped is None else dropped | bad
    fields_out = tuple(xp.where(dropped, xp.nan, as_float(f.data)) for f in fields)
    return _CalculusInputs(xp, fields_out, dropped, first)


def _pixel_derivative(
    prepared: _CalculusInputs,
    field: Any,
    axis: int,
    derivative: int,
    op: Any,
    *,
    coords: Any = None,
    periodic: bool | None = None,
) -> Any:
    """One derivative of ``field`` along ``axis`` under ``op``'s ``nan_policy``.

    Per pixel step, or per unit of ``coords`` when given (uneven levels,
    times). ``periodic`` defaults to ``op.periodic_x`` on the column axis.
    """
    if periodic is None:
        periodic = getattr(op, "periodic_x", False) and axis == -1
    kw = {
        "axis": axis,
        "coords": coords,
        "derivative": derivative,
        "accuracy": op.accuracy,
        "periodic": periodic,
    }
    if op.nan_policy == "adaptive":
        return adaptive_difference(field, mask=prepared.dropped, **kw)
    out = difference(field, **kw)
    return (
        out
        if prepared.dropped is None
        else prepared.xp.where(prepared.dropped, prepared.xp.nan, out)
    )


def _aligned_mask(mask: Any, gt: GeoArray, xp: Any) -> Any:
    """``mask`` as booleans aligned to ``gt``'s dims: by name for a carrier.

    A `GeoArray` mask's dims must be among the field's; each missing dim
    becomes a size-1 axis, so a ``(time, y, x)`` mask drops whole pixels of
    a ``(time, band, y, x)`` field frame by frame. A plain array broadcasts
    from the right, as NumPy does (an ``(H, W)`` mask on any field).
    """
    data = _mask_data(mask, xp)
    if data is None or not isinstance(mask, GeoArray):
        return data
    extra = [d for d in mask.dims if d not in gt.dims]
    if extra:
        raise ValueError(
            f"the mask has dims {extra} the field lacks; its dims are "
            f"{mask.dims}, the field's {gt.dims}"
        )
    present = [d for d in gt.dims if d in mask.dims]
    data = xp.permute_dims(data, tuple(mask.dims.index(d) for d in present))
    for axis, dim in enumerate(gt.dims):
        if dim not in mask.dims:
            data = xp.expand_dims(data, axis=axis)
    return data


def _mask_data(mask: Any, xp: Any) -> Any:
    """The boolean array of a mask carrier (``True`` drops), or ``None``."""
    if mask is None:
        return None
    reject_geotensor(mask, "Gradient2D")
    data = mask.data if isinstance(mask, GeoArray) else mask
    data = data if hasattr(data, "dtype") else np.asarray(data)
    return data if data.dtype == bool else xp.astype(data, xp.bool)


def _map_axes(gt: GeoArray, d_row: Any, d_col: Any) -> tuple[Any, Any]:
    """``(∂f/∂y, ∂f/∂x)`` in the CRS's axes (metres on a geographic CRS)."""
    d_y, d_x = _jacobian_axes(gt, d_row, d_col)
    metric = _geographic_metric(gt)
    if metric is None:
        return d_y, d_x
    return d_y / (metric.meridional * metric.per_unit), d_x / (
        metric.parallel * metric.per_unit
    )


def _jacobian_axes(gt: GeoArray, d_row: Any, d_col: Any) -> tuple[Any, Any]:
    """Pixel derivatives to ``(∂f/∂y, ∂f/∂x)`` per CRS unit, through the Jacobian."""
    a, b, _, d, e, _ = (gt.transform[k] for k in range(6))
    xp = gt.xp

    def times(coeff: Any, value: Any) -> Any:
        # a zero Jacobian entry must not pull in the other axis's NaN (0 * nan)
        return xp.where(coeff == 0, 0.0, coeff * value)

    det = a * e - b * d
    d_x = (times(e, d_col) - times(d, d_row)) / det
    d_y = (times(a, d_row) - times(b, d_col)) / det
    return d_y, d_x


class _Metric(NamedTuple):
    """The ellipsoid's metric at each pixel centre of a geographic carrier."""

    lat: Any  # radians, (H, W)
    meridional: Any  # M(φ), metres per radian north
    parallel: Any  # N(φ) cos φ, metres per radian east
    prime_vertical: Any  # N(φ)
    e2: float  # first eccentricity squared
    per_unit: float  # radians per CRS angular unit


def _geographic_metric(gt: GeoArray) -> _Metric | None:
    """`_Metric` of a geographic ``gt`` (``None`` for a projected or CRS-less one)."""
    crs = None if gt.crs is None else CRS.from_user_input(gt.crs)
    if crs is None or not crs.is_geographic:
        return None
    _, _, _, d, e, f0 = (gt.transform[k] for k in range(6))
    xp = gt.xp
    # radians per CRS angular unit: degrees for EPSG:4326, grads for EPSG:4807
    per_unit = crs.axis_info[0].unit_conversion_factor
    height, width = gt.shape[-2:]
    rows = xp.arange(height, dtype=xp.float64)[:, None] + 0.5
    cols = xp.arange(width, dtype=xp.float64)[None, :] + 0.5
    lat = (d * cols + e * rows + f0) * per_unit
    ellipsoid = crs.ellipsoid
    semi_major = ellipsoid.semi_major_metre
    e2 = 1.0 - (ellipsoid.semi_minor_metre / semi_major) ** 2
    w = xp.sqrt(1.0 - e2 * xp.sin(lat) ** 2)
    prime_vertical = semi_major / w
    return _Metric(
        lat=lat,
        meridional=semi_major * (1.0 - e2) / w**3,
        parallel=prime_vertical * xp.cos(lat),
        prime_vertical=prime_vertical,
        e2=e2,
        per_unit=per_unit,
    )


class InterpAt(Operator):
    """H(x): a grid read at the positions of points, as an operator.

    `geoops.geom.interp_at` in a pipeline: ``InterpAt()(grid, points)``
    returns a `geoarray.GeoPoints` with the grid's values at the points
    (bilinear or nearest), ``valid=False`` and NaN off the grid or on
    nodata, and 0 on padded points so a masked cost stays finite. The
    points are the second positional input, so a `pipekit_ops.Graph` wires
    them from their own `Input`. Unlike the function, the operator never
    moves a NumPy grid to JAX for JAX points: pipekit refuses mixed
    backends, so call ``grid.to_jax()`` first.

    The declared coupling (spatial, reach 1) is bilinear's; ``"nearest"``
    reads one pixel, so for it the declaration is an upper bound.

    ``plan(grid, points)`` returns the functax plan H the operator reads
    with: ``H(y)`` on the grid flattened to ``(..., N)`` gives the values at
    the points, and ``H.adjoint(r)`` (or ``H.operator().transpose()``) sends
    point residuals back onto the grid, Hᵀ r. The operator builds a plan
    once per (grid, points) on concrete inputs and reuses it.

    Args:
        method: ``"bilinear"`` (blends the four pixels around each point)
            or ``"nearest"``.
        along: The dim a per-point ``frame`` index selects; ``frame`` is
            the optional third input.

    Example:
        >>> import numpy as np
        >>> from geoarray import GeoArray, GeoPoints
        >>> import geoops as gz
        >>> t = (1.0, 0.0, 0.0, 0.0, -1.0, 4.0)
        >>> g = GeoArray(np.arange(16.0).reshape(4, 4), t, None, dims="y x")
        >>> p = GeoPoints(np.zeros(1), xy=np.array([[1.0, 3.0]]), dims="obs", crs=None)
        >>> gz.InterpAt()(g, p).data.tolist()
        [2.5]
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy", "jax")
    # each value blends the 2 x 2 pixels around its point
    coupling: ClassVar[Coupling] = Coupling(
        couples={"space"}, reach=1, kind="conversion"
    )
    _terminal: ClassVar[bool] = True

    def __init__(
        self,
        *,
        method: Literal["bilinear", "nearest"] = "bilinear",
        along: str = "time",
    ) -> None:
        if method not in ("bilinear", "nearest"):
            raise ValueError(
                f"InterpAt.method is 'bilinear' or 'nearest', got {method!r}"
            )
        self.method = method
        self.along = along
        # runtime only: the plans of the last few (grid, points), not config
        self._plans: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    _MAX_PLANS: ClassVar[int] = 16

    def plan(self, grid: GeoArray, points: GeoPoints) -> Any:
        """H, the functax plan this operator reads ``grid`` at ``points`` with.

        f̂ = H y for y the grid flattened row-major to ``(..., N)``, N = H·W,
        with NaN at points off the grid; ``plan.adjoint(r)`` is Hᵀ r, and
        ``plan.operator()`` is H as an (M, N) lineax operator (its
        ``transpose()`` is (N, M)). Padded or non-finite points read
        nothing. The nodata rule is the operator's, not the plan's: calling
        the operator also masks points that read nodata.

        Built once per (grid, points) and cached (the 16 most recent) when
        both are concrete and it is built outside a trace; under ``jit`` it
        is built in the trace and not kept. A plan
        on a NumPy grid is built in JAX's 64-bit mode and holds float64
        weights, so apply it with ``jax_enable_x64`` on.

        Args:
            grid: The carrier ``(..., y, x)``; only its grid matters.
            points: Where to read, in ``grid``'s CRS.

        Returns:
            A ``functax.interp.Plan`` with M = ``points.size`` rows.

        Raises:
            ImportError: functax's plans are missing (the ``[interp]`` extra).

        Example:
            >>> import numpy as np
            >>> from geoarray import GeoArray, GeoPoints
            >>> import geoops as gz
            >>> t = (1.0, 0.0, 0.0, 0.0, -1.0, 4.0)
            >>> g = GeoArray(np.arange(16.0).reshape(4, 4), t, None, dims="y x")
            >>> p = GeoPoints(np.zeros(1), xy=np.array([[1.0, 3.0]]), dims="obs", crs=None)
            >>> H = gz.InterpAt().plan(g, p)  # (1, 16)
            >>> np.asarray(H(g.data.reshape(-1))).tolist()  # doctest: +SKIP
            [2.5]
        """
        self._check_inputs(grid, points)
        check_args(grid, points, self.method)
        interp = functax_module("interp", feature="geoops.geom.InterpAt.plan")
        import jax  # functax_module has checked that the [interp] extra is in

        # the key reads the positions and validity on the host: concrete only
        inputs = (grid.transform, points.xy, points.valid)
        concrete = not any(is_traced(leaf) for leaf in inputs)
        key = self._plan_key(grid, points) if concrete else None
        if key is not None and key in self._plans:
            self._plans.move_to_end(key)
            return self._plans[key]
        host = grid.backend == "numpy" and backend_of(points.xy) != "jax"
        with x64("geoops.geom.InterpAt.plan") if host else nullcontext():
            plan = plan_at(interp, grid, points, self.method)
        # inside a trace even concrete inputs give a plan of tracers, which
        # must not outlive it: keep only plans whose leaves are all concrete
        leaves = jax.tree_util.tree_leaves(plan)
        if key is not None and not any(is_traced(leaf) for leaf in leaves):
            self._plans[key] = plan
            while len(self._plans) > self._MAX_PLANS:
                self._plans.popitem(last=False)
        return plan

    def _plan_key(self, grid: GeoArray, points: GeoPoints) -> tuple[Any, ...]:
        """What a plan depends on: the grid and the positions and validity."""
        xy = np.asarray(points.xy)
        valid = None if points.valid is None else np.asarray(points.valid).tobytes()
        return (grid.grid, xy.shape, xy.dtype.str, xy.tobytes(), valid)

    @staticmethod
    def _check_inputs(grid: Any, points: Any) -> None:
        require_geoarray(grid, "InterpAt")
        reject_geotensor(points, "InterpAt")
        if not isinstance(points, GeoPoints):
            raise TypeError(
                f"InterpAt reads a grid at a geoarray.GeoPoints, "
                f"got {type(points).__name__}"
            )

    def _apply(self, grid: GeoArray, points: GeoPoints, frame: Any = None) -> GeoPoints:
        plan = self.plan(grid, points)
        return interp_with_plan(
            grid, points, self.method, frame=frame, along=self.along, plan=plan
        )


class ToEllipsoidal(Operator):
    """Orthometric heights to heights above the WGS84 ellipsoid: h = H + N_g.

    A DEM such as the Copernicus DEM gives heights H above a geoid (EGM2008,
    EPSG:3855); SAR and other sensor geometry needs heights h above the
    WGS84 ellipsoid. The geoid undulation N_g(λ, φ), tens of metres, is read
    at every pixel centre from PROJ's geoid grid through pyproj and added to
    every band and frame.

    The carrier says which geoid its heights are above: ``attrs["vertical"]``
    is a `geoarray.coords.Vertical` with ``kind="height"``, metres,
    ``positive="up"`` and a ``datum`` (``"EGM2008"`` or ``"EGM96"``). A DEM
    with no datum is refused rather than guessed. The output is on the same
    grid with the same other attrs and coordinates, and its ``vertical`` has
    ``datum="WGS84"``; a DEM already labelled ``"WGS84"`` is returned as it
    is. Nodata pixels keep the fill.

    PROJ must have the geoid grid (EGM2008: ``us_nga_egm08_25.tif``):
    install it with ``projsync``, put it in a PROJ data directory, or turn on
    PROJ's network access (``PROJ_NETWORK=ON``). Without it PROJ would return
    the heights unchanged, so the operator raises instead.

    Args:
        geoid: The geoid the heights are above (``"EGM2008"``, ``"EGM96"``,
            any case). ``None`` takes it from the carrier's datum; otherwise
            it must agree with it.

    Raises:
        TypeError: The input is not a `GeoArray`.
        ValueError: The carrier has no vertical datum, describes something
            other than heights in metres positive up, disagrees with
            ``geoid``, or names a geoid without a grid here; a pixel falls
            outside the geoid grid.
        RuntimeError: PROJ does not have the geoid grid.

    Example:
        >>> from geoarray.coords import Vertical
        >>> import geoops as gz
        >>> # a Copernicus DEM tile, heights above EGM2008 (EPSG:3855)
        >>> egm = Vertical(kind="height", units="m", positive="up", datum="EGM2008")
        >>> dem = dem.with_attrs(vertical=egm)  # doctest: +SKIP
        >>> h = gz.geom.ToEllipsoidal()(dem)  # doctest: +SKIP
        >>> h.attrs["vertical"].datum  # doctest: +SKIP
        'WGS84'
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    coupling: ClassVar[Coupling] = Coupling()

    def __init__(self, *, geoid: str | None = None) -> None:
        self.geoid = geoid

    def _apply(self, gt: GeoArray) -> GeoArray:
        gt = require_geoarray(gt, "ToEllipsoidal")
        vertical = gt.attrs.get("vertical")
        if not isinstance(vertical, Vertical) or vertical.datum is None:
            raise ValueError(
                "ToEllipsoidal: the carrier has no vertical datum; set "
                "attrs['vertical'] to a geoarray.coords.Vertical(kind='height', "
                "units='m', positive='up', datum='EGM2008') naming the geoid its "
                "heights are above"
            )
        if (vertical.kind, vertical.units, vertical.positive) != ("height", "m", "up"):
            raise ValueError(
                "ToEllipsoidal: converts heights in metres, positive up; the "
                f"carrier's vertical is {vertical!r}"
            )
        datum = vertical.datum.upper()
        if datum == ELLIPSOID_DATUM:
            return gt
        if self.geoid is not None and self.geoid.upper() != datum:
            raise ValueError(
                f"ToEllipsoidal: geoid={self.geoid!r} but the carrier's heights "
                f"are above {vertical.datum!r}"
            )
        if datum not in GEOID_CRS:
            raise ValueError(
                f"ToEllipsoidal: the datum {vertical.datum!r} is not a geoid with a "
                f"grid here ({sorted(GEOID_CRS)})"
            )
        if gt.crs is None:
            raise ValueError("ToEllipsoidal: the carrier has no CRS")
        rows, cols = np.indices((gt.height, gt.width))
        x, y = pixel_xy(gt, rows, cols)
        lonlat = CRS.from_user_input("EPSG:4326")
        if CRS.from_user_input(gt.crs) != lonlat:
            from pyproj import Transformer

            to_lonlat = Transformer.from_crs(gt.crs, lonlat, always_xy=True)
            x, y = to_lonlat.transform(x, y)
        # N_g(λ, φ) at every pixel centre, (H, W)
        undulation = geoid_undulation(np.asarray(x), np.asarray(y), datum)
        heights = as_float(np.asarray(gt.data))
        invalid = invalid_values(gt)
        # h = H + N_g on every band and frame; nodata keeps the fill
        out = np.where(invalid, heights, heights + undulation).astype(heights.dtype)
        ellipsoidal = Vertical(
            kind="height", units="m", positive="up", datum=ELLIPSOID_DATUM
        )
        return wrap_like(gt, out, attrs=gt.attrs.set(vertical=ellipsoidal))


#: The bands of `TerrainCorrect`'s output, by ``flatten`` and ``masks``.
_TERRAIN_BANDS = ("local_incidence", "layover_shadow_mask")


class TerrainCorrect(Operator):
    """A Sentinel-1 GRD scene in radar geometry to γ⁰ on a DEM's grid.

    ```
    # Shapes: N_ℓ × N_j radar pixels; H × W DEM cells

    correct = TerrainCorrect(dem=dem, annotation=annotation, calibration=calibration)
    # γ⁰_T = H (β⁰ ⊙ Hᵀ n ⊘ Hᵀ w), w = a ⊙ cos θ_loc ⊘ A_β
    out = correct(swath)  # (N_ℓ, N_j) DN -> (3, H, W): γ⁰_T, θ_loc, bitmask
    ```

    The recipe of the SAR geocoding design (geostack
    ``docs/design/sar_geocoding.md``, §8 to §10): the DEM's heights become
    ellipsoidal (`ToEllipsoidal`), each DEM cell's centre an ECEF target
    (geophysix), its radar line and column the zero-Doppler solution
    (`radiomax.sar.radar_coordinates`), and those positions one plan H from
    the radar grid to the DEM cells (`coordinate_plan`). Each DEM cell is a
    facet whose corners are the means of the cells that share them, so the
    facets are the DEM's own cells. Its area aₖ and local incidence θ_loc
    (`radiomax.sar.facet_area`, `local_angles`) give the area it shows the
    radar, aₖ cos θ_loc (`radiomax.sar.gamma_area`), and the adjoint Hᵀ
    spreads it over the radar pixels: A_γ, Small's (2011) normalisation
    area, in units of the radar pixel's own area A_β. The same adjoint also
    spreads each facet's signed footprint n in radar pixels (from its
    corners' radar coordinates; negative where layover folds it over), which
    sums to 1 wherever the facets tile the radar grid once. γ⁰_T reads
    β⁰ Hᵀ n / Hᵀ w back by H: the ratio cancels the aliasing of point-sampled
    facets on the radar grid and the partial cover at the DEM's edge, so on
    flat ground it is β⁰ tan θ to about 10⁻⁵ at any DEM spacing. With ``flatten=False`` the output is σ⁰ from the product's
    calibration, read by H with no terrain normalisation.

    Shadow and layover come from profiles along each radar line: its
    pixels' ground positions (the swath's lat and lon), the DEM's height
    there, and each sample's slant range and look angle
    (`radiomax.sar.profile_masks`). The flagged samples mark the radar
    pixels they are imaged into, and the DEM cells read those through H.
    Facets in shadow add no area to A_γ, so the profiles run whenever
    ``flatten`` or ``masks`` is set. The bitmask follows ISCE3 and OPERA:
    1 shadow, 2 layover, 3 both.

    The output is a `GeoArray` on the DEM's grid with bands ``gamma0`` (or
    ``sigma0``), ``local_incidence`` (degrees) and, with ``masks=True``,
    ``layover_shadow_mask`` (0 to 3, as float). Its fill is NaN, written
    where the DEM has no height, a cell falls off the image, or a radar
    pixel it reads is nodata (DN equal to the swath's fill).

    Requirements and limits:

    - Terrain is resolved at the facets: by default (``upsample=None``)
      each DEM cell is split into the fewest facets, interpolated
      bilinearly, that are no larger than the radar grid's finer ground
      spacing (Small 2011 likewise upsamples the DEM), and a cell's value is
      the mean of its facets'. A 1 arc-second DEM (about 31 m) against
      10 m GRD pixels is split 4 × 4.
    - A shadow cast from terrain off the DEM, nearer the sensor, is not
      seen. Give the DEM a margin around the area wanted, and crop it off.
    - Only the radar window the DEM covers is read, and every array over
      the facets is held at once (float64, ``upsample²`` facets per DEM
      cell, and the corners' radar coordinates besides), so a full scene is
      corrected DEM tile by DEM tile, each tile with a margin.
    - Sentinel-1's sub-pixel corrections (bistatic delay, Doppler shift of
      the range, solid Earth tides) are left out, as in
      `radiomax.sar.radar_coordinates`, and so is thermal-noise removal.

    Args:
        dem: The DEM, a single-band `GeoArray` of heights in metres whose
            ``attrs["vertical"]`` names their datum (as `ToEllipsoidal`
            requires; a ``"WGS84"`` DEM is used as it is). Its fill is
            nodata.
        annotation: The scene's geometry, a
            `geoproducts.sentinel1.S1Annotation` or any object with its
            fields (orbit state vectors, line timing, ground spacing,
            slant-to-ground polynomials).
        calibration: The scene's calibration tables at every pixel, a
            `geoproducts.sentinel1.S1Calibration` or any object with
            ``beta0`` and ``sigma0`` arrays of the image's shape.
        scheme: The plan's interpolation, a `coordinate_plan` scheme name
            (``"linear"``, ``"nearest"``, ``"cubic"``, ...).
        flatten: γ⁰_T (Small's terrain flattening) when true; σ⁰ geocoded
            when false.
        masks: Whether to add the layover and shadow bitmask band.
        upsample: Facets per DEM cell along each axis, or ``None`` for the
            smallest factor that makes them no larger than the radar
            grid's finer ground spacing.

    Raises:
        TypeError: The input is not a `geoarray.GeoSwath`, or the DEM is not
            a `GeoArray`.
        ValueError: ``upsample`` is below 1, the swath is not one
            ``(row, col)`` image, the DEM has
            more than one band or no vertical datum, or a calibration table
            does not match the image.
        ImportError: Without the ``[interp]`` extra (functax).

    References:
        Small (2011), Flattening gamma: radiometric terrain correction for
        SAR imagery, *IEEE TGRS* 49(8), 3081–3093,
        doi:10.1109/TGRS.2011.2120616.

    Example:
        >>> import geoproducts
        >>> import geoops as gz
        >>> annotation, swath, calibration = geoproducts.sentinel1.read_grd(
        ...     "S1A_IW_GRDH_1SDV_….SAFE", pol="VV"
        ... )  # doctest: +SKIP
        >>> correct = gz.geom.TerrainCorrect(
        ...     dem=dem, annotation=annotation, calibration=calibration
        ... )  # doctest: +SKIP
        >>> out = correct(swath)  # doctest: +SKIP
        >>> out.attrs["band_names"]  # doctest: +SKIP
        ('gamma0', 'local_incidence', 'layover_shadow_mask')
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # radar pixels geocoded onto the DEM's grid
    coupling: ClassVar[Coupling] = Coupling(
        couples={"space"}, reach=None, kind="conversion"
    )
    # holds a raster and the scene's records
    forbid_in_yaml = True

    def __init__(
        self,
        *,
        dem: GeoArray,
        annotation: Any,
        calibration: Any,
        scheme: str = "linear",
        flatten: bool = True,
        masks: bool = True,
        upsample: int | None = None,
    ) -> None:
        self.dem = dem
        self.annotation = annotation
        self.calibration = calibration
        self.scheme = scheme
        self.flatten = flatten
        self.masks = masks
        self.upsample = upsample

    def _apply(self, swath: geoarray.GeoSwath) -> GeoArray:
        dem = require_geoarray(self.dem, "TerrainCorrect", arg="dem")
        if not isinstance(swath, geoarray.GeoSwath):
            raise TypeError(
                "TerrainCorrect expects a geoarray.GeoSwath of DN in radar "
                f"geometry; got {type(swath).__name__}"
            )
        dn = np.asarray(swath.data)
        if dn.ndim != 2 or np.ndim(swath.lat) != 2:
            raise ValueError(
                "TerrainCorrect corrects one (row, col) image; got a swath of "
                f"shape {dn.shape}"
            )
        table = "beta0" if self.flatten else "sigma0"
        if np.shape(getattr(self.calibration, table)) != dn.shape:
            raise ValueError(
                f"TerrainCorrect: calibration.{table} is "
                f"{np.shape(getattr(self.calibration, table))} but the image is "
                f"{dn.shape}"
            )
        if (dem.ndim == 3 and dem.shape[0] != 1) or dem.ndim not in (2, 3):
            raise ValueError(
                f"TerrainCorrect: the DEM is one band of heights; got {dem.shape}"
            )
        ellipsoidal = ToEllipsoidal()(dem)
        heights = as_float(np.asarray(ellipsoidal.data)).reshape(dem.shape[-2:])
        heights = np.where(
            invalid_values(ellipsoidal).reshape(heights.shape), np.nan, heights
        ).astype(np.float64)
        products = terrain_correct(
            dn,
            np.asarray(swath.lat),
            np.asarray(swath.lon),
            heights,
            ellipsoidal.transform,
            ellipsoidal.crs,
            self.annotation,
            self.calibration,
            dn_fill=swath.fill_value,
            scheme=self.scheme,
            flatten=self.flatten,
            masks=self.masks,
            upsample=self.upsample,
        )
        bands = [products.value, products.local_incidence]
        names = ["gamma0" if self.flatten else "sigma0", _TERRAIN_BANDS[0]]
        if products.mask is not None:
            bands.append(products.mask)
            names.append(_TERRAIN_BANDS[1])
        attrs = {k: v for k, v in swath.attrs.items() if k != "units"}
        return wrap_like(
            ellipsoidal,
            np.stack(bands),
            fill_value=np.nan,
            attrs=attrs,
            band_names=names,
            dims=("band", "y", "x"),
        )
