"""Carrier-aware compositing operators for co-registered GeoArrays.

All composites are N-ary reducers: they take their inputs as positional
arguments, ``op(f1, f2, ...)``, so they wire into a ``pipekit_ops.Graph`` as
``op(Input("a"), Input("b"))``, or as one sequence, ``op([f1, f2])``
(the multi-input convention, see ``docs/operators/concepts.md``). They are
metadata-independent per-pixel reductions, so they accept plain
``np.ndarray`` frames as well as GeoArrays.
The frame-sequence composites (:class:`MedianComposite`,
:class:`MaxNDVIComposite`) also accept a single ``(T, C, H, W)`` time
stack -- a GeoArray with dims ``("time", "band", "y", "x")`` -- which is
reduced over its time axis and rewrapped like ``stack.isel(time=0)``.
Grid checks (transform / CRS equality) apply only to frames that carry
georeferencing; plain arrays fall back to shape-equality checks. The
output carrier follows the first frame.

Nodata is judged *per frame* with :func:`geoops._src.valid.valid_pixels`
(non-finite values, or the frame's ``fill_value``, in any band):
an invalid frame never contributes to a reduction, a score or a
selection at that pixel, and pixels invalid in every frame come out
holding the output's fill value. Composites carry the frames' values, so
they keep the first frame's ``fill_value`` -- switching to
``NaN`` when integer frames are averaged into float (see
:func:`geoops._src.valid.carried_fill`) and using ``NaN`` when the first
frame has none. Auxiliary outputs follow their own meaning: contributor
counts declare ``fill_value=0`` (a pixel no frame covers has
count ``0``), float scores use ``NaN``, and the frame-index map of
:class:`MaxNDVIComposite` uses ``-1`` (``0`` is a valid frame index).

Multi-source fusion: :class:`StackMatched` and :class:`BlendMatched` are
the siblings of the temporal composites for a *matched tuple* of tensors
from different sources (same grid, typically aligned by a
``geoops.geom.coregister`` operator first) rather than a temporal stack
of one sensor. "Matched" means matched *grids*, not a matched filter.

The per-pixel maths lives in :mod:`geoops.compositing._src.array`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from geoarray import GeoArray
from jaxtyping import Bool, Float, Shaped
from pipekit_ops import Operator

from geoops._src.bands import (
    BandRef,
    concat_band_attrs,
    resolve_band,
    resolve_bands,
    strip_band_attrs,
)
from geoops._src.coupling import Coupling
from geoops._src.geo import (
    reject_geotensor,
    require_geoarray,
    require_grid_match,
)
from geoops._src.shape import gather_inputs
from geoops._src.signature import without
from geoops._src.valid import (
    carried_fill,
    invalid_values,
    is_fill,
    restore_fill,
    valid_pixels,
)
from geoops._src.wrap import wrap_like
from geoops.compositing._src.array import (
    BlendMethod,
    NanPolicy,
    SceneMetric,
    bap_scores,
    blend_weighted,
    broadcast_frame_valid,
    cloud_distance_score,
    doy_score,
    mask_frames,
    mean_composite,
    median_composite,
    opacity_score,
    scene_distance,
    take_by_spatial_index,
    view_angle_score,
)
from geoops.indices._src.array import ndvi


def _validate_nan_policy(nan_policy: str) -> NanPolicy:
    if nan_policy not in {"ignore", "propagate"}:
        raise ValueError("nan_policy must be 'ignore' or 'propagate'.")
    return nan_policy  # type: ignore[return-value]


def _as_frames(frames: tuple[Any, ...], name: str) -> Sequence[GeoArray | np.ndarray]:
    """Accept frames as arguments, one sequence, or one ``(T, C, H, W)`` stack.

    Several positional frames, or one list / tuple of them, are the
    frames. A single carrier argument is a time stack: a GeoArray stack
    (dims ``time, band, y, x``) is split into its ``g.isel(time=t)``
    frames, which keep its transform, CRS, fill
    value and attrs, so the composite is rewrapped like frame 0. A plain
    ndarray stack (``(T, C, H, W)``, or ``(T, H, W)`` for single-band
    frames) is split along axis 0. A 2-D / 3-D GeoArray is not a time
    stack (its leading axis is bands) and is rejected. A georeader
    ``GeoTensor`` (as the stack or as a frame) raises ``TypeError``.
    """
    for frame in frames:
        reject_geotensor(frame, name)
    if len(frames) != 1 or not isinstance(frames[0], np.ndarray | GeoArray):
        gathered = gather_inputs(frames, name)
        for frame in gathered:
            reject_geotensor(frame, name)
        return gathered
    stack = frames[0]
    georeferenced = isinstance(stack, GeoArray)
    if georeferenced and stack.ndim == 4:
        return [stack.isel(time=t) for t in range(stack.shape[0])]
    if not georeferenced and stack.ndim in (3, 4):
        return list(stack)
    raise ValueError(
        f"{name} takes co-registered frames (as arguments or one sequence) or "
        f"a (T, C, H, W) time stack; got a {stack.ndim}-D "
        f"{'GeoArray' if georeferenced else 'array'} of shape {stack.shape}"
    )


def _require_frames(
    frames: Sequence[GeoArray | np.ndarray], name: str
) -> GeoArray | np.ndarray:
    if not frames:
        raise ValueError(f"{name}: at least one frame is required for compositing.")
    base = frames[0]
    for idx, frame in enumerate(frames[1:], start=1):
        # Full shape and exact affine: a per-pixel reduction over misaligned
        # grids (or mismatched band counts) silently produces garbage.
        require_grid_match(
            base, frame, name, names=("frame 0", f"frame {idx}"), spatial_only=False
        )
    return base


def _stack_frames(
    frames: Sequence[GeoArray | np.ndarray], name: str
) -> tuple[GeoArray | np.ndarray, np.ndarray]:
    base = _require_frames(frames, name)
    return base, np.stack([np.asarray(frame) for frame in frames], axis=0)


def _frame_validity(
    frames: Sequence[GeoArray | np.ndarray],
) -> Bool[np.ndarray, "t h w"]:
    """Per-frame ``(T, H, W)`` validity; each frame judged by its own fill.

    A ``(T, C, H, W)`` / ``(T, H, W)`` array carrier passed whole is judged
    against its own ``fill_value`` (slicing a frame out of it could
    drop the fill); a sequence is judged frame by frame.
    """
    if isinstance(frames, np.ndarray | GeoArray):
        invalid = invalid_values(frames)
        if invalid.ndim > 3:
            invalid = invalid.any(axis=tuple(range(1, invalid.ndim - 2)))
        return ~invalid
    return np.stack([valid_pixels(frame) for frame in frames], axis=0)


def _mask_array(
    mask: Any, target_shape: tuple[int, ...]
) -> Bool[np.ndarray, "*dims h w"]:
    mask_arr = np.asarray(mask, dtype=bool)
    spatial_shape = target_shape[-2:]
    if mask_arr.shape == spatial_shape:
        return np.broadcast_to(mask_arr, target_shape)
    if mask_arr.shape == (1, *spatial_shape):
        # For 2-D targets, a (1, H, W) mask is spatially equivalent to (H, W);
        # squeeze before broadcasting so we don't try to add a leading axis to
        # a 2-D target.
        squeezed = mask_arr[0]
        return np.broadcast_to(squeezed, target_shape)
    if mask_arr.shape == target_shape:
        return mask_arr
    raise ValueError(
        "Cloud masks must have spatial shape (H, W), (1, H, W), or match the "
        "GeoArray shape; got "
        f"{mask_arr.shape}, expected compatible with {target_shape}."
    )


def _require_pairs(
    pairs: Sequence[tuple[GeoArray | np.ndarray, Any]], name: str
) -> tuple[GeoArray | np.ndarray, np.ndarray, np.ndarray]:
    frames = [scene for scene, _ in pairs]
    base, stack = _stack_frames(frames, name)
    for idx, (_, mask) in enumerate(pairs):
        if isinstance(mask, GeoArray):
            require_grid_match(base, mask, name, names=("frame 0", f"cloud mask {idx}"))
    masks = np.stack([_mask_array(mask, base.shape) for _, mask in pairs], axis=0)
    return base, stack, masks


def _metadata_value(
    metadata: Mapping[str, Any], *names: str, default: Any = None
) -> Any:
    for name in names:
        if name in metadata:
            return metadata[name]
    return default


def _score_array(
    value: Any, spatial_shape: tuple[int, int]
) -> Float[np.ndarray, "h w"]:
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape == ():
        return np.full(spatial_shape, float(arr), dtype=np.float32)
    if arr.shape == spatial_shape:
        return arr
    if arr.shape == (1, *spatial_shape):
        return arr[0]
    raise ValueError(
        f"Score metadata must be scalar, (H, W), or (1, H, W); got {arr.shape}."
    )


class MedianComposite(Operator):
    """Per-pixel median across a stack of co-registered GeoArrays.

    Called as ``op(f1, f2, ...)``, ``op([f1, f2, ...])`` or ``op(stack)``
    with a ``(T, C, H, W)`` time stack; every frame must share the first
    frame's grid and full shape (``ValueError`` otherwise).

    Metadata-independent: frames may also be plain ``np.ndarray`` maps, in
    which case the outputs are plain arrays and the grid check reduces to
    shape equality. Nodata frame-pixels (non-finite or the frame's fill)
    are treated like NaN; pixels invalid in every frame hold the output fill.

    Args:
        nan_policy: ``"ignore"`` skips NaN / nodata samples with
            ``np.nanmedian``; ``"propagate"`` uses ``np.median`` so any
            nodata sample makes the pixel NaN.
        return_count: When true, also return a carrier with the number
            of valid contributors per output pixel.
            The output is then a tuple, so the operator is terminal
            (last step only) in a ``Sequential``.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    coupling: ClassVar[Coupling] = Coupling(
        couples={"time"}, effects={"time": "reduce"}
    )

    def __init__(
        self, *, nan_policy: NanPolicy = "ignore", return_count: bool = False
    ) -> None:
        self.nan_policy = _validate_nan_policy(nan_policy)
        self.return_count = return_count

    @property
    def _terminal(self) -> bool:  # ty: ignore[invalid-attribute-override]
        """A tuple output breaks carrier-in / carrier-out (last step only)."""
        return self.return_count

    def compute_output_signature(self, input_signature: Any) -> Any:
        """One frame from a ``time`` stack; unknown for frames passed one by one."""
        names = {n for n, _ in getattr(input_signature, "dims", ())}
        return without(input_signature, "time") if "time" in names else None

    def _apply(
        self, *frames: GeoArray | np.ndarray | Sequence[GeoArray | np.ndarray]
    ) -> GeoArray | np.ndarray | tuple[GeoArray | np.ndarray, GeoArray | np.ndarray]:
        name = type(self).__name__
        frames = _as_frames(frames, name)
        base, stack = _stack_frames(frames, name)
        valid = _frame_validity(frames)
        masked = mask_frames(stack, valid)
        # All-nodata pixels come out NaN; they get the output fill below.
        values = median_composite(masked, nan_policy=self.nan_policy)
        fill = carried_fill(base, values.dtype)
        values = restore_fill(values, valid.any(axis=0), fill)
        out = wrap_like(base, values, fill_value=fill)
        if not self.return_count:
            return out
        count = np.sum(~np.isnan(masked), axis=0).astype(np.int64)
        return out, wrap_like(base, count, fill_value=0)


class MaxNDVIComposite(Operator):
    """Pick the frame with maximum NDVI per pixel and return its band values.

    Called like :class:`MedianComposite` (frames as arguments, one
    sequence, or a ``(T, C, H, W)`` stack). Inputs must be multi-band
    (``(C, H, W)``); 2-D GeoArrays raise because NDVI needs distinct red
    and NIR bands. Nodata frame-pixels (non-finite or the frame's fill in
    any band) never win the selection. Pixels with
    no valid NDVI in any frame hold the first frame's
    ``fill_value`` (``NaN`` for float inputs without one), so the
    output dtype is the input dtype.

    The per-pixel math is metadata-independent, so plain ``np.ndarray``
    frames are accepted when ``red`` / ``nir`` are integer indices; named
    band references need GeoArray ``attrs`` and raise ``TypeError`` for
    plain arrays.

    Args:
        red: Red band reference — integer band index or a band name
            resolved against the first frame's attrs.
        nir: NIR band reference, same conventions as ``red``.
        return_index: When true, also return a carrier holding the
            selected frame index per pixel (``int64``; ``-1``, the
            declared ``fill_value``, where no frame is valid).
            The output is then a tuple, so the operator is terminal
            (last step only) in a ``Sequential``.
        eps: Stabiliser added to the NDVI denominator.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # NDVI across bands, then the best frame per pixel
    coupling: ClassVar[Coupling] = Coupling(
        couples={"band", "time"}, effects={"time": "reduce"}
    )

    def __init__(
        self,
        *,
        red: BandRef,
        nir: BandRef,
        return_index: bool = False,
        eps: float = 1e-10,
    ) -> None:
        self.red = red
        self.nir = nir
        self.return_index = return_index
        self.eps = eps

    @property
    def _terminal(self) -> bool:  # ty: ignore[invalid-attribute-override]
        """A tuple output breaks carrier-in / carrier-out (last step only)."""
        return self.return_index

    def compute_output_signature(self, input_signature: Any) -> Any:
        """One frame from a ``time`` stack; unknown for frames passed one by one."""
        names = {n for n, _ in getattr(input_signature, "dims", ())}
        return without(input_signature, "time") if "time" in names else None

    def _apply(
        self, *frames: GeoArray | np.ndarray | Sequence[GeoArray | np.ndarray]
    ) -> GeoArray | np.ndarray | tuple[GeoArray | np.ndarray, GeoArray | np.ndarray]:
        name = type(self).__name__
        frames = _as_frames(frames, name)
        base, stack = _stack_frames(frames, name)
        # NDVI needs distinct red/nir bands; 2-D GeoArrays don't have a
        # band axis and would silently broadcast `:, red_idx, ...` into
        # nonsense. Fail loudly.
        if base.ndim < 3:
            raise ValueError(
                "MaxNDVIComposite requires multi-band GeoArrays (C, H, W); "
                f"got shape {base.shape}."
            )
        if (isinstance(self.red, str) or isinstance(self.nir, str)) and not isinstance(
            base, GeoArray
        ):
            raise TypeError(
                "MaxNDVIComposite with named band references requires "
                "GeoArray inputs carrying band-name attrs; got a plain "
                "array. Pass integer band indices instead."
            )
        red_idx = resolve_band(base, self.red)
        nir_idx = resolve_band(base, self.nir)
        if red_idx == nir_idx:
            raise ValueError(
                "MaxNDVIComposite requires distinct red and NIR bands; both "
                f"resolved to band index {red_idx} (red={self.red!r}, "
                f"nir={self.nir!r})."
            )
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi_map = ndvi(
                np.take(stack, nir_idx, axis=1),
                np.take(stack, red_idx, axis=1),
                eps=self.eps,
            )
        # A nodata frame (e.g. -9999 in both bands -> NDVI 0) must never win.
        frame_valid = _frame_validity(frames)
        scores = np.where(np.isnan(ndvi_map) | ~frame_valid, -np.inf, ndvi_map)
        index = np.argmax(scores, axis=0)
        values = take_by_spatial_index(stack, index)
        all_invalid = np.all(~np.isfinite(scores), axis=0)
        fill = carried_fill(base, values.dtype)
        if np.any(all_invalid):
            if np.issubdtype(values.dtype, np.floating):
                values = restore_fill(values, ~all_invalid, fill)
            else:
                # Integer / unsigned inputs can't carry NaN. Fall back to the
                # input's fill_value so the dtype is preserved.
                if fill is None:
                    raise ValueError(
                        "MaxNDVIComposite: all NDVI scores are invalid for "
                        "some pixels and the integer-dtype input carries no "
                        "fill_value to mark them; use a GeoArray "
                        "with fill_value or float frames."
                    )
                values[..., all_invalid] = fill
        out = wrap_like(base, values, fill_value=fill)
        if not self.return_index:
            return out
        # Frame 0 is a real index, so pixels no frame covers are -1.
        index = np.where(all_invalid, -1, index).astype(np.int64)
        return out, wrap_like(base, index, fill_value=-1)


class CloudFreeComposite(Operator):
    """Per-pixel mean over frames where the cloud mask is false.

    Consumes ``(frame, cloud_mask)`` pairs as positional arguments,
    ``op((f1, m1), (f2, m2))``, or one sequence of them; masks may have
    spatial shape ``(H, W)``, ``(1, H, W)``, or match the frame shape
    exactly, and a georeferenced mask must share the frames' grid. Pixels
    with fewer than ``min_valid`` clear contributors come out as NaN.
    Nodata frame-pixels (non-finite or the frame's fill) never contribute;
    pixels invalid in every frame hold the output fill value.
    Metadata-independent: plain ``np.ndarray`` frames are accepted and
    yield plain-array outputs.

    Args:
        nan_policy: ``"ignore"`` (default) also drops NaN samples from
            clear pixels; ``"propagate"`` lets NaNs poison the mean.
        min_valid: Minimum number of clear contributors per pixel;
            pixels below the threshold are NaN. Must be at least 1.
        return_count: When true, also return a carrier with the number
            of clear contributors per pixel (``int64``).
            The output is then a tuple, so the operator is terminal
            (last step only) in a ``Sequential``.

    Raises:
        ValueError: If ``min_valid`` is below 1.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # mean over the clear frames
    coupling: ClassVar[Coupling] = Coupling(
        couples={"time"}, effects={"time": "reduce"}
    )

    def __init__(
        self,
        *,
        nan_policy: NanPolicy = "ignore",
        min_valid: int = 1,
        return_count: bool = False,
    ) -> None:
        if min_valid < 1:
            raise ValueError("min_valid must be at least 1.")
        self.nan_policy = _validate_nan_policy(nan_policy)
        self.min_valid = min_valid
        self.return_count = return_count

    @property
    def _terminal(self) -> bool:  # ty: ignore[invalid-attribute-override]
        """A tuple output breaks carrier-in / carrier-out (last step only)."""
        return self.return_count

    def compute_output_signature(self, input_signature: Any) -> Any:
        """One frame from a ``time`` stack; unknown for frames passed one by one."""
        names = {n for n, _ in getattr(input_signature, "dims", ())}
        return without(input_signature, "time") if "time" in names else None

    def _apply(
        self, *pairs: tuple[GeoArray | np.ndarray, Any]
    ) -> GeoArray | np.ndarray | tuple[GeoArray | np.ndarray, GeoArray | np.ndarray]:
        name = type(self).__name__
        pairs = gather_inputs(pairs, name, pairs=True)
        base, stack, cloudy = _require_pairs(pairs, name)
        frame_valid = _frame_validity([scene for scene, _ in pairs])
        values, count = mean_composite(
            mask_frames(stack, frame_valid),
            ~cloudy,
            min_valid=self.min_valid,
            nan_policy=self.nan_policy,
        )
        fill = carried_fill(base, values.dtype)
        values = restore_fill(values, frame_valid.any(axis=0), fill)
        out = wrap_like(base, values, fill_value=fill)
        if not self.return_count:
            return out
        return out, wrap_like(base, count.astype(np.int64), fill_value=0)


class BAPComposite(Operator):
    """Best Available Pixel compositing from quality-score metadata.

    Each frame-pixel gets a weighted sum of per-criterion scores in
    ``[0, 1]`` and the highest-scoring valid frame wins (Griffiths et al.,
    2013; White et al., 2014):

        S = w_view · S_view + w_recency · S_doy
            + w_cloud · S_cloud + w_opacity · S_opacity

    Metadata may give precomputed ``view_angle_score``, ``recency_score``,
    ``cloud_distance_score`` and ``opacity_score`` values, or the raw
    values the scores are built from:

    * ``doy`` / ``day_of_year`` → Gaussian of the *circular* DOY distance
      (Griffiths et al.), so late December is close to early January::

          Δ = |doy − target_doy| mod 365,   d = min(Δ, 365 − Δ)
          S_doy = exp(−½ · (d / σ_doy)²)

    * ``view_angle`` (view zenith angle, degrees; sign ignored)::

          S_view = exp(−½ · (θ / σ_θ)²)

    * ``cloud_distance`` (distance to the nearest cloud / shadow, in the
      unit of ``cloud_distance_req``, e.g. pixels) → Griffiths et al.
      eq. 2 sigmoid::

          S_cloud = 1 / (1 + exp(−k · (min(D, D_req) − (D_req − D_min) / 2)))

    * ``opacity`` (unitless atmospheric opacity τ, e.g. LEDAPS
      ``atmos_opacity``) → White et al. (2014) ramp::

          S_opacity = clip((τ_high − τ) / (τ_high − τ_low), 0, 1)

    Missing raw values default to the best case (``doy = target_doy``,
    ``view_angle = 0``, ``opacity = 0``), except ``cloud_distance``, which
    defaults to ``0`` (next to a cloud). Every score lies in ``[0, 1]``, so
    raw and precomputed values may be mixed across frames. Each value may
    be a scalar or a per-pixel array. Frames may be GeoArrays or plain
    ``np.ndarray`` maps (the scores live in the metadata dicts, not in
    geo-metadata). A nodata frame-pixel (non-finite or the frame's fill)
    or a NaN score is never selected; pixels with no valid frame hold the
    output fill value (also in the score output). Griffiths et al. also
    score acquisition year and sensor; those have no raw input here.

    Args:
        target_doy: Day of year (1-366) the DOY score is centred on.
        w_view_angle: Weight of the view-angle score.
        w_recency: Weight of the DOY score.
        w_cloud_distance: Weight of the cloud-distance score.
        w_opacity: Weight of the opacity score.
        doy_sigma: ``σ_doy``, width of the DOY Gaussian in days. Default
            ``30`` (a scene 30 days off target scores e^(−½) ≈ 0.61).
        view_angle_sigma: ``σ_θ``, width of the view-angle Gaussian in
            degrees. Default ``15`` (7.5°, the Landsat swath edge, scores
            ≈ 0.88).
        cloud_distance_req: ``D_req``, distance at which the cloud
            score saturates. Default ``50`` (pixels; 1.5 km at 30 m).
        cloud_distance_min: ``D_min`` of the sigmoid. Default ``0``.
        cloud_distance_slope: Sigmoid slope ``k`` per distance unit.
            Default ``0.2``.
        opacity_low: ``τ_low``, opacity at or below which the score is 1.
            Default ``0.2``.
        opacity_high: ``τ_high``, opacity at or above which the score is
            0. Default ``0.3``.
        return_score: When true, also return a carrier holding the
            winning per-pixel score (``float32``).
            The output is then a tuple, so the operator is terminal
            (last step only) in a ``Sequential``.

    Raises:
        ValueError: If ``doy_sigma``, ``view_angle_sigma`` or
            ``cloud_distance_slope`` is not positive, or
            ``cloud_distance_req ≤ cloud_distance_min`` or
            ``opacity_high ≤ opacity_low``.

    References:
        Griffiths, P., van der Linden, S., Kuemmerle, T. & Hostert, P.
        (2013). A pixel-based Landsat compositing algorithm for large area
        land cover mapping. IEEE JSTARS 6(5), 2088-2101.

        White, J. C., Wulder, M. A., Hobart, G. W., et al. (2014).
        Pixel-based image compositing for large-area dense time series
        applications and science. Canadian Journal of Remote Sensing
        40(3), 192-212.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # per-pixel scores from metadata and the distance to clouds pick a frame
    coupling: ClassVar[Coupling] = Coupling(
        couples={"space", "time"}, effects={"time": "reduce"}, reach=None
    )

    def __init__(
        self,
        *,
        target_doy: int,
        w_view_angle: float = 0.3,
        w_recency: float = 0.4,
        w_cloud_distance: float = 0.2,
        w_opacity: float = 0.1,
        doy_sigma: float = 30.0,
        view_angle_sigma: float = 15.0,
        cloud_distance_req: float = 50.0,
        cloud_distance_min: float = 0.0,
        cloud_distance_slope: float = 0.2,
        opacity_low: float = 0.2,
        opacity_high: float = 0.3,
        return_score: bool = False,
    ) -> None:
        if min(doy_sigma, view_angle_sigma, cloud_distance_slope) <= 0:
            raise ValueError(
                "doy_sigma, view_angle_sigma and cloud_distance_slope must be positive."
            )
        if cloud_distance_req <= cloud_distance_min:
            raise ValueError("cloud_distance_req must exceed cloud_distance_min.")
        if opacity_high <= opacity_low:
            raise ValueError("opacity_high must exceed opacity_low.")
        self.target_doy = target_doy
        self.w_view_angle = w_view_angle
        self.w_recency = w_recency
        self.w_cloud_distance = w_cloud_distance
        self.w_opacity = w_opacity
        self.doy_sigma = doy_sigma
        self.view_angle_sigma = view_angle_sigma
        self.cloud_distance_req = cloud_distance_req
        self.cloud_distance_min = cloud_distance_min
        self.cloud_distance_slope = cloud_distance_slope
        self.opacity_low = opacity_low
        self.opacity_high = opacity_high
        self.return_score = return_score

    @property
    def _terminal(self) -> bool:  # ty: ignore[invalid-attribute-override]
        """A tuple output breaks carrier-in / carrier-out (last step only)."""
        return self.return_score

    def _frame_scores(
        self, metadata: Mapping[str, Any], spatial_shape: tuple[int, int]
    ) -> Float[np.ndarray, "4 h w"]:
        """Stack one frame's (view, DOY, cloud-distance, opacity) scores."""

        def raw(*names: str, default: float) -> Float[np.ndarray, "h w"]:
            value = _metadata_value(metadata, *names, default=default)
            return _score_array(value, spatial_shape)

        view = _metadata_value(metadata, "view_angle_score")
        if view is None:
            view = view_angle_score(
                raw("view_angle", default=0.0), self.view_angle_sigma
            )
        recency = _metadata_value(metadata, "recency_score")
        if recency is None:
            recency = doy_score(
                raw("doy", "day_of_year", default=float(self.target_doy)),
                self.target_doy,
                self.doy_sigma,
            )
        cloud = _metadata_value(metadata, "cloud_distance_score")
        if cloud is None:
            cloud = cloud_distance_score(
                raw("cloud_distance", default=0.0),
                d_req=self.cloud_distance_req,
                d_min=self.cloud_distance_min,
                slope=self.cloud_distance_slope,
            )
        opacity = _metadata_value(metadata, "opacity_score")
        if opacity is None:
            opacity = opacity_score(
                raw("opacity", default=0.0),
                low=self.opacity_low,
                high=self.opacity_high,
            )
        return np.stack(
            [_score_array(s, spatial_shape) for s in (view, recency, cloud, opacity)]
        )

    def compute_output_signature(self, input_signature: Any) -> Any:
        """One frame from a ``time`` stack; unknown for frames passed one by one."""
        names = {n for n, _ in getattr(input_signature, "dims", ())}
        return without(input_signature, "time") if "time" in names else None

    def _apply(
        self, *pairs: tuple[GeoArray | np.ndarray, Mapping[str, Any]]
    ) -> GeoArray | np.ndarray | tuple[GeoArray | np.ndarray, GeoArray | np.ndarray]:
        name = type(self).__name__
        pairs = gather_inputs(pairs, name, pairs=True)
        frames = [scene for scene, _ in pairs]
        base, stack = _stack_frames(frames, name)
        spatial_shape = base.shape[-2:]
        # (T, 4, H, W): view, DOY, cloud-distance, opacity score per frame.
        scores = np.stack(
            [self._frame_scores(metadata, spatial_shape) for _, metadata in pairs]
        )
        weights = np.array(
            [self.w_view_angle, self.w_recency, self.w_cloud_distance, self.w_opacity],
            dtype=np.float32,
        )
        score_stack = bap_scores(scores, weights)
        # A nodata frame-pixel (or a NaN score) must never win the argmax.
        frame_valid = _frame_validity(frames)
        score_stack = np.where(
            frame_valid & ~np.isnan(score_stack), score_stack, -np.inf
        ).astype(np.float32, copy=False)
        index = np.argmax(score_stack, axis=0)
        any_valid = np.isfinite(score_stack).any(axis=0)
        values = take_by_spatial_index(stack, index)
        fill = carried_fill(base, values.dtype)
        values = restore_fill(values, any_valid, fill)
        out = wrap_like(base, values, fill_value=fill)
        if not self.return_score:
            return out
        best_score = np.take_along_axis(score_stack, index[None, ...], axis=0)[0]
        best_score = restore_fill(best_score, any_valid, np.nan)
        return out, wrap_like(base, best_score, fill_value=np.nan)


class MinCloudComposite(Operator):
    """Pick each pixel from the scene with the lowest *global* cloud coverage.

    For every pixel, the selected frame is the one with the smallest
    scene-wide cloud fraction among those where the pixel is clear. Pixels
    cloudy in every frame fall back to the globally least-cloudy frame so
    the output is a complete composite. Nodata frame-pixels (non-finite or
    the frame's fill) are never picked and do not count towards a scene's
    cloud fraction; pixels invalid in every frame hold the output fill.

    This is a coarse cloud-aware composite, not a per-pixel
    cloud-distance composite — frames are ranked by their overall cloud
    coverage rather than by distance-to-nearest-cloud at each pixel. Use
    :class:`BAPComposite` with per-pixel ``cloud_distance`` metadata when
    that finer granularity is needed.

    Metadata-independent: plain ``np.ndarray`` frames are accepted and
    yield plain-array outputs.

    Args:
        return_count: When true, also return a carrier with the number
            of clear contributors per pixel (``int64``).
            The output is then a tuple, so the operator is terminal
            (last step only) in a ``Sequential``.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # the frame with the lowest cloud fraction over the scene
    coupling: ClassVar[Coupling] = Coupling(
        couples={"space", "time"}, effects={"time": "reduce"}, reach=None
    )

    def __init__(self, *, return_count: bool = False) -> None:
        self.return_count = return_count

    @property
    def _terminal(self) -> bool:  # ty: ignore[invalid-attribute-override]
        """A tuple output breaks carrier-in / carrier-out (last step only)."""
        return self.return_count

    def compute_output_signature(self, input_signature: Any) -> Any:
        """One frame from a ``time`` stack; unknown for frames passed one by one."""
        names = {n for n, _ in getattr(input_signature, "dims", ())}
        return without(input_signature, "time") if "time" in names else None

    def _apply(
        self, *pairs: tuple[GeoArray | np.ndarray, Any]
    ) -> GeoArray | np.ndarray | tuple[GeoArray | np.ndarray, GeoArray | np.ndarray]:
        name = type(self).__name__
        pairs = gather_inputs(pairs, name, pairs=True)
        base, stack, cloudy = _require_pairs(pairs, name)
        valid = broadcast_frame_valid(
            _frame_validity([scene for scene, _ in pairs]), cloudy.shape
        )
        clear = ~cloudy & valid
        # Scene-wide cloud fraction over each frame's *valid* pixels only; a
        # frame with no valid pixel counts as fully cloudy.
        n_valid = valid.reshape((valid.shape[0], -1)).sum(axis=1)
        n_cloudy = (cloudy & valid).reshape((valid.shape[0], -1)).sum(axis=1)
        cloud_coverage = np.where(
            n_valid > 0, n_cloudy / np.maximum(n_valid, 1), 1.0
        ).reshape((-1, *([1] * (clear.ndim - 1))))
        # Clear pixels win; cloudy-but-valid pixels fall back to the least
        # cloudy valid frame (the +2 keeps them behind every clear option);
        # nodata frame-pixels are never picked.
        costs = np.where(
            clear, cloud_coverage, np.where(valid, cloud_coverage + 2.0, np.inf)
        )
        index = np.argmin(costs, axis=0)
        values = take_by_spatial_index(stack, index)
        fill = carried_fill(base, values.dtype)
        values = restore_fill(values, valid.any(axis=0), fill)
        out = wrap_like(base, values, fill_value=fill)
        if not self.return_count:
            return out
        count = np.sum(clear, axis=0).astype(np.int64)
        return out, wrap_like(base, count, fill_value=0)


class SelectReferenceScene(Operator):
    r"""Choose the reference pass for a multi-pass methane retrieval.

    A multi-pass retrieval (MBMP, SBMP) reads methane from the change
    between two passes, so any change of the *surface* looks like a plume.
    Among the earlier passes :math:`t` at most ``window_days`` before the
    target, this keeps those clear enough and picks the most similar one:

    .. math::

        t^\star = \arg\min_{t:\, |\Omega_t \cap \Omega_0| / N
            \,\ge\, c_\mathrm{min}} d(t),

    with :math:`\Omega_t` the clear, valid pixels of pass :math:`t`,
    :math:`\Omega_0` those of the target, :math:`N` the number of pixels
    and :math:`d` :func:`~geoops.compositing.scene_distance` over ``bands``.

    Called as ``op(target, candidates, cloud_masks)`` or
    ``op(target, candidates, cloud_masks, target_cloud_mask)``:

    * ``target``: one ``(1, C, H, W)`` GeoArray of top-of-atmosphere
      reflectance with its time as the ``time`` coordinate
      (`geoarray.coords.TimeAxis`), e.g. ``stack.isel(time=[-1])``;
    * ``candidates``: a ``(T, C, H, W)`` stack on the same grid with its
      times, e.g. from `geocatalog.load`. Passes at or after the target's
      time are listed but never chosen;
    * ``cloud_masks``: ``(T, H, W)`` or ``(T, 1, H, W)``, True on cloud (the
      package polarity, as :mod:`geoops.qa` returns them);
    * ``target_cloud_mask``: ``(H, W)`` or with leading singleton axes.

    Register the candidates to the target first (:class:`~geoops.geom.PhaseAlign`):
    a shift of a fraction of a pixel lowers the similarity as a changed
    surface does.

    Returns ``(reference, ranking)``, so the operator is terminal (last step
    only) in a ``Sequential``. ``reference`` is the chosen pass as a
    ``(1, C, H, W)`` GeoArray with its time. ``ranking`` is a DataFrame of
    every candidate, best first and the ineligible last, with the columns
    ``candidate`` (position in the stack), ``time``, ``days_before``,
    ``clear_fraction``, ``distance`` and ``eligible``; its ``attrs`` hold
    the settings.

    Args:
        window_days: Largest age of a reference, in days.
        min_clear_fraction: Least share of the grid clear and valid in both
            scenes, in ``[0, 1]``.
        bands: Bands to compare: those where methane does not absorb, e.g.
            the visible and SWIR1 bands of Sentinel-2
            (``["B02", "B03", "B04", "B11"]``). Leave SWIR2 out, or a plume
            in either scene drives the choice.
        metric: ``"correlation"`` (default) or ``"nrmse"``, the misfit left
            after the retrieval's own scale factor.

    Raises:
        ValueError: A setting is out of range, or on the call, the grids or
            band counts of the inputs do not fit, a time is missing, or no
            candidate is eligible.

    Examples:
        >>> select = SelectReferenceScene(
        ...     window_days=60,
        ...     min_clear_fraction=0.7,
        ...     bands=["B02", "B03", "B04", "B11"],
        ... )
        >>> reference, ranking = select(target, passes, clouds)  # doctest: +SKIP

    References:
        Varon, D. J., et al. (2021). High-frequency monitoring of anomalous
        methane point sources with multispectral Sentinel-2 satellite
        observations. Atmos. Meas. Tech., 14, 2771-2785.
        doi:10.5194/amt-14-2771-2021 (the retrieval and its reference pass).

        Irakulis-Loitxate, I., et al. (2022). Satellites detect abatable
        super-emissions in one of the world's largest methane hotspot
        regions. Environ. Sci. Technol., 56(4), 2143-2152.
        doi:10.1021/acs.est.1c04873.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # statistics over every pixel of the compared bands pick one pass
    coupling: ClassVar[Coupling] = Coupling(
        couples={"band", "space", "time"}, effects={"time": "select"}, reach=None
    )
    _terminal: ClassVar[bool] = True

    def __init__(
        self,
        *,
        window_days: float,
        min_clear_fraction: float,
        bands: Sequence[BandRef],
        metric: SceneMetric = "correlation",
    ) -> None:
        if window_days <= 0:
            raise ValueError("SelectReferenceScene: `window_days` must be positive")
        if not 0 <= min_clear_fraction <= 1:
            raise ValueError(
                "SelectReferenceScene: `min_clear_fraction` must be in [0, 1]"
            )
        if len(bands) == 0:
            raise ValueError("SelectReferenceScene: `bands` must not be empty")
        if metric not in ("correlation", "nrmse"):
            raise ValueError(
                "SelectReferenceScene: `metric` must be 'correlation' or 'nrmse'; "
                f"got {metric!r}"
            )
        self.window_days = window_days
        self.min_clear_fraction = min_clear_fraction
        self.bands = list(bands)
        self.metric = metric

    def _apply(
        self,
        target: GeoArray,
        candidates: GeoArray,
        cloud_masks: GeoArray | np.ndarray,
        target_cloud_mask: GeoArray | np.ndarray | None = None,
    ) -> tuple[GeoArray, pd.DataFrame]:
        name = type(self).__name__
        target_times = _scene_times(target, name, "target")
        times = _scene_times(candidates, name, "candidates")
        if len(target_times) != 1:
            raise ValueError(
                f"{name}: the target is one scene; got {len(target_times)}"
            )
        require_grid_match(target, candidates, name, names=("target", "candidates"))
        cloudy = _cloud_stack(cloud_masks, candidates, name, "cloud_masks")
        clear = np.asarray(candidates.valid_mask(keep_time=True)) & ~cloudy
        clear &= np.asarray(target.valid_mask())
        if target_cloud_mask is not None:
            clear &= ~_cloud_stack(target_cloud_mask, target, name, "target_cloud_mask")

        r_0 = np.asarray(target)[0, resolve_bands(target, self.bands)]
        r_t = np.asarray(candidates)[:, resolve_bands(candidates, self.bands)]
        days = (target_times[0] - times) / np.timedelta64(1, "D")
        fraction = clear.mean(axis=(1, 2))
        distance = np.array(
            [
                scene_distance(scene, r_0, mask, metric=self.metric)
                for scene, mask in zip(r_t, clear, strict=True)
            ]
        )
        ranking = pd.DataFrame(
            {
                "candidate": np.arange(len(times)),
                "time": times,
                "days_before": days,
                "clear_fraction": fraction,
                "distance": distance,
                "eligible": (days > 0)
                & (days <= self.window_days)
                & (fraction >= self.min_clear_fraction)
                & np.isfinite(distance),
            }
        ).sort_values(
            ["eligible", "distance"], ascending=[False, True], ignore_index=True
        )
        ranking.attrs = self.get_config()
        if not ranking["eligible"].any():
            raise ValueError(
                f"{name}: none of the {len(times)} candidates is within "
                f"{self.window_days} days before the target and at least "
                f"{self.min_clear_fraction:.0%} clear in both scenes:\n{ranking.to_string()}"
            )
        return candidates.isel(time=[int(ranking["candidate"][0])]), ranking


def _scene_times(x: Any, name: str, arg: str) -> np.ndarray:
    """The ``time`` coordinate of a ``(T, C, H, W)`` stack, as ``datetime64``."""
    x = require_geoarray(x, name, arg=arg)
    times = x.labels("time") if x.ndim == 4 and "time" in x.dims else None
    if times is None:
        raise ValueError(
            f"{name} needs {arg} as a (T, C, H, W) stack with a time coordinate "
            f"(geoarray.coords.TimeAxis); got dims {x.dims}, shape {x.shape}"
        )
    return np.asarray(times, dtype="datetime64[ns]")


def _cloud_stack(
    mask: Any, scenes: GeoArray, name: str, arg: str
) -> Bool[np.ndarray, "t h w"]:
    """A cloud mask as one boolean ``(H, W)`` map per scene of ``scenes``."""
    require_grid_match(scenes, mask, name, names=("scenes", arg))
    n, _, height, width = scenes.shape
    values = np.asarray(mask, dtype=bool)
    if values.size != n * height * width:
        raise ValueError(
            f"{name}: {arg} needs one (H, W) map for each of the {n} scenes; "
            f"got shape {values.shape}"
        )
    return values.reshape(n, height, width)


def _normalize_to_sequence(
    tensors: tuple[Any, ...],
    order: list[str] | None,
    name: str,
    *,
    pairs: bool = False,
) -> tuple[list[Any], list[str] | None]:
    """Accept positional tensors, one Sequence, or one Mapping.

    Returns a parallel sequence + names (``None`` unless a Mapping).

    When the input is a Mapping, ``order`` (if given) **must cover
    every key** — missing names raise, extra names raise. This is
    strict by design: silently dropping a key that's present in the
    input would mask configuration drift (e.g. a new source added to
    `MatchedPatch.members` without updating the stack config). Users
    who genuinely want a subset should slice the input dict before
    passing it in.

    A sequence input ignores ``order`` (no key→pos mapping to apply).
    """
    if len(tensors) == 1 and isinstance(tensors[0], Mapping):
        tensors = tensors[0]
        if order is not None:
            order_set = set(order)
            input_set = set(tensors)
            missing = sorted(order_set - input_set)
            extra = sorted(input_set - order_set)
            if missing or extra:
                msgs = []
                if missing:
                    msgs.append(f"missing from input: {missing!r}")
                if extra:
                    msgs.append(f"extra in input but not in order: {extra!r}")
                raise KeyError(
                    "StackMatched.order must cover every input key exactly; "
                    + "; ".join(msgs)
                    + ". Slice the input dict first if you want a subset."
                )
            ordered = [tensors[k] for k in order]
            return ordered, list(order)
        return list(tensors.values()), list(tensors.keys())
    return gather_inputs(tensors, name, pairs=pairs, split_stack=True), None


def _as_band_first(
    values: Shaped[np.ndarray, "*bands h w"],
) -> Shaped[np.ndarray, "c h w"]:
    """Promote ``(H, W)`` to ``(1, H, W)``; leave ``(C, H, W)`` alone."""
    if values.ndim == 2:
        return values[None, :, :]
    if values.ndim == 3:
        return values
    raise ValueError(
        "StackMatched expects 2-D (H, W) or 3-D (C, H, W) tensors; "
        f"got ndim={values.ndim}."
    )


def _translate_fills(
    stacked: Shaped[np.ndarray, "c h w"],
    seq: Sequence[GeoArray | np.ndarray],
    arrays: Sequence[np.ndarray],
    out_fill: object,
) -> Shaped[np.ndarray, "c h w"]:
    """Rewrite each input's nodata pixels to the output fill, in its own bands.

    The output keeps the first input's ``fill_value`` (``NaN``
    when concatenation promotes integer bands to float); an input
    with a different fill would otherwise leave nodata that the output's
    fill no longer marks. When the output fill cannot be represented in
    the concatenated dtype, the input's values are left untouched.
    """
    offset = 0
    for tensor, arr in zip(seq, arrays, strict=True):
        n = arr.shape[0]
        valid = valid_pixels(tensor)
        block = stacked[offset : offset + n]
        if not valid.all() and not is_fill(block[:, ~valid], out_fill).all():
            with contextlib.suppress(ValueError):
                stacked[offset : offset + n] = restore_fill(block, valid, out_fill)
        offset += n
    return stacked


class StackMatched(Operator):
    """Concatenate aligned tensors along the band axis.

    Inputs are positional, ``op(a, b, ...)`` -- so the operator wires into
    a ``pipekit_ops.Graph`` as ``StackMatched()(Input("a"), Input("b"))`` --
    or one ``Sequence[GeoArray]`` or ``Mapping[str, GeoArray]`` --
    typical when called on `MatchedPatch.members` -- or one ``(T, C, H, W)``
    stack whose frames are the inputs. All inputs must share spatial shape,
    transform, and CRS; the per-tensor band count may differ. Plain
    ``np.ndarray`` inputs are also accepted (the concatenation itself is
    metadata-free); grid verification then degrades to spatial-shape
    equality and the output carrier follows the first input.

    Args:
        order: When the input is a Mapping, this list fixes the
            stacking order. Must cover every key of the input
            mapping **exactly** — extra or missing names raise. (If
            you want a subset, slice the input dict before passing
            it in; this avoids silently dropping a key the user
            forgot to update.) Ignored for Sequence inputs.

    Examples:
        >>> import geoops as gz
        >>> stack = gz.compositing.StackMatched(order=["modis", "s2"])
        >>> fused = stack({"modis": modis_chip, "s2": s2_chip_aligned})
        >>> fused.shape  # (modis_bands + s2_bands, H, W)
        (5, 256, 256)

    Notes:
        Per-band attrs (``band_names``, ``descriptions``, ``wavelengths``,
        ...) are concatenated in stacking order when every input carries
        them; a key missing from any input is dropped. Other attrs follow
        the first input. NaN-fill padding on grid mismatch is not
        implemented; the operator requires strict grid
        equality. Pre-coregister with
        ``geoops.geom.coregister.RasterToRasterLike`` if the
        inputs aren't already on the same grid. Nodata pixels of each
        input (non-finite or that input's fill) are rewritten to the
        output's fill (the first input's ``fill_value``) in that
        input's bands, when the output dtype can represent it.

        Where :func:`geoarray.concatenate` applies (3-D GeoArray inputs
        with equal fills and no nodata pixels) the output matches it. The
        operator does not delegate to it because ``concatenate`` refuses
        2-D inputs and plain arrays, and leaves each input's nodata
        pixels as they are.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # the N inputs joined along the band axis
    coupling: ClassVar[Coupling] = Coupling(effects={"band": "join"})

    def __init__(
        self,
        *,
        order: list[str] | None = None,
    ) -> None:
        self.order = list(order) if order is not None else None

    def _apply(
        self,
        *tensors: GeoArray
        | np.ndarray
        | Sequence[GeoArray | np.ndarray]
        | Mapping[str, GeoArray | np.ndarray],
    ) -> GeoArray | np.ndarray:
        seq, _names = _normalize_to_sequence(tensors, self.order, "StackMatched")
        if not seq:
            raise ValueError("StackMatched requires at least one input tensor.")

        # Validate grids exactly — silent affine drift on a per-pixel
        # fused stack is a real bug source; we'd rather fail loudly
        # than emit subtly misregistered output.
        base = seq[0]
        for idx, frame in enumerate(seq[1:], start=1):
            require_grid_match(
                base, frame, "StackMatched", names=("input 0", f"input {idx}")
            )

        arrays = [_as_band_first(np.asarray(t)) for t in seq]
        stacked = np.concatenate(arrays, axis=0)
        fill = carried_fill(base, stacked.dtype)
        stacked = _translate_fills(stacked, seq, arrays, fill)
        attrs = strip_band_attrs(getattr(base, "attrs", None))
        attrs.update(
            concat_band_attrs(
                [getattr(t, "attrs", None) for t in seq],
                [arr.shape[0] for arr in arrays],
            )
        )
        return wrap_like(base, stacked, fill_value=fill, attrs=attrs)


class BlendMatched(Operator):
    """Weighted mean across N aligned tensors.

    Three blending modes:

    * ``"mean"`` — equal-weight average across all inputs. Best for
      ensemble-style fusion where every source is equally trustworthy.
    * ``"weighted_mean"`` — per-source scalar weights from
      ``self.weights``. Useful when one source is known to be
      higher-quality (e.g. ground-truth vs satellite).
    * ``"ivw"`` — inverse-variance weighting. Each input is weighted by
      ``1 / variance``, so noisier sources contribute less. Each input is
      then a ``(tensor, variance)`` pair, the variance an array of the
      tensor's full or spatial shape:
      ``BlendMatched(method="ivw")((a, var_a), (b, var_b))``.

    Inputs are positional, ``op(a, b, ...)`` -- so the operator wires into
    a ``pipekit_ops.Graph`` as ``BlendMatched()(Input("a"), Input("b"))`` --
    or one sequence or mapping of them, or one ``(T, C, H, W)`` stack whose
    frames are the inputs.

    `nan_policy` controls per-pixel NaN handling:

    * ``"ignore"`` — exclude NaN samples from the blend; the
      surviving weights renormalise. If every input is NaN at a pixel,
      the output is NaN.
    * ``"propagate"`` — any NaN at a pixel poisons the output pixel.

    Nodata pixels of each input (non-finite, or that input's
    ``fill_value``, in any band) are treated as NaN; pixels that
    are nodata in every input hold the output fill: the first input's
    ``fill_value``, or ``NaN`` when it has none or is an integer
    input blended into float (see :func:`geoops._src.valid.carried_fill`).

    All inputs must share spatial shape, transform, and CRS. The
    band axis must also be uniform (use `StackMatched` if you want
    cross-source band concatenation; `BlendMatched` is the per-pixel
    averaging counterpart). Plain ``np.ndarray`` inputs are also
    accepted (the blend is metadata-free per-pixel math); grid
    verification then degrades to shape equality and the output
    carrier follows the first input.

    When the input is a ``Mapping``, the per-source order used by
    ``weighted_mean`` follows the mapping's iteration order (insertion
    order on dicts), and ``weights`` are zipped positionally against it
    — pass an ``OrderedDict`` or positional inputs if you need a stable,
    explicit pairing.

    Args:
        method: One of ``"mean"`` / ``"weighted_mean"`` / ``"ivw"``.
        weights: Per-source scalar weights. Required when
            ``method="weighted_mean"``; must be ``None`` for the other
            methods (passing weights with another method raises).
            Length must equal the number of input tensors at call time.
        nan_policy: ``"ignore"`` (default) or ``"propagate"``.
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # weighted mean over the N inputs (time is the N-ary axis, OC-Q5)
    coupling: ClassVar[Coupling] = Coupling(
        couples={"time"}, effects={"time": "reduce"}
    )

    def __init__(
        self,
        *,
        method: BlendMethod = "mean",
        weights: list[float] | None = None,
        nan_policy: NanPolicy = "ignore",
    ) -> None:
        if method not in {"mean", "weighted_mean", "ivw"}:
            raise ValueError(
                f"BlendMatched.method must be 'mean', 'weighted_mean', or "
                f"'ivw'; got {method!r}"
            )
        if nan_policy not in {"ignore", "propagate"}:
            raise ValueError(
                f"BlendMatched.nan_policy must be 'ignore' or 'propagate'; "
                f"got {nan_policy!r}"
            )
        if method == "weighted_mean" and weights is None:
            raise ValueError("BlendMatched(method='weighted_mean') requires `weights`.")
        if method != "weighted_mean" and weights is not None:
            raise ValueError(
                "BlendMatched `weights` only applies to "
                "method='weighted_mean'. For per-pixel variance "
                "weighting use method='ivw' with (tensor, variance) inputs."
            )
        self.method = method
        self.weights = list(weights) if weights is not None else None
        self.nan_policy = nan_policy

    def _apply(
        self,
        *tensors: Any,
    ) -> GeoArray | np.ndarray:
        seq, _names = _normalize_to_sequence(
            tensors, None, "BlendMatched", pairs=self.method == "ivw"
        )
        if not seq:
            raise ValueError("BlendMatched requires at least one input tensor.")
        is_pair = [isinstance(t, tuple) and len(t) == 2 for t in seq]
        variances: list[Any] | None = None
        if self.method == "ivw":
            if not all(is_pair):
                raise ValueError(
                    "BlendMatched(method='ivw') takes (tensor, variance) pairs "
                    "(one variance array per source, same spatial shape as "
                    "the data)."
                )
            variances = [var for _, var in seq]
            seq = [tensor for tensor, _ in seq]
        elif any(is_pair):
            raise ValueError(
                "BlendMatched: (tensor, variance) pairs are only accepted when "
                f"method='ivw'; got method={self.method!r}."
            )

        # Strict grid + band-shape validation. BlendMatched is a
        # per-pixel reduction across inputs, so any shape difference
        # would mean we're averaging different physical quantities.
        base = seq[0]
        for idx, frame in enumerate(seq[1:], start=1):
            require_grid_match(
                base, frame, "BlendMatched", names=("input 0", f"input {idx}")
            )
            if frame.shape != base.shape:
                raise ValueError(
                    "BlendMatched inputs must share full shape (including "
                    f"band axis); input 0 has shape {base.shape}, "
                    f"input {idx} has shape {frame.shape}."
                )

        # Stack along a new "source" axis at position 0. Shape is now
        # (N, ...spatial...) for 2-D or (N, C, H, W) for 3-D. Each input's
        # nodata pixels (non-finite or its own fill) become NaN in every
        # band, so the NaN policy below excludes / propagates them.
        stack = np.stack([np.asarray(t).astype(np.float64) for t in seq], axis=0)
        source_valid = np.stack([valid_pixels(t) for t in seq], axis=0)
        if not source_valid.all():
            per_source = source_valid[:, None] if stack.ndim == 4 else source_valid
            stack[~np.broadcast_to(per_source, stack.shape)] = np.nan

        # Build the per-source weight broadcastable to `stack`.
        if variances is not None:
            var_list = variances
            # Each variance must be either a full-shape array matching
            # the data or a spatial-only (H, W) array that broadcasts
            # against the band axis. Validate shape explicitly so a
            # silent broadcast can't hide a mis-shaped variance.
            var_arrays: list[np.ndarray] = []
            spatial_shape = base.shape[-2:]
            for i, v in enumerate(var_list):
                arr = np.asarray(v, dtype=np.float64)
                if arr.shape != base.shape and arr.shape != spatial_shape:
                    raise ValueError(
                        f"BlendMatched(method='ivw'): variance {i} has "
                        f"shape {arr.shape}; expected {base.shape} "
                        f"(full) or {spatial_shape} (spatial-only)."
                    )
                if not np.all(np.isfinite(arr)):
                    raise ValueError(
                        f"BlendMatched(method='ivw'): variance {i} "
                        "contains non-finite values (NaN/Inf); "
                        "IVW weights are undefined."
                    )
                if np.any(arr <= 0):
                    raise ValueError(
                        f"BlendMatched(method='ivw'): variance {i} "
                        "contains non-positive values; variances must "
                        "be strictly positive."
                    )
                var_arrays.append(np.broadcast_to(arr, base.shape))
            var_stack = np.stack(var_arrays, axis=0)
            w = 1.0 / var_stack
        elif self.method == "weighted_mean":
            assert self.weights is not None  # guarded in __init__
            if len(self.weights) != len(seq):
                raise ValueError(
                    f"BlendMatched(weights=...): got {len(self.weights)} "
                    f"weights for {len(seq)} input tensors."
                )
            w_arr = np.asarray(self.weights, dtype=np.float64)
            # Keep weights as (N, 1, ..., 1) so they broadcast against
            # `stack` without materialising a full (N, *spatial) array.
            w_shape = (len(seq),) + (1,) * (stack.ndim - 1)
            w = w_arr.reshape(w_shape)
        else:  # "mean"
            w = np.ones((len(seq),) + (1,) * (stack.ndim - 1), dtype=np.float64)

        result = blend_weighted(stack, w, nan_policy=self.nan_policy)

        fill = carried_fill(base, result.dtype)
        result = restore_fill(result, source_valid.any(axis=0), fill)
        return wrap_like(base, result, fill_value=fill)


__all__ = [
    "BAPComposite",
    "BlendMatched",
    "CloudFreeComposite",
    "MaxNDVIComposite",
    "MedianComposite",
    "MinCloudComposite",
    "StackMatched",
]
