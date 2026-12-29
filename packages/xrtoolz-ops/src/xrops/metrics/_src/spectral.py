"""Spectral evaluation metrics.

Spectral metrics (``psd_*``) compare the PSD of the prediction against
the PSD of the reference and return a normalized score plus helpers to
locate the resolved-scale crossover.

Frequency-band scores (``evaluate_by_frequency_band`` /
``band_limited_rmse`` and their :class:`Operator` wrappers
:class:`FrequencyBandSkill` / :class:`BandLimitedRMSE`) implement the
band-decomposition slice of validation.md §1. Bands are specified as
``dict[str, tuple[float, float]]`` of ``{name: (low, high)}`` in the
**physical units** of the dim's coordinate (e.g. cycles/day for time,
cycles/km for spatial dims). Lat/lon coordinates whose ``units``
attribute looks like ``degrees_north`` / ``degrees_east`` are converted
to kilometres internally using a meridian-arc length of 111.195 km
per degree latitude (one degree on the IUGG mean sphere, from geophysix)
and an additional ``cos(mean_lat)`` factor for longitude — adequate for
mid-latitude mesoscale demos but the user should provide
``coord_spacing=`` overrides for high-precision work.
"""

from __future__ import annotations

import functools
import operator
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import xarray as xr
from diagnostix import skill, spectra
from functax.filter import band_pass
from geophysix.earth import SPHERE, meridian_degree_length
from scipy import ndimage

from xrops._src.operator import Operator
from xrops.transforms._src.fourier import (
    _spacing,
    _transform,
    drop_negative_frequencies,
    power_spectrum,
)
from xrops.utils._src.optional_imports import _require_optional
from xrops.utils._src.spacing import coord_spacing
from xrops.wavelets._src.wavelet import (
    _as_scale_dataarray,
    _filled,
    _validate_cwt_input,
)
from xrops.wavelets._src.wavelet_utils import (
    _scale_values,
    build_coi_mask,
    scale_to_wavenumber,
)


# one degree on the IUGG mean sphere, km
_KM_PER_DEGREE = float(meridian_degree_length(0.0, earth=SPHERE)) / 1e3
_LAT_UNITS = {
    "degrees_north",
    "degree_north",
    "degrees_n",
    "deg_n",
    "degn",
}
_LON_UNITS = {
    "degrees_east",
    "degree_east",
    "degrees_e",
    "deg_e",
    "dege",
}


# ---------- Layer-0 (xarray) ----------------------------------------------


def psd_error(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    psd_dims: Sequence[str],
    avg_dims: Sequence[str] | None = None,
    isotropic: bool = False,
    **kwargs: Any,
) -> xr.Dataset:
    """PSD of the prediction error ``pred - ref``.

    Args:
        pred: Prediction DataArray.
        ref: Reference DataArray.
        psd_dims: Dimensions over which to take the PSD.
        avg_dims: Optional dims to conditionally average out after the
            PSD (e.g. average over ``lat`` after computing the lon/time
            spectrum).
        isotropic: If ``True``, use the isotropic power spectrum.
        **kwargs: ``window`` and ``detrend``, forwarded to
            :func:`xrops.transforms.power_spectrum`.

    Returns:
        Dataset with a single ``"error"`` variable containing the
        PSD of the error.
    """
    diff = (pred - ref).rename("error")
    err = power_spectrum(diff, dim=list(psd_dims), isotropic=isotropic, **kwargs)
    err_ds = err.rename("error").to_dataset()
    if avg_dims is not None:
        err_ds = drop_negative_frequencies(err_ds, dims=avg_dims, drop=True)
    return err_ds


def psd_score(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    psd_dims: Sequence[str],
    avg_dims: Sequence[str] | None = None,
    isotropic: bool = False,
    **kwargs: Any,
) -> xr.Dataset:
    """Normalized PSD score ``1 - PSD(err) / PSD(ref)``.

    A score of ``1`` means the error has no power at that scale; ``0``
    means the error has as much power as the reference signal.

    Args:
        pred: Prediction DataArray.
        ref: Reference DataArray.
        psd_dims: Dimensions over which to take the PSD: one, two, or, with
            ``isotropic``, ``(time, y, x)`` in that order.
        avg_dims: Optional conditional-average dims applied after PSD.
        isotropic: If ``True``, use the power spectrum over the size of the
            wavenumber, ``freq_r``, of two dims; of three, over the frequency
            of the first and the ``freq_r`` of the other two.
        **kwargs: ``window`` and ``detrend``, forwarded to
            :func:`xrops.transforms.power_spectrum`.

    Returns:
        Dataset with a single ``"score"`` variable: ``diagnostix.skill``'s
        ``psd_score`` (one dim, or ``isotropic``) or ``psd_score_2d`` (two
        dims), or its ``wavenumber_frequency_psd_score`` (three), with the
        spectra averaged over ``avg_dims`` before the ratio.
        With ``avg_dims`` only the positive frequencies are kept.

    Examples:
        The shortest wavelength and period that maps of sea surface height
        resolve, in the units of the coordinates (seconds, for dates):

        ```pycon
        >>> score = psd_score(
        ...     maps, truth, psd_dims=("time", "y", "x"), isotropic=True
        ... )
        >>> resolved_scale_2d(score, space_dim="freq_r")
        ```
    """
    dims = list(psd_dims)
    if isotropic and len(dims) not in (2, 3):
        raise ValueError(
            "isotropic_power_spectrum requires exactly 2 spatial dims, with at "
            f"most the time before them; got dim={dims}."
        )
    if not isotropic and len(dims) not in (1, 2):
        raise ValueError(f"power_spectrum takes one dim or two; got dim={dims}.")
    options = {"window": kwargs.pop("window", "hann")}
    options["detrend"] = kwargs.pop("detrend", "linear")
    if kwargs:
        raise TypeError(f"psd_score got unexpected arguments {sorted(kwargs)}")
    averaged = [] if avg_dims is None else list(avg_dims)
    pred, ref = xr.broadcast(pred, ref)
    steps = [_spacing(ref, d) for d in dims]
    # the averaged axes come just before the transformed ones
    average = tuple(range(-len(averaged) - len(dims), -len(dims))) or None
    blank = np.zeros(tuple(ref.sizes[d] for d in dims))
    replace: dict[str, str]
    if isotropic and len(dims) == 3:

        def kernel(p: Any, r: Any) -> tuple[Any, ...]:
            out = skill.wavenumber_frequency_psd_score(
                p, r, steps, average=average, **options
            )
            return (out.score,)

        movie = spectra.wavenumber_frequency_spectrum(blank, steps)
        out = {f"freq_{dims[0]}": movie.frequency, "freq_r": movie.wavenumber}
        replace = {dims[0]: f"freq_{dims[0]}"}
    elif isotropic:

        def kernel(p: Any, r: Any) -> tuple[Any, ...]:
            out = skill.psd_score(p, r, steps, average=average, **options)
            return (out.score,)

        out = {"freq_r": spectra.isotropic_spectrum(blank, steps).wavenumber}
        replace = {}
    elif len(dims) == 1:

        def kernel(p: Any, r: Any) -> tuple[Any, ...]:
            out = skill.psd_score(
                p, r, steps[0], isotropic=False, average=average, **options
            )
            return (out.score,)

        out = {f"freq_{dims[0]}": spectra.power_spectrum(blank, steps[0]).wavenumber}
        replace = {dims[0]: f"freq_{dims[0]}"}
    else:

        def kernel(p: Any, r: Any) -> tuple[Any, ...]:
            out = skill.psd_score_2d(p, r, steps, average=average, **options)
            return (out.score,)

        plane = spectra.power_spectrum_2d(blank, steps)
        out = {
            f"freq_{dims[0]}": plane.wavenumber_y,
            f"freq_{dims[1]}": plane.wavenumber_x,
        }
        replace = {d: f"freq_{d}" for d in dims}
    (score,) = _transform(
        kernel,
        pred,
        ref,
        core=[*averaged, *dims],
        out=out,
        dtypes=[np.result_type(pred.dtype, ref.dtype, np.float32)],
        replace=replace,
    )
    if averaged:
        # the positive half of every frequency left, as drop_negative_frequencies
        positive = [score[d] > 0.0 for d in score.dims]
        score = score.where(functools.reduce(operator.and_, positive), drop=True)
    return score.rename(None).to_dataset(name="score")


def psd_ratio(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    dim: str = "lon",
    avg_dims: Sequence[str] = ("time", "lat"),
    **kwargs: Any,
) -> xr.DataArray:
    """The energy of a map over that of the truth, at each wavenumber.

    R(κ) = PSD(η̂)(κ) / PSD(η)(κ), of spectra averaged over ``avg_dims`` first.
    Beside a low :func:`psd_score` it says what went wrong: a ratio below 1 is a
    map that damps these scales, and a ratio near 1 a map that has them in the
    wrong place.

    Args:
        pred: Prediction DataArray.
        ref: Reference DataArray, on the same grid.
        dim: Dimension of the spectra.
        avg_dims: Dims the spectra are averaged over before the ratio. A spectrum
            that is missing in one field, for a NaN on its line, is left out of
            both.
        **kwargs: ``window`` and ``detrend``, forwarded to
            :func:`xrops.transforms.power_spectrum`.

    Returns:
        R over the positive wavenumbers, ``freq_<dim>``.

    Examples:
        ```pycon
        >>> psd_ratio(ssh_map, ssh_truth)  # (freq_lon,)
        ```
    """
    pred, ref = xr.align(pred, ref, join="exact")
    spectra_of = [power_spectrum(field, dim=dim, **kwargs) for field in (pred, ref)]
    known = spectra_of[0].notnull() & spectra_of[1].notnull()
    of_map, of_truth = (
        drop_negative_frequencies(power.where(known), dims=avg_dims)
        for power in spectra_of
    )
    return (of_map / of_truth).rename("psd_ratio")


def resolved_scale(
    score: xr.DataArray | xr.Dataset,
    frequency: str,
    level: float = 0.5,
) -> xr.DataArray:
    """The wavelength down to which a PSD score stays above ``level``.

    ``1 / frequency`` at the first positive frequency where the score falls to
    ``level``, interpolated in its logarithm
    (``diagnostix.skill.resolved_scale``).

    Args:
        score: DataArray of PSD-score values along ``frequency``, or a
            Dataset containing a ``"score"`` variable.
        frequency: Name of the frequency coordinate.
        level: Score threshold (default 0.5 — the commonly-used
            "resolved scale" threshold).

    Returns:
        The wavelength, without the dim of the frequencies. NaN where the score
        never falls to the level; the longest wavelength where it is below it
        at the first frequency.
    """
    score_da = score["score"] if isinstance(score, xr.Dataset) else score
    score_da = score_da.sortby(frequency)
    k = np.asarray(score_da[frequency].values, dtype=np.float64)
    positive = k > 0
    # the kernel leaves its first bin, the mean, out
    bins = np.concatenate([[0.0], k[positive]])

    def kernel(values: np.ndarray) -> np.ndarray:
        values = values[..., positive]
        padded = np.concatenate([values[..., :1], values], axis=-1)
        return skill.resolved_scale(skill.PSDScore(bins, padded), level=level)

    out = xr.apply_ufunc(
        kernel,
        score_da.astype(np.float64),
        input_core_dims=[[frequency]],
        dask="parallelized",
        keep_attrs=False,
        output_dtypes=[np.float64],
        dask_gufunc_kwargs={"allow_rechunk": True},
    )
    return out.rename("resolved_scale")


def resolved_scale_2d(
    score: xr.DataArray | xr.Dataset,
    *,
    level: float = 0.5,
    space_dim: str = "freq_lon",
    time_dim: str = "freq_time",
) -> dict[str, float]:
    """Summarize a 2-D contour crossing as min/max space-time wavelengths.

    Only the part of the plane that connects to the largest and slowest scales
    counts as resolved, so an island of high score at short wavelengths, which
    is chance, does not shorten the result. ``find_intercept_2D`` returns every
    contour.

    Args:
        score: 2-D score field, or a Dataset containing ``"score"``.
        level: Contour level to summarize.
        space_dim: Spatial-frequency dimension name.
        time_dim: Temporal-frequency dimension name.

    Returns:
        Dictionary with ``lambda_space_min``, ``lambda_time_min``,
        ``lambda_space_max``, and ``lambda_time_max``. If no contour
        exists at ``level``, all entries are ``NaN``.

    Examples:
        ```pycon
        >>> resolved_scale_2d(score, level=0.5)
        ```
    """
    score_da = score["score"] if isinstance(score, xr.Dataset) else score
    segments = find_intercept_2D(
        _without_islands(score_da.transpose(time_dim, space_dim), level),
        level=level,
        space_dim=space_dim,
        time_dim=time_dim,
    )
    if not segments:
        return {
            "lambda_space_min": float("nan"),
            "lambda_time_min": float("nan"),
            "lambda_space_max": float("nan"),
            "lambda_time_max": float("nan"),
        }

    space_freq = np.concatenate(
        [
            np.asarray(segment.sel(axis=space_dim).values, dtype=float)
            for segment in segments
        ]
    )
    time_freq = np.concatenate(
        [
            np.asarray(segment.sel(axis=time_dim).values, dtype=float)
            for segment in segments
        ]
    )
    space_freq = space_freq[space_freq > 0.0]
    time_freq = time_freq[time_freq > 0.0]
    return {
        "lambda_space_min": (
            float(1.0 / np.max(space_freq)) if space_freq.size else float("nan")
        ),
        "lambda_time_min": (
            float(1.0 / np.max(time_freq)) if time_freq.size else float("nan")
        ),
        "lambda_space_max": (
            float(1.0 / np.min(space_freq)) if space_freq.size else float("nan")
        ),
        "lambda_time_max": (
            float(1.0 / np.min(time_freq)) if time_freq.size else float("nan")
        ),
    }


def _without_islands(score: xr.DataArray, level: float) -> xr.DataArray:
    """Lower to just below ``level`` the regions above it apart from the largest scales.

    The region that stays holds the cell at or above ``level`` that is nearest
    to the lowest frequencies, counted in bins. The first bins themselves can
    be below it, as a detrended mean is.
    """
    values = np.asarray(score.values, dtype=float)
    regions, count = ndimage.label(values >= level)
    if count < 2:
        return score
    order = [np.argsort(np.argsort(score[dim].values)) for dim in score.dims]
    bins = np.add.outer(*order)
    first = np.argmin(np.where(regions > 0, bins, bins.max() + 1))
    island = (regions > 0) & (regions != regions.flat[first])
    # just below, so that no contour is drawn around it
    return score.copy(data=np.where(island, np.nextafter(level, -np.inf), values))


def wavelet_psd_score(
    pred: xr.DataArray,
    ref: xr.DataArray,
    scales: xr.DataArray,
    *,
    dim: tuple[str, str] = ("y", "x"),
    x0: float = 50e3,
    ntheta: int = 24,
) -> xr.Dataset:
    """Localized wavelet PSD score ``1 - WPSD(err) / WPSD(ref)``.

    Args:
        pred: Prediction DataArray on a locally Cartesian grid.
        ref: Reference DataArray on the same grid.
        scales: Positive Morlet scales. The first dimension is used as the
            scale axis.
        dim: Spatial dimensions as ``(y, x)`` on a locally Cartesian grid.
        x0: Reference length scale in the same units as the spatial coords.
        ntheta: Number of Morlet directions in ``[0, π)``.

    Returns:
        Dataset containing ``score`` with untrusted COI samples masked to NaN.

    The score is ``diagnostix.skill.wavelet_psd_score`` of the spectra of
    :func:`~xrops.wavelets.wvlt_power_spectrum` (a scale is a wavelength of
    ``s x0``). It is trusted where xrops's cone of influence trusts both the
    error and the reference (:func:`~xrops.wavelets.build_coi_mask`, passed as
    ``trusted=``), not on diagnostix's own cone, so the results do not change.
    """
    ydim, xdim = dim
    scales = _as_scale_dataarray(scales)
    err = (pred - ref).rename("error")
    for field in (err, ref):
        _validate_cwt_input(field, scales, dim=dim, ntheta=ntheta)
    err_coi = build_coi_mask(err, scales, dim=dim, x0=x0)
    ref_coi = build_coi_mask(ref, scales, dim=dim, x0=x0)
    trust = err_coi & ref_coi
    # each field with its missing cells at its mean, as wvlt_power_spectrum
    e = _filled(np.asarray(err.transpose(ydim, xdim).values))
    r = _filled(np.asarray(ref.transpose(ydim, xdim).values))
    steps = (coord_spacing(ref, ydim), coord_spacing(ref, xdim))
    out = skill.wavelet_psd_score(
        e + r,
        r,
        steps,
        _scale_values(scales) * x0,
        n_angles=int(ntheta),
        trusted=np.asarray(trust.values),
    )
    scale_dim = scales.dims[0]
    score = xr.DataArray(
        out.score,
        dims=(scale_dim, ydim, xdim),
        coords={scale_dim: scales, ydim: ref[ydim], xdim: ref[xdim]},
        name="score",
    )
    coords = {"wavenumber": scale_to_wavenumber(scales, x0=x0)}
    if err_coi.equals(ref_coi):
        # xarray keeps a coordinate the two spectra share
        coords["coi_mask"] = ref_coi
    return score.assign_coords(coords).to_dataset()


def wavelet_resolved_scale_map(
    truth: xr.DataArray,
    pred: xr.DataArray,
    scales: xr.DataArray,
    *,
    dim: tuple[str, str] = ("y", "x"),
    x0: float = 50e3,
    ntheta: int = 24,
    threshold: float = 0.5,
    wavelength_scale: float = 1e-3,
    wavelength_units: str = "km",
) -> xr.DataArray:
    """Return the wavelength where local wavelet PSD skill crosses a threshold.

    Args:
        truth: Reference field on a locally Cartesian grid.
        pred: Prediction field on the same grid.
        scales: Positive Morlet scales used to compute the local spectra.
        dim: Spatial dimensions as ``(y, x)``.
        x0: Reference length scale in the same units as the spatial coords.
        ntheta: Number of Morlet directions in ``[0, π)``.
        threshold: Score level defining the resolved scale.
        wavelength_scale: Multiplier applied to ``1 / wavenumber`` to
            convert into ``wavelength_units``. Defaults to ``1e-3`` for
            metres → km (matches the historical behaviour); pass
            ``1.0`` if your coords are already in km.
        wavelength_units: Unit string written to the output attrs.

    Returns:
        Two-dimensional resolved wavelength in ``wavelength_units``.
        Locations with fewer than two trusted scale samples, or where
        the threshold isn't bracketed by the score column, are NaN.
    """
    score = wavelet_psd_score(
        pred,
        truth,
        scales,
        dim=dim,
        x0=x0,
        ntheta=ntheta,
    )["score"]
    # k of each scale, descending, in the units of the output
    wavenumber = np.asarray(scale_to_wavenumber(scales, x0=x0).values, dtype=float)
    ydim, xdim = dim
    field = score.transpose(scales.dims[0], ydim, xdim)
    # A scale outside the cone is not the one where the skill is lost, and a
    # point trusted at fewer than two scales, or below the threshold at its
    # largest trusted one, has none (diagnostix.skill.wavelet_resolved_scale).
    crossing = skill.wavelet_resolved_scale(
        skill.WaveletPSDScore(wavenumber / wavelength_scale, field.values),
        level=threshold,
    )
    out = xr.DataArray(
        crossing, dims=(ydim, xdim), coords={ydim: score[ydim], xdim: score[xdim]}
    )
    out.name = "wavelet_resolved_scale"
    out.attrs["units"] = wavelength_units
    out.attrs["threshold"] = threshold
    return out


def find_intercept_2D(
    score: xr.DataArray,
    level: float = 0.5,
    space_dim: str = "freq_lon",
    time_dim: str = "freq_time",
) -> list[xr.DataArray]:
    """Extract the threshold contour of a 2-D ``(space, time)`` score field.

    Counterpart to :func:`resolved_scale` for the 2-D space-time
    score: returns the boundary where ``score == level`` as data so it
    can be quoted in a paper or compared across methods quantitatively
    rather than only overlaid on a figure.
    Wraps :func:`skimage.measure.find_contours`. Disconnected boundary
    pieces are returned as separate segments. Coordinate values along
    each segment are interpolated linearly from the input grid.
    Args:
        score: 2-D :class:`xr.DataArray` indexed by ``space_dim`` and
            ``time_dim``.
        level: Score threshold to extract. Default ``0.5``.
        space_dim: Name of the spatial-frequency dim. Default
            ``"freq_lon"``.
        time_dim: Name of the temporal-frequency dim. Default
            ``"freq_time"``.
    Returns:
        List of :class:`xr.DataArray`, one per contour segment, each
        with dims ``("point", "axis")`` where ``axis`` has coordinates
        ``(space_dim, time_dim)`` and contains the segment's coordinate
        polyline.
    """
    measure = _require_optional(
        "skimage.measure",
        extra="image",
        feature="find_intercept_2D",
        package="scikit-image",
    )
    find_contours = measure.find_contours

    if score.ndim != 2:
        raise ValueError(
            f"find_intercept_2D expects a 2-D DataArray; got dims {score.dims}."
        )
    if space_dim not in score.dims or time_dim not in score.dims:
        raise ValueError(
            f"score must have dims {space_dim!r} and {time_dim!r}; got {score.dims}."
        )

    # find_contours operates in (row, col) index space; transpose so
    # rows == time_dim (y-axis) and cols == space_dim (x-axis), which
    # matches the conventional space-time score plot orientation.
    s = score.transpose(time_dim, space_dim)
    arr = np.asarray(s.values, dtype=float)
    space_coord = np.asarray(s[space_dim].values, dtype=float)
    time_coord = np.asarray(s[time_dim].values, dtype=float)

    contours = find_contours(arr, level=level)
    segments: list[xr.DataArray] = []
    for c in contours:
        # c[:, 0] is fractional row (time), c[:, 1] is fractional col (space)
        rows = c[:, 0]
        cols = c[:, 1]
        sx = np.interp(cols, np.arange(space_coord.size), space_coord)
        ty = np.interp(rows, np.arange(time_coord.size), time_coord)
        seg = xr.DataArray(
            np.stack([sx, ty], axis=-1),
            dims=("point", "axis"),
            coords={"axis": [space_dim, time_dim]},
        )
        segments.append(seg)
    return segments


# ---------- Layer-1 (Operator wrappers) -----------------------------------


class PSDScore(Operator):
    """Two-input PSD score operator."""

    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "field"
    lens: ClassVar[str] = "spectral"

    def __init__(
        self,
        variable: str,
        psd_dims: Sequence[str],
        avg_dims: Sequence[str] | None = None,
        isotropic: bool = False,
        **kwargs: Any,
    ):
        self.variable = variable
        self.psd_dims = list(psd_dims)
        self.avg_dims = None if avg_dims is None else list(avg_dims)
        self.isotropic = isotropic
        self.kwargs = dict(kwargs)

    def _apply(self, ds_pred: xr.Dataset, ds_ref: xr.Dataset) -> xr.Dataset:
        return psd_score(
            ds_pred[self.variable],
            ds_ref[self.variable],
            psd_dims=self.psd_dims,
            avg_dims=self.avg_dims,
            isotropic=self.isotropic,
            **self.kwargs,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "psd_dims": list(self.psd_dims),
            "avg_dims": None if self.avg_dims is None else list(self.avg_dims),
            "isotropic": self.isotropic,
            **self.kwargs,
        }


class WaveletPSDScore(Operator):
    """Two-input localized wavelet PSD score operator."""

    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "field"
    lens: ClassVar[str] = "spectral"

    def __init__(
        self,
        variable: str,
        scales: Sequence[float] | xr.DataArray,
        *,
        dim: tuple[str, str] = ("y", "x"),
        x0: float = 50e3,
        ntheta: int = 24,
    ) -> None:
        self.variable = variable
        self.scales = scales
        self.dim = tuple(dim)
        self.x0 = float(x0)
        self.ntheta = int(ntheta)

    def _apply(self, ds_pred: xr.Dataset, ds_ref: xr.Dataset) -> xr.Dataset:
        return wavelet_psd_score(
            ds_pred[self.variable],
            ds_ref[self.variable],
            self.scales,
            dim=self.dim,
            x0=self.x0,
            ntheta=self.ntheta,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "scales": "<xr object>",
            "dim": list(self.dim),
            "x0": self.x0,
            "ntheta": self.ntheta,
        }


# ---------- Frequency-band scores -----------------------------------------


def _physical_spacing(
    ds: xr.Dataset,
    dims: Sequence[str],
    *,
    coord_spacing: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Spacing per dim in physical units expected by ``bands``.

    Reads the dim coordinate's ``units`` attribute and converts
    ``degrees_north`` / ``degrees_east`` into kilometres so that bands
    can be expressed in cycles/km. Other units pass through (the user
    is responsible for ensuring band frequencies match coord units).

    A per-dim override may be supplied via ``coord_spacing``; when
    given, the override wins and unit detection is skipped for that
    dim.
    """
    out: dict[str, float] = {}
    for d in dims:
        if coord_spacing is not None and d in coord_spacing:
            out[d] = float(coord_spacing[d])
            continue
        if d not in ds.coords:
            raise ValueError(
                f"dim {d!r} has no coordinate; FrequencyBandSkill needs the "
                "coord values to compute spacing — attach one or pass "
                "coord_spacing= explicitly."
            )
        coord = ds[d]
        units = str(coord.attrs.get("units", "")).strip().lower()
        if not units and (coord_spacing is None or d not in coord_spacing):
            raise ValueError(
                f"coord {d!r} is missing a `units` attribute; bands must be "
                "in physical coord units, so attach one (e.g. with "
                "`xrops.cf.ValidateCoords()`) or pass `coord_spacing=` "
                "per dim."
            )
        vals = np.asarray(coord.values, dtype=float)
        if vals.size < 2:
            raise ValueError(f"dim {d!r} has < 2 coord samples; cannot fft")
        diffs = np.diff(vals)
        # FFT assumes uniform sampling; raise instead of silently using the
        # mean spacing on a stretched grid.
        if not np.allclose(diffs, diffs[0], rtol=1e-6, atol=1e-9):
            raise ValueError(
                f"coord {d!r} is not uniformly spaced (FFT-based banding "
                "requires regular sampling). Either resample onto a regular "
                "grid first, or pass `coord_spacing=` to declare the "
                "intended spacing."
            )
        raw = float(np.abs(np.mean(diffs)))
        if units in _LAT_UNITS:
            out[d] = raw * _KM_PER_DEGREE
        elif units in _LON_UNITS:
            cos_factor = 1.0
            for lat_name in ("lat", "latitude"):
                if lat_name in ds.coords:
                    lat_vals = np.asarray(ds[lat_name].values, dtype=float)
                    cos_factor = float(np.cos(np.deg2rad(lat_vals.mean())))
                    break
            out[d] = raw * _KM_PER_DEGREE * max(cos_factor, 1e-6)
        else:
            out[d] = raw
    return out


def _bandpass(
    da: xr.DataArray,
    dims: Sequence[str],
    spacing: Mapping[str, float],
    lo: float,
    hi: float,
) -> xr.DataArray:
    """FFT ``da`` along ``dims``, zero coefficients outside ``[lo, hi]``,
    inverse-FFT and return a real-valued DataArray with the same coords
    and dims as ``da``.

    NaN values (typical on masked oceanic grids) are filled with the
    nan-mean of their own slice over ``dims`` before the FFT so they do
    not propagate through
    the inverse transform; the original NaN mask is reapplied to the
    output so downstream metrics still skip masked cells.

    The filter is ``functax.filter.band_pass`` over ``dims`` together.

    .. note::
       This implementation eagerly materialises ``da.values``; it is **not
       lazy** under dask. For very large gridded inputs, slice down to a
       manageable region before scoring.
    """
    arr = np.asarray(da.values, dtype=float)
    nan_mask = np.isnan(arr)
    axes = tuple(da.get_axis_num(d) for d in dims)
    arr = _mean_filled(arr, axes)
    steps = tuple(spacing[d] for d in dims)
    if _has_modes(arr, axes, steps, lo, hi):
        out = band_pass(arr, steps, lo, hi, axes=axes)
    else:
        # no mode of the grid in the band: nothing passes
        out = np.zeros_like(arr)
    if nan_mask.any():
        out = np.where(nan_mask, np.nan, out)
    return xr.DataArray(
        out, dims=da.dims, coords=da.coords, name=da.name, attrs=dict(da.attrs)
    )


def _has_modes(
    arr: np.ndarray,
    axes: Sequence[int],
    steps: Sequence[float],
    lo: float,
    hi: float,
) -> bool:
    """Whether a mode of the grid has lo ≤ |k| < hi over ``axes``."""
    freqs = [
        np.fft.fftfreq(arr.shape[a], d=step)
        for a, step in zip(axes, steps, strict=True)
    ]
    grid = np.meshgrid(*freqs, indexing="ij")
    kmag = np.sqrt(sum(g**2 for g in grid))
    return bool(np.any((kmag >= lo) & (kmag < hi)))


def _validate_bands(bands: Mapping[str, tuple[float, float]]) -> None:
    if not bands:
        raise ValueError("bands must be a non-empty mapping {name: (low, high)}")
    for name, edge in bands.items():
        if not (isinstance(edge, tuple | list) and len(edge) == 2):
            raise ValueError(f"band {name!r}: expected (low, high) tuple, got {edge!r}")
        lo, hi = float(edge[0]), float(edge[1])
        if lo < 0 or hi <= lo:
            raise ValueError(
                f"band {name!r}: require 0 <= low < high; got ({lo}, {hi})"
            )


def _check_band_inputs(
    prediction: xr.Dataset,
    reference: xr.Dataset,
    *,
    variable: str,
    bands: Mapping[str, tuple[float, float]],
    dims: Sequence[str],
) -> None:
    """Refuse a missing variable or dim, disagreeing coords or a bad band."""
    if variable not in prediction.data_vars:
        raise KeyError(f"prediction missing variable {variable!r}")
    if variable not in reference.data_vars:
        raise KeyError(f"reference missing variable {variable!r}")
    dim_list = list(dims)
    for d in dim_list:
        if d not in prediction.dims:
            raise ValueError(f"prediction is missing dim {d!r}")
        if d not in reference.dims:
            raise ValueError(f"reference is missing dim {d!r}")
    # Bands are physical-frequency, so prediction and reference must
    # share the dim coordinates — otherwise a single ``spacing`` derived
    # from one of them would band-pass the other with the wrong cutoff.
    for d in dim_list:
        if d in prediction.coords and d in reference.coords:
            p = np.asarray(prediction[d].values)
            r = np.asarray(reference[d].values)
            if p.shape != r.shape or not np.allclose(p, r):
                raise ValueError(
                    f"prediction and reference disagree on coord {d!r}; "
                    "regrid one onto the other (e.g. with "
                    "`xrops.interpolate.RegridLike`) before scoring."
                )
    _validate_bands(bands)


def evaluate_by_frequency_band(
    prediction: xr.Dataset,
    reference: xr.Dataset,
    *,
    variable: str,
    bands: Mapping[str, tuple[float, float]],
    dims: Sequence[str],
    metric: Operator | None = None,
    coord_spacing: Mapping[str, float] | None = None,
) -> xr.Dataset:
    """Filter ``prediction`` and ``reference`` to each band and apply ``metric``.

    Args:
        prediction: Prediction dataset.
        reference: Reference dataset.
        variable: Variable to score; must exist in both inputs.
        bands: ``{name: (low, high)}`` in physical coord units of
            ``dims``. ``low`` is included, ``high`` is excluded; both
            must be ``>= 0``.
        dims: Dimensions to FFT along. Coords must carry ``units``
            metadata (or per-dim ``coord_spacing`` overrides must be
            supplied).
        metric: Inner :class:`Operator` evaluated on the band-passed
            ``(pred, ref)`` pair. Defaults to ``RMSE(variable, dims=dims)``.
        coord_spacing: Optional per-dim spacing overrides (in the same
            physical units as ``bands``); bypasses unit auto-detection.

    Returns:
        Dataset stacked along a ``"band"`` dim with auxiliary
        ``"band_low"`` / ``"band_high"`` coords. Bands whose ``low``
        exceeds the Nyquist magnitude produce NaN entries plus a
        :class:`UserWarning` (no exception).
    """
    dim_list = list(dims)
    _check_band_inputs(prediction, reference, variable=variable, bands=bands, dims=dims)

    if metric is None:
        from xrops.metrics._src.pixel import RMSE

        metric = RMSE(variable, dims=tuple(dim_list))
    elif not isinstance(metric, Operator):
        raise TypeError(
            "metric must be an Operator instance (e.g. RMSE(...)) so its "
            "configuration is introspectable."
        )

    spacing = _physical_spacing(prediction, dim_list, coord_spacing=coord_spacing)
    nyquist_mag = float(np.sqrt(sum((0.5 / spacing[d]) ** 2 for d in dim_list)))

    pred_da = prediction[variable]
    ref_da = reference[variable]

    pieces: list[xr.DataArray | xr.Dataset] = []
    band_names = list(bands.keys())
    for name in band_names:
        lo, hi = float(bands[name][0]), float(bands[name][1])
        if lo > nyquist_mag:
            warnings.warn(
                f"band {name!r} low={lo} exceeds Nyquist magnitude "
                f"{nyquist_mag:.4g} — emitting NaN.",
                UserWarning,
                stacklevel=2,
            )
            template = metric(prediction, reference)
            pieces.append(xr.full_like(template, np.nan, dtype=float))
            continue
        pred_band = _bandpass(pred_da, dim_list, spacing, lo, hi)
        ref_band = _bandpass(ref_da, dim_list, spacing, lo, hi)
        pred_ds = prediction.assign({variable: pred_band})
        ref_ds = reference.assign({variable: ref_band})
        pieces.append(metric(pred_ds, ref_ds))

    band_index = xr.DataArray(band_names, dims=("band",), name="band")
    out = xr.concat(pieces, dim=band_index)
    band_low = xr.DataArray(
        [float(bands[k][0]) for k in band_names], dims=("band",), name="band_low"
    )
    band_high = xr.DataArray(
        [float(bands[k][1]) for k in band_names], dims=("band",), name="band_high"
    )
    out = out.assign_coords(band_low=band_low, band_high=band_high)
    if isinstance(out, xr.DataArray):
        return out.to_dataset(name=out.name or "score")
    return out


def band_limited_rmse(
    prediction: xr.Dataset,
    reference: xr.Dataset,
    *,
    variable: str,
    bands: Mapping[str, tuple[float, float]],
    dims: Sequence[str],
    coord_spacing: Mapping[str, float] | None = None,
) -> xr.Dataset:
    """RMSE of ``prediction - reference`` filtered to each band.

    :func:`evaluate_by_frequency_band` with ``metric=RMSE(variable,
    dims=dims)``. Over two dims it is ``diagnostix.skill.band_rmse`` of the
    fields, each with its gaps at its mean, and the cells either field lacks
    left out of the mean; over one dim, or three, the band-passed fields go
    to xrops's ``RMSE``.
    """
    from xrops.metrics._src.pixel import RMSE

    dim_list = list(dims)
    if len(dim_list) != 2:
        return evaluate_by_frequency_band(
            prediction,
            reference,
            variable=variable,
            bands=bands,
            dims=dims,
            metric=RMSE(variable, dims=tuple(dims)),
            coord_spacing=coord_spacing,
        )
    _check_band_inputs(
        prediction, reference, variable=variable, bands=bands, dims=dim_list
    )
    spacing = _physical_spacing(prediction, dim_list, coord_spacing=coord_spacing)
    steps = tuple(spacing[d] for d in dim_list)
    nyquist_mag = float(np.sqrt(sum((0.5 / spacing[d]) ** 2 for d in dim_list)))
    pred_da, ref_da = xr.broadcast(prediction[variable], reference[variable])
    batch = [d for d in pred_da.dims if d not in dim_list]
    pred_da = pred_da.transpose(*batch, *dim_list)
    ref_da = ref_da.transpose(*batch, *dim_list)
    p, r = (np.asarray(da.values, dtype=float) for da in (pred_da, ref_da))
    # the cells both fields have; a gap is filled with its slice's mean
    used = ~(np.isnan(p) | np.isnan(r))
    p, r = (_mean_filled(x, (-2, -1)) for x in (p, r))
    shape = p.shape[: len(batch)]

    names = list(bands)
    columns = []
    for name in names:
        lo, hi = float(bands[name][0]), float(bands[name][1])
        if lo > nyquist_mag:
            warnings.warn(
                f"band {name!r} low={lo} exceeds Nyquist magnitude "
                f"{nyquist_mag:.4g} — emitting NaN.",
                UserWarning,
                stacklevel=2,
            )
            columns.append(np.full(shape, np.nan))
        elif not _has_modes(p, (-2, -1), steps, lo, hi):
            # no mode of the grid in the band: nothing passes
            columns.append(np.where(used.any(axis=(-2, -1)), 0.0, np.nan))
        else:
            error = skill.band_rmse(p, r, steps, [(lo, hi)], weights=used.astype(float))
            columns.append(error[..., 0])
    coords = {d: pred_da[d] for d in batch if d in pred_da.coords}
    out = xr.DataArray(
        np.stack(columns, axis=0),
        dims=("band", *batch),
        coords={
            **coords,
            "band": names,
            "band_low": ("band", [float(bands[k][0]) for k in names]),
            "band_high": ("band", [float(bands[k][1]) for k in names]),
        },
    )
    # named as the RMSE of the variable is
    return out.to_dataset(name=variable)


def _mean_filled(x: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    """``x`` with its NaN at the mean of the rest over ``axes``, or 0 if all are NaN.

    Each slice has a mean of its own: another time's mean would put a step at the
    edge of every gap, which passes the band as error.
    """
    missing = np.isnan(x)
    if not missing.any():
        return x
    count = np.sum(~missing, axis=axes, keepdims=True)
    total = np.nansum(x, axis=axes, keepdims=True)
    return np.where(missing, total / np.maximum(count, 1), x)


class FrequencyBandSkill(Operator):
    """Apply an inner metric to band-passed (pred, ref) pairs.

    Args:
        variable: Variable to score.
        dims: Dimensions to FFT along (passed through to inner metric
            as well when ``metric`` is omitted).
        bands: ``{name: (low, high)}`` in physical coord units.
        metric: Inner :class:`Operator` (default ``RMSE(variable, dims=dims)``).
        coord_spacing: Optional per-dim spacing override (in the same
            physical units as ``bands``).
    """

    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "field"
    lens: ClassVar[str] = "spectral"

    def __init__(
        self,
        variable: str,
        dims: Sequence[str],
        bands: Mapping[str, tuple[float, float]],
        *,
        metric: Operator | None = None,
        coord_spacing: Mapping[str, float] | None = None,
    ) -> None:
        if metric is None:
            from xrops.metrics._src.pixel import RMSE

            metric = RMSE(variable, dims=tuple(dims))
        elif not isinstance(metric, Operator):
            raise TypeError(
                "metric must be an Operator instance (e.g. RMSE(...)) so its "
                "configuration is introspectable."
            )
        _validate_bands(bands)
        self.variable = variable
        self.dims = tuple(dims)
        self.bands = {k: (float(v[0]), float(v[1])) for k, v in bands.items()}
        self.metric = metric
        self.coord_spacing = (
            None
            if coord_spacing is None
            else {k: float(v) for k, v in coord_spacing.items()}
        )

    def _apply(self, ds_pred: xr.Dataset, ds_ref: xr.Dataset) -> xr.Dataset:
        return evaluate_by_frequency_band(
            ds_pred,
            ds_ref,
            variable=self.variable,
            bands=self.bands,
            dims=self.dims,
            metric=self.metric,
            coord_spacing=self.coord_spacing,
        )

    def get_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "variable": self.variable,
            "dims": list(self.dims),
            "bands": {k: list(v) for k, v in self.bands.items()},
            "metric": {
                "class": type(self.metric).__name__,
                "config": self.metric.get_config(),
            },
        }
        if self.coord_spacing is not None:
            cfg["coord_spacing"] = dict(self.coord_spacing)
        return cfg


class BandLimitedRMSE(FrequencyBandSkill):
    """Fixed-metric convenience subclass: ``FrequencyBandSkill`` with RMSE."""

    def __init__(
        self,
        variable: str,
        dims: Sequence[str],
        bands: Mapping[str, tuple[float, float]],
        *,
        coord_spacing: Mapping[str, float] | None = None,
    ) -> None:
        from xrops.metrics._src.pixel import RMSE

        super().__init__(
            variable,
            dims,
            bands,
            metric=RMSE(variable, dims=tuple(dims)),
            coord_spacing=coord_spacing,
        )

    def _apply(self, ds_pred: xr.Dataset, ds_ref: xr.Dataset) -> xr.Dataset:
        return band_limited_rmse(
            ds_pred,
            ds_ref,
            variable=self.variable,
            bands=self.bands,
            dims=self.dims,
            coord_spacing=self.coord_spacing,
        )


__all__ = [
    "BandLimitedRMSE",
    "FrequencyBandSkill",
    "PSDScore",
    "band_limited_rmse",
    "evaluate_by_frequency_band",
    "psd_error",
    "psd_score",
    "resolved_scale",
]
