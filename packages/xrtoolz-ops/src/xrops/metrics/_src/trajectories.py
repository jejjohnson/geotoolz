"""Scores of trajectories against reference ones, such as real drifters."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
import xarray as xr
from diagnostix import trajectories as scores

from xrops._src.operator import Operator
from xrops.lagrangian import (
    connectivity_matrix,
    pair_dispersion,
    residence_time,
    validate_trajectory,
)
from xrops.lagrangian.operators import _RegionOperator
from xrops.metrics._src.residuals import bin_residuals_2d


Statistic = Literal["mean", "median", "rmse"]
STATISTICS: tuple[str, ...] = ("mean", "median", "rmse")


def _positions(ds: xr.Dataset) -> xr.Dataset:
    """The two positions of a trajectory Dataset, on (particle, time).

    Raises:
        ValueError: If it does not follow the schema.
    """
    validate_trajectory(ds)
    positions = {
        name: ds[name].transpose("particle", "time") for name in ("lon", "lat")
    }
    return xr.Dataset(positions, attrs=ds.attrs)


def _paired(
    traj_pred: xr.Dataset, traj_ref: xr.Dataset
) -> tuple[xr.Dataset, xr.Dataset]:
    """The positions of the particles and times that both have.

    Particles are matched by ``particle_id``. Ids that are the same, row by row, need
    not be unique: two drifters can have had one WMO number.

    Raises:
        ValueError: If one does not follow the schema, they share no particle or
            no time, or ids that differ are not unique.
    """
    pred, ref = _positions(traj_pred), _positions(traj_ref)
    ids, ref_ids = pred["particle_id"].values, ref["particle_id"].values
    if not np.array_equal(ids, ref_ids):
        if any(np.unique(one).size < one.size for one in (ids, ref_ids)):
            raise ValueError(
                "the trajectories cannot be matched: their particle_id differ and "
                "are not unique"
            )
        _, rows, ref_rows = np.intersect1d(ids, ref_ids, return_indices=True)
        # in the order of the reference
        order = np.argsort(ref_rows)
        pred = pred.isel(particle=rows[order])
        ref = ref.isel(particle=ref_rows[order])
    times = np.intersect1d(pred["time"].values, ref["time"].values)
    pred, ref = pred.sel(time=times), ref.sel(time=times)
    if not pred.sizes["particle"] or not pred.sizes["time"]:
        shared = "time" if pred.sizes["particle"] else "particle_id"
        raise ValueError(
            f"the trajectories share no {shared}. To follow drifters, seed the run "
            "with their own positions, drifters.isel(time=[0]), which keeps their ids"
        )
    return pred, ref


def _path(ds: xr.Dataset) -> np.ndarray:
    """The positions as (particle, time, 2)."""
    return np.stack([ds["lon"].values, ds["lat"].values], axis=-1).astype(float)


def _seen(pred: xr.Dataset, ref: xr.Dataset) -> xr.Dataset:
    """The prediction, NaN where the reference has no position."""
    return pred.where(ref["lon"].notnull() & ref["lat"].notnull())


def separation_distance(traj_pred: xr.Dataset, traj_ref: xr.Dataset) -> xr.DataArray:
    """The distance between each particle and its reference, over time.

    d_p(t) = great-circle distance of x_p(t) and x_p_ref(t), on a sphere
    (:func:`diagnostix.trajectories.separation`). A flat-earth distance in degrees
    would count a degree of longitude the same at 60° N as at the equator, where it
    is twice as long.

    Args:
        traj_pred: The trajectories to score (see :mod:`xrops.lagrangian`).
        traj_ref: The reference, such as the drifters of ``from_gdp``. Particles
            are matched by ``particle_id``, and only the times that both have
            count.

    Returns:
        d on ``(particle, time)`` [m], NaN where either has no position.

    Raises:
        ValueError: If a Dataset does not follow the schema, or the two share no
            particle or no time.

    Example:
        A particle that stays while its drifter moves one degree north:

        >>> import numpy as np
        >>> from xrops.lagrangian import make_trajectory
        >>> days = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")
        >>> drifter = make_trajectory([[0.0, 0.0]], [[40.0, 41.0]], time=days)
        >>> still = make_trajectory([[0.0, 0.0]], [[40.0, 40.0]], time=days)
        >>> (separation_distance(still, drifter) / 1e3).round(1).values
        array([[  0. , 111.2]])
    """
    pred, ref = _paired(traj_pred, traj_ref)
    values = scores.separation(_path(pred), _path(ref), distance="sphere")
    return xr.DataArray(
        values,
        dims=("particle", "time"),
        coords={"particle_id": ref["particle_id"], "time": ref["time"]},
        name="separation_distance",
        attrs={"long_name": "distance from the reference", "units": "m"},
    )


def cumulative_separation(traj_pred: xr.Dataset, traj_ref: xr.Dataset) -> xr.DataArray:
    """The normalised cumulative separation of each particle.

    s = ∑ₖ d_k / ∑ₖ l_k, with d_k the distance at time k and l_k the length of the
    path of the reference up to it
    (:func:`diagnostix.trajectories.cumulative_separation`). 100 km off after a
    ride of 1000 km is a better forecast than 100 km off after 50 km, and s says so.

    Args:
        traj_pred: As in ``separation_distance``.
        traj_ref: As in ``separation_distance``.

    Returns:
        s on ``particle``: 0 for a perfect track, ∞ where the reference does not
        move and the particle does, and NaN where the reference has no position,
        or the particle has none at a time when the reference has.

    Raises:
        ValueError: As ``separation_distance`` does.

    References:
        Liu, Y. and Weisberg, R. H. (2011). Evaluation of trajectory modeling in
        different dynamic regions using normalized cumulative Lagrangian
        separation. J. Geophys. Res. 116, C09013.
    """
    pred, ref = _paired(traj_pred, traj_ref)
    values = scores.cumulative_separation(_path(pred), _path(ref), distance="sphere")
    return xr.DataArray(
        values,
        dims="particle",
        coords={"particle_id": ref["particle_id"]},
        name="cumulative_separation",
        attrs={"long_name": "normalised cumulative separation", "units": "1"},
    )


def trajectory_skill(
    traj_pred: xr.Dataset, traj_ref: xr.Dataset, *, tolerance: float = 1.0
) -> xr.DataArray:
    """The skill of each particle: 1 for a perfect track, 0 beyond the tolerance.

    1 − s/n where s ≤ n, and 0 elsewhere, with s the ``cumulative_separation``
    (:func:`diagnostix.trajectories.trajectory_skill`).

    Args:
        traj_pred: As in ``separation_distance``.
        traj_ref: As in ``separation_distance``.
        tolerance: n, the s beyond which a track has no skill.

    Returns:
        The skill on ``particle``, NaN where s is.

    Raises:
        ValueError: As ``separation_distance`` does, or if ``tolerance`` is not
            positive.

    References:
        Liu and Weisberg (2011), as in ``cumulative_separation``.
    """
    pred, ref = _paired(traj_pred, traj_ref)
    values = scores.trajectory_skill(
        _path(pred), _path(ref), tolerance=tolerance, distance="sphere"
    )
    return xr.DataArray(
        values,
        dims="particle",
        coords={"particle_id": ref["particle_id"]},
        name="trajectory_skill",
        attrs={"long_name": "trajectory skill", "units": "1"},
    )


def trajectory_rmse(
    traj_pred: xr.Dataset,
    traj_ref: xr.Dataset,
    *,
    dims: str | Sequence[str] = ("particle", "time"),
) -> xr.DataArray:
    """The root mean square of the distance to the reference.

    √⟨d_p(t)²⟩ over ``dims``, with d the ``separation_distance``.

    Args:
        traj_pred: As in ``separation_distance``.
        traj_ref: As in ``separation_distance``.
        dims: The dims to average over: ``"particle"`` gives a curve over time,
            ``"time"`` one number per particle, and both a scalar.

    Returns:
        The RMSE [m] on the other dims, over the positions that both have.

    Raises:
        ValueError: As ``separation_distance`` does, or if a dim is neither
            ``"particle"`` nor ``"time"``.
    """
    over = [dims] if isinstance(dims, str) else list(dims)
    if not over or not set(over) <= {"particle", "time"}:
        raise ValueError(f"dims must be of 'particle' and 'time', got {dims!r}")
    distance = separation_distance(traj_pred, traj_ref)
    rmse = (distance**2).mean(over) ** 0.5
    return rmse.rename("trajectory_rmse").assign_attrs(
        long_name="RMS distance from the reference", units="m"
    )


def endpoint_error(traj_pred: xr.Dataset, traj_ref: xr.Dataset) -> xr.DataArray:
    """The distance to the reference at the last time that both Datasets have.

    Args:
        traj_pred: As in ``separation_distance``.
        traj_ref: As in ``separation_distance``.

    Returns:
        d on ``particle`` [m], with the time as a coordinate. NaN for a particle
        or a drifter that was lost before.

    Raises:
        ValueError: As ``separation_distance`` does.
    """
    last = separation_distance(traj_pred, traj_ref).isel(time=-1)
    return last.rename("endpoint_error")


def endpoint_error_map(
    traj_pred: xr.Dataset,
    traj_ref: xr.Dataset,
    *,
    lon_bins: Sequence[float],
    lat_bins: Sequence[float],
    horizons: Sequence[pd.Timedelta | str] | None = None,
    statistic: Statistic = "mean",
) -> xr.Dataset:
    """A map of the distance to the reference, a number of days after the release.

    Each distance goes to the box where the reference is at that time.

    Args:
        traj_pred: As in ``separation_distance``.
        traj_ref: As in ``separation_distance``.
        lon_bins: The edges of the boxes, in the convention of the longitudes of
            ``traj_ref``.
        lat_bins: The edges of the boxes.
        horizons: Times since the first one that both have, such as ``["1D",
            "3D"]``, each of which must be one of theirs, or ``None`` for the last.
        statistic: ``"mean"``, ``"median"`` or ``"rmse"`` over the box.

    Returns:
        ``endpoint_error`` [m] and ``count``, the number of particles, on
        ``(horizon, lat_bin, lon_bin)``. A box without particles is NaN.

    Raises:
        ValueError: As ``separation_distance`` does, or if a horizon is not a time
            of the trajectories, or the statistic is unknown.
    """
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}, got {statistic!r}")
    distance = separation_distance(traj_pred, traj_ref)
    _, ref = _paired(traj_pred, traj_ref)
    elapsed = pd.TimedeltaIndex(distance["time"].values - distance["time"].values[0])
    asked = elapsed[-1:] if horizons is None else pd.to_timedelta(list(horizons))
    steps = elapsed.get_indexer(asked)
    if not len(asked) or (steps < 0).any():
        raise ValueError(
            f"horizons {[str(h) for h in asked[steps < 0]]} are not times of the "
            f"trajectories, which cover {elapsed[0]} to {elapsed[-1]}"
        )
    points = xr.Dataset(
        {
            "distance": distance,
            "none": xr.zeros_like(distance),
            "lon": ref["lon"],
            "lat": ref["lat"],
        }
    )
    maps = [
        bin_residuals_2d(
            points.isel(time=step),
            var_ref="none",
            var_pred="distance",
            lon_bins=lon_bins,
            lat_bins=lat_bins,
            statistics=(statistic, "count"),
        )
        for step in steps
    ]
    out = xr.concat(maps, dim=pd.Index(asked, name="horizon"))
    out = out.rename({statistic: "endpoint_error"})
    out["endpoint_error"].attrs = {
        "long_name": f"{statistic} distance from the reference",
        "units": "m",
    }
    out["count"] = out["count"].astype(int)
    return out


def dispersion_error(
    traj_pred: xr.Dataset, traj_ref: xr.Dataset, *, pairs: Any = None
) -> xr.DataArray:
    """The bias of the pair dispersion: does the flow stir too much or too little?

    ⟨D²_pred(t) − D²_ref(t)⟩ over time, with D² the
    :func:`xrops.lagrangian.pair_dispersion`. Positive where the particles spread
    more than the reference. It compares the spread and not the places, so a run
    that carries every particle to the wrong side can still score 0.

    Args:
        traj_pred: As in ``separation_distance``.
        traj_ref: As in ``separation_distance``.
        pairs: Integers of shape (pair, 2), the partners by their position along
            ``particle`` in ``traj_ref``, once the particles that ``traj_pred``
            does not have are left out; or ``None`` for every pair.

    Returns:
        The bias, a scalar [m²]. At each time both count the pairs that both have.

    Raises:
        ValueError: As ``separation_distance`` does, or with one particle and no
            ``pairs``.
    """
    pred, ref = _paired(traj_pred, traj_ref)
    # one set of pairs for both, or a lost particle would look like a change
    pred, ref = _seen(pred, ref), _seen(ref, pred)
    excess = pair_dispersion(pred, pairs=pairs) - pair_dispersion(ref, pairs=pairs)
    bias = excess.mean()
    return bias.rename("dispersion_error").assign_attrs(
        long_name="bias of the mean squared pair separation", units="m2"
    )


def residence_time_error(
    traj_pred: xr.Dataset,
    traj_ref: xr.Dataset,
    *,
    regions: Any,
    grid: xr.Dataset | None = None,
) -> xr.DataArray:
    """The mean absolute error of the time spent in each region.

    ⟨|τ_p,i − τ_p,i_ref|⟩ over the particles p, with τ the
    :func:`xrops.lagrangian.residence_time`.

    The prediction is read only where the reference has a position, so the gaps of
    a drifter are no error. A particle that was lost while its drifter went on
    does count: it spent no time anywhere.

    Args:
        traj_pred: As in ``separation_distance``.
        traj_ref: As in ``separation_distance``.
        regions: As for :func:`xrops.lagrangian.residence_time`.
        grid: As for :func:`xrops.lagrangian.residence_time`.

    Returns:
        The error on ``region`` [s].

    Raises:
        ImportError: Without the ``[lagrangian]`` extra.
        ValueError: As ``separation_distance`` does, or if the regions label no
            cell.
    """
    pred, ref = _paired(traj_pred, traj_ref)
    spent = [
        residence_time(ds, regions=regions, grid=grid) for ds in (_seen(pred, ref), ref)
    ]
    error = abs(spent[0] - spent[1]).mean("particle")
    return error.rename("residence_time_error").assign_attrs(
        long_name="mean absolute error of the time in the region", units="s"
    )


def connectivity_error(
    traj_pred: xr.Dataset,
    traj_ref: xr.Dataset,
    *,
    regions: Any,
    grid: xr.Dataset | None = None,
    visited: bool = False,
) -> xr.DataArray:
    """How far the exchange between regions is from that of the reference.

    ‖C − C_ref‖_F = √∑ᵢⱼ (C_ij − C_ij_ref)², with C the
    :func:`xrops.lagrangian.connectivity_matrix`. As in ``residence_time_error``,
    the prediction is read only where the reference has a position.

    Args:
        traj_pred: As in ``separation_distance``.
        traj_ref: As in ``separation_distance``.
        regions: As for :func:`xrops.lagrangian.connectivity_matrix`.
        grid: As for :func:`xrops.lagrangian.connectivity_matrix`.
        visited: Count a visit at any time rather than the end.

    Returns:
        The norm, a scalar, over the source regions in which both have particles;
        NaN if there is none.

    Raises:
        ImportError: Without the ``[lagrangian]`` extra.
        ValueError: As ``separation_distance`` does, or if the regions label no
            cell.
    """
    pred, ref = _paired(traj_pred, traj_ref)
    matrices = [
        connectivity_matrix(ds, regions=regions, grid=grid, visited=visited)
        for ds in (_seen(pred, ref), ref)
    ]
    # the row of a source without particles is NaN
    squared = (matrices[0] - matrices[1]) ** 2
    norm = squared.sum(min_count=1) ** 0.5
    return norm.rename("connectivity_error").assign_attrs(
        long_name="Frobenius norm of the connectivity difference", units="1"
    )


class _TrajectoryMetric(Operator):
    """A score of two trajectory Datasets: ``op(traj_pred, traj_ref)``.

    The constructor of a subclass holds the keywords of its function.
    """

    #: What it scores and what failure it can see, in the vocabulary of
    #: pipekit-evaluate, as in ``xrops.metrics._src.pixel``.
    unit: ClassVar[str] = "trajectory"
    lens: ClassVar[str] = "pointwise"

    _fn: ClassVar[Any] = None

    def _arguments(self) -> dict[str, Any]:
        return {}

    def _apply(self, traj_pred: xr.Dataset, traj_ref: xr.Dataset) -> xr.DataArray:
        return type(self)._fn(traj_pred, traj_ref, **self._arguments())

    def get_config(self) -> dict[str, Any]:
        return self._arguments()


class SeparationDistance(_TrajectoryMetric):
    """The distance to the reference over time (:func:`separation_distance`)."""

    _fn = staticmethod(separation_distance)


class CumulativeSeparation(_TrajectoryMetric):
    """The distance over the length travelled (:func:`cumulative_separation`)."""

    _fn = staticmethod(cumulative_separation)


class TrajectorySkill(_TrajectoryMetric):
    """The skill of Liu and Weisberg (:func:`trajectory_skill`).

    Args:
        tolerance: The cumulative separation beyond which a track has no skill.
    """

    _fn = staticmethod(trajectory_skill)

    def __init__(self, *, tolerance: float = 1.0) -> None:
        self.tolerance = tolerance

    def _arguments(self) -> dict[str, Any]:
        return {"tolerance": self.tolerance}


class TrajectoryRMSE(_TrajectoryMetric):
    """The RMS distance to the reference (:func:`trajectory_rmse`).

    Args:
        dims: The dims to average over, of ``"particle"`` and ``"time"``.
    """

    _fn = staticmethod(trajectory_rmse)

    def __init__(self, *, dims: str | Sequence[str] = ("particle", "time")) -> None:
        self.dims = dims if isinstance(dims, str) else list(dims)

    def _arguments(self) -> dict[str, Any]:
        return {"dims": self.dims}


class EndpointError(_TrajectoryMetric):
    """The distance to the reference at the last time (:func:`endpoint_error`)."""

    _fn = staticmethod(endpoint_error)


class EndpointErrorMap(Operator):
    """A map of the distance at given horizons (:func:`endpoint_error_map`).

    Args:
        lon_bins: The edges of the boxes in longitude.
        lat_bins: The edges of the boxes in latitude.
        horizons: Times since the release, or ``None`` for the last.
        statistic: ``"mean"``, ``"median"`` or ``"rmse"`` over a box.
    """

    def __init__(
        self,
        *,
        lon_bins: Sequence[float],
        lat_bins: Sequence[float],
        horizons: Sequence[pd.Timedelta | str] | None = None,
        statistic: Statistic = "mean",
    ) -> None:
        self.lon_bins = np.asarray(lon_bins, dtype=float).tolist()
        self.lat_bins = np.asarray(lat_bins, dtype=float).tolist()
        self.horizons = None if horizons is None else [str(h) for h in horizons]
        self.statistic = statistic

    def _apply(self, traj_pred: xr.Dataset, traj_ref: xr.Dataset) -> xr.Dataset:
        return endpoint_error_map(traj_pred, traj_ref, **self.get_config())

    def get_config(self) -> dict[str, Any]:
        return {
            "lon_bins": self.lon_bins,
            "lat_bins": self.lat_bins,
            "horizons": self.horizons,
            "statistic": self.statistic,
        }


class DispersionError(_TrajectoryMetric):
    """The bias of the pair dispersion (:func:`dispersion_error`).

    Args:
        pairs: Integers of shape (pair, 2), or ``None`` for every pair.
    """

    lens: ClassVar[str] = "physical"
    _fn = staticmethod(dispersion_error)

    def __init__(self, *, pairs: Any = None) -> None:
        self.pairs = None if pairs is None else np.asarray(pairs).tolist()

    def _arguments(self) -> dict[str, Any]:
        return {"pairs": self.pairs}


class ResidenceTimeError(_RegionOperator, _TrajectoryMetric):
    """The error of the time spent in each region (:func:`residence_time_error`).

    Args:
        regions: An integer mask, a dict of boolean masks or
            ``regionmask.Regions``.
        grid: The cells of ``regionmask.Regions``.
    """

    lens: ClassVar[str] = "physical"
    _fn = staticmethod(residence_time_error)

    def __init__(self, *, regions: Any, grid: xr.Dataset | None = None) -> None:
        self.regions = regions
        self.grid = grid

    def _arguments(self) -> dict[str, Any]:
        return {"regions": self.regions, "grid": self.grid}


class ConnectivityError(ResidenceTimeError):
    """The error of the exchange between regions (:func:`connectivity_error`).

    Args:
        regions: An integer mask, a dict of boolean masks or
            ``regionmask.Regions``.
        grid: The cells of ``regionmask.Regions``.
        visited: Count a visit at any time rather than the end.
    """

    _fn = staticmethod(connectivity_error)

    def __init__(
        self, *, regions: Any, grid: xr.Dataset | None = None, visited: bool = False
    ) -> None:
        super().__init__(regions=regions, grid=grid)
        self.visited = visited

    def _arguments(self) -> dict[str, Any]:
        return {**super()._arguments(), "visited": self.visited}

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "visited": self.visited}


__all__ = [
    "ConnectivityError",
    "CumulativeSeparation",
    "DispersionError",
    "EndpointError",
    "EndpointErrorMap",
    "ResidenceTimeError",
    "SeparationDistance",
    "TrajectoryRMSE",
    "TrajectorySkill",
    "connectivity_error",
    "cumulative_separation",
    "dispersion_error",
    "endpoint_error",
    "endpoint_error_map",
    "residence_time_error",
    "separation_distance",
    "trajectory_rmse",
    "trajectory_skill",
]
