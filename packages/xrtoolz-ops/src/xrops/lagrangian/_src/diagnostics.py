"""Transport diagnostics of trajectories: labelled views of the libraries.

Pair dispersion is diagnostix's and needs no extra; residence, connectivity and
the Lyapunov exponent are tracerax's, behind ``[lagrangian]``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from diagnostix import trajectories as scores

from xrops.lagrangian._src import _tracerax as bridge
from xrops.lagrangian._src.advect import Method
from xrops.lagrangian._src.schema import validate_trajectory


def _path(ds: xr.Dataset) -> np.ndarray:
    """The positions as (time, particle, 2), NaN in both columns or in none."""
    path = np.stack(
        [ds[name].transpose("time", "particle").values for name in ("lon", "lat")],
        axis=-1,
    ).astype(float)
    return np.where(np.isfinite(path).all(axis=-1, keepdims=True), path, np.nan)


def pair_dispersion(trajectories: xr.Dataset, *, pairs: Any = None) -> xr.DataArray:
    """The mean squared distance between the partners of each pair, over time.

    D²(t) = ⟨d(x_p(t), x_q(t))²⟩ over the pairs whose two positions are known at
    t, with d the great-circle distance
    (:func:`diagnostix.trajectories.pair_dispersion`). How fast it grows says
    which eddies stir: exponential below the deformation radius, slower above.

    Args:
        trajectories: A trajectory Dataset.
        pairs: Integers of shape (pair, 2), the positions of the two partners
            along ``particle``, or ``None`` for every pair. N particles have
            N(N − 1)/2 of them, so give the pairs of a large release.

    Returns:
        D² on ``time`` [m²], NaN where no pair is known.

    Raises:
        ValueError: If the Dataset does not follow the schema or has one
            particle and no ``pairs``.
    """
    validate_trajectory(trajectories)
    if pairs is None:
        n_particles = trajectories.sizes["particle"]
        if n_particles < 2:
            raise ValueError("pair dispersion needs at least two particles")
        pairs = np.column_stack(np.triu_indices(n_particles, k=1))
    values = scores.pair_dispersion(
        _path(trajectories), np.asarray(pairs), distance="sphere"
    )
    return xr.DataArray(
        values,
        dims="time",
        coords={"time": trajectories["time"]},
        name="pair_dispersion",
        attrs={"long_name": "mean squared pair separation", "units": "m2"},
    )


def _edges(centres: np.ndarray, name: str, feature: str) -> Any:
    """The faces of the cells around increasing centres."""
    if centres.size < 2:
        raise ValueError(f"the regions need at least two cells along {name!r}")
    jnp = bridge.require("jax.numpy", feature)
    axis = bridge.require("functax.geometry", feature).Axis(jnp.asarray(centres))
    return axis.cell_edges()


def _regions(regions: Any, grid: Any, feature: str) -> tuple[Any, list[str], float]:
    """The regions as tracerax's, their names, and the western edge."""
    # imported here: xrops.metrics imports the whole family of scores
    from xrops.metrics import normalize_regions

    if type(regions).__module__.startswith("regionmask") and grid is None:
        raise ValueError(
            "regionmask.Regions need grid=, a Dataset with the lat and lon of the "
            "cells to label"
        )
    mask, names = normalize_regions(regions, grid)
    if not names:
        raise ValueError("the regions label no cell")
    renamed = {
        long: short
        for long, short in (("longitude", "lon"), ("latitude", "lat"))
        if long in mask.dims
    }
    mask = mask.rename(renamed).transpose("lon", "lat").sortby(["lon", "lat"])
    lon = _edges(mask["lon"].values.astype(float), "lon", feature)
    lat = _edges(mask["lat"].values.astype(float), "lat", feature)
    # tracerax counts regions from 0 without gaps; −1 is outside
    keys = np.array(sorted(names))
    labels = np.where(
        np.isin(mask.values, keys), np.searchsorted(keys, mask.values), -1
    )
    cells = bridge.require("tracerax.bin", feature).Cells((lon, lat))
    made = bridge.require("tracerax.analysis", feature).Regions(
        cells, labels, n_regions=keys.size
    )
    return made, [names[int(key)] for key in keys], float(lon[0])


def _region_time(
    trajectories: xr.Dataset,
    path: np.ndarray,
    regions: Any,
    feature: str,
    *,
    after_gaps: bool = False,
) -> Any:
    """The seconds each particle spends in each region [particle, region].

    An interval counts when both its ends are known. With ``after_gaps`` its end
    is enough: the time is then no residence, but it is positive wherever the
    particle was seen.
    """
    jnp = bridge.require("jax.numpy", feature)
    jax = bridge.require("jax", feature)
    n_particles = path.shape[1]
    spent = bridge.require("tracerax.analysis", feature).RegionTime(
        regions, n_particles=n_particles
    )
    times = trajectories["time"].values
    seconds = np.abs(np.diff(times) / np.timedelta64(1, "s"))
    known = np.isfinite(path[..., 0])
    template = bridge.state(np.zeros((n_particles, 2)), feature)

    def add(total: Any, saved: Any) -> tuple[Any, None]:
        position, active, duration = saved
        moved = type(template)(
            position, template.velocity, template.mass, template.release_time, active
        )
        return spent.update(total, moved, jnp.full(n_particles, duration)), None

    total, _ = jax.lax.scan(
        add,
        spent.init(),
        (
            jnp.asarray(np.nan_to_num(path[1:])),
            jnp.asarray(known[1:] & (after_gaps | known[:-1])),
            jnp.asarray(seconds),
        ),
    )
    return total


def _wrapped(path: np.ndarray, west: float) -> np.ndarray:
    """The positions with longitudes in [west, west + 360°)."""
    path = path.copy()
    path[..., 0] = (path[..., 0] - west) % 360.0 + west
    return path


def residence_time(
    trajectories: xr.Dataset, *, regions: Any, grid: xr.Dataset | None = None
) -> xr.DataArray:
    """How long each particle spends in each region.

    τ_{p,i} = ∑ₖ (t_k − t_{k−1}) 1[x_p(t_k) in region i], by
    :class:`tracerax.analysis.RegionTime`: right to one saved step per crossing,
    so save often enough to see a crossing. The residence time of a region is the
    mean of its column over the particles released in it.

    Args:
        trajectories: A trajectory Dataset.
        regions: As for ``xrops.metrics.normalize_regions``: an integer mask on
            ``(lat, lon)`` (negative or NaN outside), a dict of boolean masks, or
            ``regionmask.Regions``. A particle has the label of its cell.
        grid: The Dataset whose ``lat`` and ``lon`` are the cells of
            ``regionmask.Regions``.

    Returns:
        τ on ``(particle, region)`` [s].

    Raises:
        ImportError: Without the ``[lagrangian]`` extra.
        ValueError: If the Dataset does not follow the schema, or the regions
            label no cell.
    """
    feature = "residence_time"
    validate_trajectory(trajectories)
    with bridge.x64(feature):
        made, names, west = _regions(regions, grid, feature)
        path = _wrapped(_path(trajectories), west)
        values = np.asarray(_region_time(trajectories, path, made, feature))
    return xr.DataArray(
        values,
        dims=("particle", "region"),
        coords={"particle_id": trajectories["particle_id"], "region": names},
        name="residence_time",
        attrs={"long_name": "time spent in the region", "units": "s"},
    )


def connectivity_matrix(
    trajectories: xr.Dataset,
    *,
    regions: Any,
    grid: xr.Dataset | None = None,
    visited: bool = False,
) -> xr.DataArray:
    """The fraction of the particles of each region that reach each region.

    C_ij is the share of the particles that start in region i and are in region
    j at the last time (:func:`tracerax.analysis.connectivity`), or, with
    ``visited``, at any saved time after the first
    (:func:`tracerax.analysis.visited_connectivity`).

    Args:
        trajectories: A trajectory Dataset.
        regions: As for ``residence_time``. Sources and targets are the same.
        grid: As for ``residence_time``.
        visited: Count a visit rather than the end.

    Returns:
        C on ``(source, target)``. Without ``visited`` a row sums to one, less
        the share that ended outside every region. The row of a region without
        particles is NaN.

    Raises:
        ImportError: Without the ``[lagrangian]`` extra.
        ValueError: If the Dataset does not follow the schema, or the regions
            label no cell.
    """
    feature = "connectivity_matrix"
    validate_trajectory(trajectories)
    analysis = bridge.require("tracerax.analysis", feature)
    jnp = bridge.require("jax.numpy", feature)
    with bridge.x64(feature):
        made, names, west = _regions(regions, grid, feature)
        path = _wrapped(_path(trajectories), west)
        start = jnp.asarray(path[0])
        if visited:
            spent = _region_time(trajectories, path, made, feature, after_gaps=True)
            values = analysis.visited_connectivity(start, spent, made)
        else:
            values = analysis.connectivity(start, jnp.asarray(path[-1]), made)
        values = np.asarray(values)
    return xr.DataArray(
        values,
        dims=("source", "target"),
        coords={"source": names, "target": names},
        name="connectivity",
        attrs={
            "long_name": "fraction of the source's particles that reach the target",
            "units": "1",
        },
    )


def ftle(
    ds: xr.Dataset,
    particles: xr.Dataset,
    *,
    integration_time: str | pd.Timedelta,
    u_var: str = "u",
    v_var: str = "v",
    dt: str | pd.Timedelta = "1h",
    method: Method = "rk4",
) -> xr.DataArray:
    """The finite-time Lyapunov exponent at each particle.

    Λ = (1/|T|) ln √λ_max(∇Φᵀ ∇Φ), with Φ the flow map over T, on the sphere
    (:func:`tracerax.analysis.ftle`): the rate at which two neighbours separate.
    Its ridges are transport barriers, such as the edge of an eddy. ∇Φ comes from
    the derivative of the run and not from differences between seeds, so the
    seeds can be as far apart as you like.

    Args:
        ds: The velocity, as for ``advect_particles``.
        particles: The seeds; the run starts from their last time.
        integration_time: T, such as ``"10D"``. With a negative one the ridges
            attract instead of repel.
        u_var: The eastward velocity.
        v_var: The northward velocity.
        dt: The length of a step, which must divide T.
        method: ``"rk4"`` or ``"rk2"``.

    Returns:
        Λ on ``particle`` [s⁻¹], with the seeds' ``lon`` and ``lat`` as
        coordinates. NaN where the path leaves the grid.

    Raises:
        ImportError: Without the ``[lagrangian]`` extra.
        ValueError: If the seeds do not follow the schema, ``dt`` does not
            divide T, or the run leaves the times of ``ds``.
    """
    feature = "ftle"
    validate_trajectory(particles)
    duration = bridge.step_seconds(integration_time)
    step = abs(bridge.step_seconds(dt))
    n_steps = round(abs(duration) / step)
    if n_steps < 1 or not np.isclose(n_steps * step, abs(duration)):
        raise ValueError(f"dt={dt!r} must divide integration_time={integration_time!r}")
    solver = bridge.solver(method, feature)
    analysis = bridge.require("tracerax.analysis", feature)
    jnp = bridge.require("jax.numpy", feature)
    earth = bridge.require("geophysix.earth", feature).SPHERE
    last = particles.isel(time=-1)
    seeds = _path(particles)[-1]
    with bridge.x64(feature):
        velocity, span = bridge.flow(ds, u_var, v_var, last["time"].values, feature)
        bridge.check_span(span, 0.0, duration)
        values = np.asarray(
            analysis.ftle(
                jnp.asarray(seeds),
                velocity,
                t0=0.0,
                duration=duration,
                n_steps=n_steps,
                solver=solver,
                earth=earth,
            )
        )
    return xr.DataArray(
        values,
        dims="particle",
        coords={name: last[name] for name in ("particle_id", "lon", "lat", "time")},
        name="ftle",
        attrs={"long_name": "finite-time Lyapunov exponent", "units": "s-1"},
    )


__all__ = ["connectivity_matrix", "ftle", "pair_dispersion", "residence_time"]
