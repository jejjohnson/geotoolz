"""Particle advection: a labelled view of tracerax's step on the sphere."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr

from xrops.lagrangian._src import _tracerax as bridge
from xrops.lagrangian._src.schema import (
    make_trajectory,
    path_of,
    validate_trajectory,
)


Method = Literal["rk4", "rk2"]


def _count_steps(span: tuple[float, float] | None, dt: float) -> int:
    """How many steps of ``dt`` fit between the release and the end of the flow."""
    if span is None:
        raise ValueError("a steady velocity has no last time: give steps=")
    # the tolerance keeps the last step when dt divides the span
    return max(int((span[1] if dt > 0 else span[0]) / dt + 1e-9), 0)


def advect_particles(
    ds: xr.Dataset,
    particles: xr.Dataset,
    *,
    u_var: str = "u",
    v_var: str = "v",
    dt: str | pd.Timedelta = "1h",
    steps: int | None = None,
    method: Method = "rk4",
) -> xr.Dataset:
    """Carry particles along a gridded surface velocity.

    dx/dt = u(t, x) on the sphere, one explicit Runge–Kutta step per ``dt``, by
    :class:`tracerax.advect.DeterministicSphere`: positions move as unit vectors,
    so a path over a pole or the date line is as good as any other. The velocity
    is bilinear in space and linear in time.

    Args:
        ds: The velocity, eastward and northward [m s⁻¹], on 1-D ``lat`` and
            ``lon`` and, unless it is steady, ``time``. Longitudes that go round
            the Earth (nodes every d°, at most d° short of 360°) are periodic.
        particles: A trajectory Dataset, such as the seeds of
            ``seed_particles``. The run starts from its last time, so the
            result of one run can start the next.
        u_var: The eastward velocity.
        v_var: The northward velocity.
        dt: The time step. A negative one, such as ``"-1h"``, runs backward: where
            did this water come from?
        steps: The number of steps, or ``None`` for as many as fit in the times
            of ``ds``.
        method: ``"rk4"`` or ``"rk2"`` (Heun).

    Returns:
        A trajectory Dataset with the start and every step, and
        ``lifetime_steps(particle)``, how many steps each particle took. A
        particle that leaves the grid, or whose four neighbours are all missing
        (land), is NaN from then on. Longitudes are in [0°, 360°) when those of
        ``ds`` go past 180°, else in [−180°, 180°).

    Raises:
        ImportError: Without the ``[lagrangian]`` extra.
        ValueError: If ``particles`` does not follow the schema, the run leaves
            the times of ``ds``, or an argument is out of its range.

    Example:
        A drifter at the equator, in 1 m s⁻¹ eastward for a day:

        >>> import numpy as np
        >>> import xarray as xr
        >>> from xrops.lagrangian import seed_particles
        >>> ds = xr.Dataset(
        ...     {"u": (("lat", "lon"), np.ones((3, 5))),
        ...      "v": (("lat", "lon"), np.zeros((3, 5)))},
        ...     coords={"lat": [-1.0, 0.0, 1.0], "lon": np.arange(5.0)})
        >>> start = seed_particles(ds, strategy="explicit", lon=[1.0], lat=[0.0],
        ...                        time="2020-01-01")
        >>> path = advect_particles(ds, start, steps=24)
        >>> round(float(path["lon"][0, -1]), 3)
        1.777
    """
    feature = "advect_particles"
    validate_trajectory(particles)
    if steps is not None and steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    last = particles.isel(time=[-1])
    return _run(ds, last, u_var, v_var, dt, steps, method, feature)[0]


def advect_releases(
    ds: xr.Dataset,
    particles: xr.Dataset,
    *,
    steps: int,
    u_var: str = "u",
    v_var: str = "v",
    dt: str | pd.Timedelta = "1h",
    method: Method = "rk4",
) -> list[xr.Dataset]:
    """Carry particles from each of several release times, in one compiled run.

    A particle starts at every position of ``particles``, at its own time, and moves
    for ``steps`` steps. The tracks are those of one ``advect_particles`` per time,
    which would fit the velocity and compile the run again each time.

    To score a current against drifters, release on the drifters every few days: a
    long track mostly says that the ocean is chaotic.

    Args:
        ds: The velocity, as for ``advect_particles``.
        particles: A trajectory Dataset whose times are the release times, such as
            ``drifters.sel(time=releases)``. A particle is not released where its
            position is NaN.
        steps: The number of steps of each release.
        u_var: The eastward velocity.
        v_var: The northward velocity.
        dt: The time step, negative to run backward.
        method: ``"rk4"`` or ``"rk2"`` (Heun).

    Returns:
        One trajectory Dataset per release time, in their order, as
        ``advect_particles`` returns it. Each holds every particle, NaN throughout
        where it was not released.

    Raises:
        ImportError: Without the ``[lagrangian]`` extra.
        ValueError: As ``advect_particles`` does, or if there is no release time.

    Example:
        A drifter in 1 m s⁻¹ eastward, released again where it was a day later:

        >>> import numpy as np
        >>> import xarray as xr
        >>> from xrops.lagrangian import make_trajectory
        >>> ds = xr.Dataset(
        ...     {"u": (("lat", "lon"), np.ones((3, 5))),
        ...      "v": (("lat", "lon"), np.zeros((3, 5)))},
        ...     coords={"lat": [-1.0, 0.0, 1.0], "lon": np.arange(5.0)})
        >>> days = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")
        >>> drifter = make_trajectory([[1.0, 2.0]], [[0.0, 0.0]], time=days)
        >>> tracks = advect_releases(ds, drifter, steps=24)
        >>> [round(float(track["lon"][0, -1]), 3) for track in tracks]
        [1.777, 2.777]
    """
    feature = "advect_releases"
    validate_trajectory(particles)
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    if not particles.sizes["time"]:
        raise ValueError("particles has no time to release them at")
    return _run(ds, particles, u_var, v_var, dt, steps, method, feature)


def _run(
    ds: xr.Dataset,
    releases: xr.Dataset,
    u_var: str,
    v_var: str,
    dt: str | pd.Timedelta,
    steps: int | None,
    method: str,
    feature: str,
) -> list[xr.Dataset]:
    """One track Dataset per time of ``releases``."""
    seconds = bridge.step_seconds(dt)
    solver = bridge.solver(method, feature)
    times = releases["time"].values
    starts = path_of(releases)
    advect = bridge.require("tracerax.advect", feature)
    jax = bridge.require("jax", feature)
    with bridge.x64(feature):
        velocity, span = bridge.flow(ds, u_var, v_var, times[0], feature)
        n_steps = _count_steps(span, seconds) if steps is None else steps
        if n_steps == 0:
            raise ValueError(f"no step of {dt} fits between the release and the end")
        begins = (times - times[0]) / np.timedelta64(1, "s")
        for begin in begins:
            # on the clock of each release, which the error names
            left = None if span is None else (span[0] - begin, span[1] - begin)
            bridge.check_span(left, 0.0, n_steps * seconds)

        def run(begin: Any, start: Any) -> Any:
            return advect.integrate(
                bridge.state(start, feature, release_time=begin),
                advect.DeterministicSphere(velocity, solver),
                t0=begin,
                duration=n_steps * seconds,
                step_size=abs(seconds),
                save_every=1,
            ).trajectory

        # (release, time, particle, 2)
        paths = np.asarray(jax.vmap(run)(begins, starts))
    west = 0.0 if float(ds["lon"].max()) > 180.0 else -180.0
    nanoseconds = np.rint(np.arange(n_steps + 1) * seconds * 1e9)
    offsets = nanoseconds.astype("timedelta64[ns]")
    ids = releases["particle_id"].values
    return [
        _tracks(path, release + offsets, ids, west)
        for path, release in zip(paths, times, strict=True)
    ]


def _tracks(
    path: np.ndarray, times: np.ndarray, ids: np.ndarray, west: float
) -> xr.Dataset:
    """The trajectory Dataset of positions (time, particle, 2)."""
    lon, lat = path[..., 0].T, path[..., 1].T
    out = make_trajectory((lon - west) % 360.0 + west, lat, time=times, particle_id=ids)
    lifetime = np.isfinite(lon)[:, 1:].sum(axis=1)
    return out.assign(
        lifetime_steps=(
            "particle",
            lifetime,
            {"long_name": "number of steps before the particle left", "units": "1"},
        )
    )


__all__ = ["Method", "advect_particles", "advect_releases"]
