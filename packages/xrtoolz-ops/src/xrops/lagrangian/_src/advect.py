"""Particle advection: a labelled view of tracerax's step on the sphere."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from xrops.lagrangian._src import _tracerax as bridge
from xrops.lagrangian._src.schema import make_trajectory, validate_trajectory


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
    seconds = bridge.step_seconds(dt)
    if steps is not None and steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    solver = bridge.solver(method, feature)
    last = particles.isel(time=-1)
    release = last["time"].values
    start = np.column_stack([last["lon"].values, last["lat"].values]).astype(float)
    advect = bridge.require("tracerax.advect", feature)
    with bridge.x64(feature):
        velocity, span = bridge.flow(ds, u_var, v_var, release, feature)
        n_steps = _count_steps(span, seconds) if steps is None else steps
        if n_steps == 0:
            raise ValueError(f"no step of {dt} fits between the release and the end")
        bridge.check_span(span, 0.0, n_steps * seconds)
        result = advect.integrate(
            bridge.state(start, feature),
            advect.DeterministicSphere(velocity, solver),
            t0=0.0,
            duration=n_steps * seconds,
            step_size=abs(seconds),
            save_every=1,
        )
        path = np.asarray(result.trajectory)
    lon, lat = path[..., 0].T, path[..., 1].T
    west = 0.0 if float(ds["lon"].max()) > 180.0 else -180.0
    nanoseconds = np.rint(np.arange(n_steps + 1) * seconds * 1e9)
    out = make_trajectory(
        (lon - west) % 360.0 + west,
        lat,
        time=release + nanoseconds.astype("timedelta64[ns]"),
        particle_id=last["particle_id"].values,
    )
    lifetime = np.isfinite(lon)[:, 1:].sum(axis=1)
    return out.assign(
        lifetime_steps=(
            "particle",
            lifetime,
            {"long_name": "number of steps before the particle left", "units": "1"},
        )
    )


__all__ = ["Method", "advect_particles"]
