"""Private bridge to tracerax: a velocity Dataset, and regions, on its terms.

tracerax (the ``[lagrangian]`` extra) runs on JAX, which the base install of
xrops leaves out (geostack gate B1), so nothing here imports it at module
import. Every call runs under ``jax.enable_x64``: in float32 a longitude near
180° resolves about 2 m, which a long run adds up.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

from xrops.utils._src.optional_imports import _require_optional


#: The explicit Runge–Kutta solvers, by the name `advect_particles` takes.
METHODS: dict[str, tuple[str, str]] = {
    "rk2": ("integrix.march", "RK2Heun"),
    "rk4": ("integrix.march", "RK4Classic"),
}


def require(module: str, feature: str) -> Any:
    """``module``, or an ImportError naming the ``[lagrangian]`` extra."""
    return _require_optional(
        module, extra="lagrangian", feature=feature, package="tracerax"
    )


def x64(feature: str) -> Any:
    """The ``jax.enable_x64(True)`` context, scoped to one call."""
    return require("jax", feature).enable_x64(True)


def solver(method: str, feature: str) -> Any:
    """The solver of a method.

    Raises:
        ValueError: If the method is unknown.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {tuple(METHODS)}, got {method!r}")
    module, name = METHODS[method]
    return getattr(require(module, feature), name)()


def step_seconds(dt: Any) -> float:
    """``dt`` in seconds, signed.

    Raises:
        ValueError: If it is not a time step other than zero.
    """
    seconds = pd.Timedelta(dt).total_seconds()
    if not np.isfinite(seconds) or seconds == 0.0:
        raise ValueError(f"dt must be a time step other than 0, got {dt!r}")
    return seconds


class Flow(NamedTuple):
    """A gridded velocity, and the seconds from the start its samples cover.

    ``span`` is ``None`` for a steady flow, which any time reads.
    """

    velocity: Any
    span: tuple[float, float] | None


def flow(ds: xr.Dataset, u_var: str, v_var: str, start: Any, feature: str) -> Flow:
    """(u, v) of a Dataset as a function of time and (longitude, latitude).

    It is linear in time and bilinear in space. A particle outside the grid or
    the times reads NaN. A missing sample (land) is left out and the weights of
    the others are scaled up, so a particle reads NaN only where all are missing.

    Args:
        ds: The Dataset, with 1-D ``lon`` and ``lat`` and, for an unsteady flow,
            ``time``.
        u_var: The eastward velocity [m s⁻¹].
        v_var: The northward velocity [m s⁻¹].
        start: The ``datetime64`` time from which seconds are counted.
        feature: The name of the caller, for the errors.

    Raises:
        KeyError: If a variable is missing.
        ValueError: If a velocity has other dims, or ``time`` is not datetime64.
    """
    jnp = require("jax.numpy", feature)
    geometry = require("functax.geometry", feature)
    interp = require("functax.interp", feature)
    gridded = require("tracerax.velocity", feature).GriddedVelocity

    missing = [name for name in (u_var, v_var) if name not in ds]
    if missing:
        raise KeyError(f"ds has no velocity variable {missing}")
    steady = "time" not in ds[u_var].dims and "time" not in ds[v_var].dims
    dims = ("lat", "lon") if steady else ("time", "lat", "lon")
    fields = []
    for name in (u_var, v_var):
        if set(ds[name].dims) != set(dims):
            raise ValueError(
                f"{name!r} must have the dims {dims}, got {ds[name].dims}: select "
                "one depth or member first"
            )
        values = ds[name].transpose(*dims).values.astype(float)
        fields.append(values[None] if steady else values)
    if steady:
        seconds = np.zeros(1)
    else:
        if ds["time"].dtype.kind != "M":
            raise ValueError(f"'time' must be datetime64, got {ds['time'].dtype}")
        seconds = (ds["time"].values - start) / np.timedelta64(1, "s")
        # one snapshot is a steady flow
        steady = seconds.size == 1
    grid = geometry.RectilinearGrid(
        (
            geometry.Axis(jnp.asarray(seconds)),
            geometry.Axis(jnp.asarray(ds["lat"].values.astype(float))),
            # it closes on itself when the nodes go round the Earth
            geometry.Axis(jnp.asarray(ds["lon"].values.astype(float)), period=360.0),
        )
    )
    read = gridded.fit(
        (grid, grid),
        tuple(jnp.asarray(field) for field in fields),
        policies=interp.Policies(outside="nan", missing="renormalise"),
    )
    low, high = float(seconds.min()), float(seconds.max())

    def velocity(t: Any, position: Any) -> Any:
        # the last stage of a run that ends on the last sample may round past it
        return read(jnp.clip(t, low, high), position)

    return Flow(velocity, None if steady else (low, high))


def check_span(span: tuple[float, float] | None, first: float, last: float) -> None:
    """Raise when a run leaves the times of its flow.

    Raises:
        ValueError: If it does.
    """
    if span is None:
        return
    low, high = span
    # a sum of decimal seconds rounds; `flow` clips the time to the span
    rounding = 1e-6
    if min(first, last) < low - rounding or max(first, last) > high + rounding:
        raise ValueError(
            "the run leaves the times of the velocity: it covers "
            f"{min(first, last):g} s to {max(first, last):g} s from the release, "
            f"and ds covers {low:g} s to {high:g} s"
        )


def state(position: Any, feature: str, *, release_time: Any = 0.0) -> Any:
    """Particles at (longitude, latitude), inactive where a position is NaN."""
    jnp = require("jax.numpy", feature)
    particles = require("tracerax.particles", feature)
    n_particles = position.shape[0]
    return particles.ParticleState(
        position=jnp.asarray(position),
        velocity=jnp.zeros(position.shape),
        mass=jnp.ones(n_particles),
        release_time=jnp.full(n_particles, release_time, dtype=float),
        active=jnp.isfinite(position).all(axis=1),
    )
