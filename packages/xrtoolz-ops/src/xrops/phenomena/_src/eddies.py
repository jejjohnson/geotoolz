"""Eddies as the closed contours of sea-surface height around one extremum.

The method is that of the closed-contour family, after Chelton et al. (2011) with
the single extremum of Faghmous et al. (2015). `_closed_contours` is one polarity
of one map. To add another method (a threshold on Okubo–Weiss, AMEDA, OpenEddy),
give `detect_eddies` another function with its signature.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import numpy as np
import xarray as xr
from scipy import ndimage

from xrops.phenomena._src.label import label_cells
from xrops.phenomena._src.schema import LonLatGrid, build_objects, keep_events, planes
from xrops.phenomena._src.track import follow


type EddyMethod = Literal["closed_contour"]


@dataclasses.dataclass(frozen=True)
class _Contours:
    """The parameters of the closed contours: m, m, and m²."""

    interval: float
    min_amplitude: float
    max_area: float


def detect_eddies(
    ds: xr.Dataset,
    *,
    ssh_var: str = "ssh",
    method: EddyMethod = "closed_contour",
    min_radius: float | None = None,
    min_lifetime: int | str | None = None,
    min_amplitude: float = 0.01,
    interval: float = 0.01,
    max_radius: float | None = None,
) -> xr.Dataset:
    """Mesoscale eddies in sea-surface height, followed through time.

    On each map, and for highs and lows alike, a contour is lowered from every
    local extremum by ``interval`` at a time. The footprint is all that is inside
    the last contour that

    - is closed: it touches neither land (NaN) nor the edge of the domain, and
      does not go round the globe;
    - holds one eddy: a second extremum that stands ``min_amplitude`` or more
      above the saddle between the two ends the search, and a smaller ripple does
      not;
    - is no larger than ``max_radius``, if given.

    From one map to the next, an eddy is the one of its polarity whose footprint
    it overlaps most. Eddies move about 5 km a day, so daily maps link them and
    maps a month apart do not.

    Args:
        ds: Sea-surface height, or its anomaly, on ``lat``, ``lon`` and optionally
            ``time``. An anomaly finds eddies that a mean current hides, since a
            slope opens the contours.
        ssh_var: The variable, m.
        method: ``"closed_contour"``, the only one yet.
        min_radius: Leaves out eddies whose equal-area radius never reaches it, m.
        min_lifetime: Leaves out eddies that live shorter: a number of maps, or a
            time such as ``"28D"``.
        min_amplitude: The smallest height of an eddy above its last contour, m.
        interval: The step between contours, m. A footprint is found to within one
            step, and the time it takes goes with the number of steps.
        max_radius: The largest equal-area radius of a contour, m.

    Returns:
        The objects Dataset (see `xrops.phenomena`). ``polarity`` is 1 for highs,
        anticyclones in both hemispheres, and −1 for lows. The intensity is the
        height above the last contour, so ``intensity_max`` is the amplitude,
        negative for lows. ``radius`` (event, time) is the equal-area radius, m.
        Where a high and a low both claim a cell, it goes to the one it is higher
        up in, relative to the amplitude.

    Raises:
        ValueError: If the method is unknown, or ``interval`` or
            ``min_amplitude`` is not positive.

    References:
        Chelton et al. (2011), https://doi.org/10.1016/j.pocean.2011.01.002
        Faghmous et al. (2015), https://doi.org/10.1038/sdata.2015.28

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> lat, lon = np.arange(30.0, 36.0, 0.25), np.arange(0.0, 6.0, 0.25)
        >>> r2 = (lat[:, None] - 33.0) ** 2 + (lon - 3.0) ** 2
        >>> ds = xr.Dataset(
        ...     {"ssh": (("lat", "lon"), 0.2 * np.exp(-r2))},
        ...     coords={"lat": lat, "lon": lon},
        ... )
        >>> eddies = detect_eddies(ds)
        >>> eddies.sizes["event"], int(eddies["polarity"][0])
        (1, 1)
    """
    if method != "closed_contour":
        raise ValueError(f"method must be 'closed_contour', got {method!r}")
    if not interval > 0 or not min_amplitude > 0:
        raise ValueError(
            "interval and min_amplitude must be positive heights in metres, got "
            f"{interval} and {min_amplitude}"
        )
    timeless = "time" not in ds[ssh_var].dims
    ssh = planes(ds[ssh_var].compute())
    grid = LonLatGrid.of(ssh)
    largest = np.inf if max_radius is None else np.pi * max_radius**2
    contours = _Contours(interval, min_amplitude, largest)
    # the height above the last contour, 0 outside the eddies
    height = np.zeros(ssh.shape)
    maps = []
    for t, values in enumerate(ssh.values.astype(np.float64)):
        objects, polarity, height[t] = _eddies_of_map(values, grid, contours)
        maps.append((objects, polarity))
    labels, polarity = follow(maps, grid.area)
    smallest = None if min_radius is None else np.pi * min_radius**2
    kept = keep_events(labels, ssh, min_duration=min_lifetime, min_area=smallest)
    # the polarity of the events that are left, in their new order
    _, first = np.unique(kept, return_index=True)
    old = labels.reshape(-1)[first[kept.reshape(-1)[first] > 0]]
    out = build_objects(
        kept,
        ssh,
        intensity=height,
        sign=polarity[old - 1],
        units=ds[ssh_var].attrs.get("units"),
        timeless=timeless,
        attrs={"variable": ssh_var, "method": method},
    )
    out["radius"] = np.sqrt(out["area"] / np.pi)
    out["radius"].attrs = {"long_name": "equal-area radius", "units": "m"}
    return out


def _eddies_of_map(
    ssh: np.ndarray, grid: LonLatGrid, contours: _Contours
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The highs and lows of one map: labels, polarities, and signed heights."""
    high, height, top = _closed_contours(ssh, grid, contours)
    low, depth, bottom = _closed_contours(-ssh, grid, contours)
    # how far up its eddy a cell is, 0 at the contour and 1 at the extremum
    share_high = np.divide(height, top, out=np.zeros_like(height), where=high > 0)
    share_low = np.divide(depth, bottom, out=np.zeros_like(depth), where=low > 0)
    is_low = share_low > share_high
    n_high = int(high.max())
    objects = np.where(is_low, low + n_high, high)
    # a small eddy may lose every cell to a deep one
    used, objects = np.unique(objects, return_inverse=True)
    objects = objects.reshape(ssh.shape)
    if used[0] != 0:
        objects = objects + 1
    polarity = np.where(used[used > 0] > n_high, -1, 1)
    return objects, polarity, np.where(is_low, -depth, height)


def _closed_contours(
    ssh: np.ndarray, grid: LonLatGrid, contours: _Contours
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The highs of a map inside their last closed contour.

    Args:
        ssh: The heights, NaN on land; the negative of a map finds its lows.
        grid: The grid.
        contours: The parameters.

    Returns:
        The label of each cell, its height above the contour of its eddy, and the
        height of the extremum of its eddy above that contour.
    """
    zero = np.zeros(ssh.shape)
    none = np.zeros(ssh.shape, dtype=np.int32)
    wet = np.isfinite(ssh)
    if not wet.any():
        return none, zero, zero
    heights = np.where(wet, ssh, -np.inf)
    row, column = _extrema(heights, grid.periodic)
    peak = heights[row, column]
    border = _border(wet, grid.periodic)
    n = peak.size
    alive = np.ones(n, dtype=bool)
    # the extrema whose contours have ended: no other may grow over them
    over = np.zeros(n, dtype=bool)
    base = np.full(n, np.nan)
    inside = none.copy()
    step = contours.interval
    highest = int(np.ceil(peak.max() / step)) - 1
    lowest = int(np.floor(heights[wet].min() / step))
    for level in step * np.arange(highest, lowest - 1, -1):
        born = np.flatnonzero(alive & (peak > level))
        if not born.size:
            if not (alive & (peak <= level)).any():
                break
            continue
        parts = label_cells(
            (heights > level)[None],
            through_time=False,
            connectivity=8,
            periodic=grid.periodic,
        )[0]
        part = parts[row[born], column[born]]
        size = int(parts.max()) + 1
        # --- the parts that hold no single closed eddy ---
        # two extrema in a part were apart one step higher, so that is where the
        # saddle between them is, to within a step
        tall = peak[born] - (level + step) >= contours.min_amplitude
        ended = np.bincount(part[tall], minlength=size) > 1
        ended |= np.bincount(parts[border], minlength=size) > 0
        if grid.periodic:
            ended[_around_the_globe(parts)] = True
        if np.isfinite(contours.max_area):
            area = np.bincount(parts.ravel(), grid.area.ravel(), minlength=size)
            ended |= area > contours.max_area
        ended[parts[row[over], column[over]]] = True
        over[born[ended[part]]] = True
        alive[born[ended[part]]] = False
        # --- the highest extremum of each other part takes it over ---
        order = np.argsort(-peak[born], kind="stable")
        _, leader = np.unique(part[order], return_index=True)
        leads = np.zeros(born.size, dtype=bool)
        leads[order[leader]] = True
        alive[born[~leads]] = False
        leaders = born[leads & ~ended[part]]
        owner = np.zeros(size, dtype=np.int32)
        owner[parts[row[leaders], column[leaders]]] = leaders + 1
        owned = owner[parts]
        inside = np.where(owned > 0, owned, inside)
        base[leaders] = level
    # --- the eddies that are high enough, and still have a footprint ---
    amplitude = peak - base
    good = np.nan_to_num(amplitude) >= contours.min_amplitude
    good &= np.isin(np.arange(1, n + 1), inside)
    number = np.zeros(n + 1, dtype=np.int32)
    number[1:][good] = np.arange(1, np.count_nonzero(good) + 1)
    labels = number[inside]
    found = labels > 0
    above, top = zero, zero.copy()
    above[found] = ssh[found] - base[inside[found] - 1]
    top[found] = amplitude[inside[found] - 1]
    return labels, above, top


def _around_the_globe(parts: np.ndarray) -> list[int]:
    """The parts with a cell at every longitude: bands, whose contours are open."""
    seam = np.intersect1d(parts[:, 0], parts[:, -1])
    return [p for p in seam if p > 0 and (parts == p).any(axis=0).all()]


def _extrema(heights: np.ndarray, periodic: bool) -> tuple[np.ndarray, np.ndarray]:
    """One cell of each local maximum among the eight neighbours, plateaus too."""
    modes = ("nearest", "wrap" if periodic else "nearest")
    highest = ndimage.maximum_filter(heights, size=3, mode=modes)
    flat = (heights == highest) & np.isfinite(heights)
    plateaus = label_cells(
        flat[None], through_time=False, connectivity=8, periodic=periodic
    )[0]
    number, first = np.unique(plateaus, return_index=True)
    rows, columns = np.unravel_index(first[number > 0], heights.shape)
    return rows, columns


def _border(wet: np.ndarray, periodic: bool) -> np.ndarray:
    """The wet cells next to land or on the edge of the domain."""
    padded = np.pad(wet, 1)
    if periodic:
        padded[1:-1, 0], padded[1:-1, -1] = wet[:, -1], wet[:, 0]
    inner = ndimage.binary_erosion(padded, np.ones((3, 3), dtype=bool))
    return wet & ~inner[1:-1, 1:-1]
