"""Marine heatwaves after Hobday et al. (2016), as events in space and time.

The percentile climatology and the runs of days are diagnostix's; here are the
calendar, the coordinates and the labels in space.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr
from diagnostix.climate import (
    calendar_day,
    climatology,
    percentile_climatology,
    runs,
    smooth_climatology,
)

from xrops._src.calendar import DAYS_OF_YEAR, day_of_year
from xrops.phenomena._src.label import label_cells
from xrops.phenomena._src.schema import LonLatGrid, build_objects, keep_events, planes


def heatwave_climatology(
    ds: xr.Dataset,
    *,
    sst_var: str = "sst",
    percentile: float = 90.0,
    half_window: int = 5,
    smoothing: int = 31,
) -> xr.Dataset:
    """The mean and the threshold of each day of the year, for heatwaves.

    Both are taken over the days of all years within ``half_window`` of the day,
    then smoothed over ``smoothing`` days (Hobday et al. 2016). Pass a base period,
    30 years where there are that many: ``ds.sel(time=slice("1991", "2020"))``.

    Args:
        ds: Daily temperature with a ``time`` dimension, NaN where unknown.
        sst_var: The variable.
        percentile: The percentile of the threshold, 0 to 100.
        half_window: The days on either side of a day that count for it.
        smoothing: The length of the running mean, days, odd; 1 for none.

    Returns:
        ``climatology`` and ``threshold`` on ``dayofyear`` and the other dims, in
        the unit of the variable. 29 February is day 60 of every year.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> time = np.arange("2000-01-01", "2004-01-01", dtype="datetime64[D]")
        >>> sst = 15.0 + np.arange(time.size) % 2
        >>> ds = xr.Dataset({"sst": ("time", sst)}, {"time": time.astype("M8[ns]")})
        >>> out = heatwave_climatology(ds, smoothing=1)
        >>> out["climatology"].sizes["dayofyear"], float(out["threshold"][0])
        (366, 16.0)
    """
    sst = ds[sst_var].compute()
    slot = np.asarray(day_of_year(sst["time"]))
    n_slots = DAYS_OF_YEAR.get(sst["time"].dt.calendar, 366)

    def kernel(x: np.ndarray) -> Any:
        known = ~np.isnan(x)
        daily = climatology(x, slot, n_slots=n_slots, valid=known)
        high = percentile_climatology(
            x,
            slot,
            q=percentile / 100.0,
            half_window=half_window,
            n_slots=n_slots,
            valid=known,
        )
        # weighted by its counts, the running mean of the daily means is the mean
        # of the samples in the window
        mean = smooth_climatology(daily, 2 * half_window + 1)
        return tuple(smooth_climatology(c, smoothing).mean for c in (mean, high))

    mean, high = xr.apply_ufunc(
        kernel,
        sst,
        input_core_dims=[["time"]],
        output_core_dims=[["dayofyear"], ["dayofyear"]],
        keep_attrs=True,
    )
    out = xr.Dataset({"climatology": mean, "threshold": high})
    out = out.assign_coords(dayofyear=np.arange(1, n_slots + 1))
    out.attrs = {"variable": sst_var, "percentile": percentile}
    return out.transpose("dayofyear", ...)


def _day_in(times: xr.DataArray, n_days: int) -> xr.DataArray:
    """The day of each date in a climatology of ``n_days``.

    Raises:
        ValueError: If the climatology is of a calendar with other dates.
    """
    own = DAYS_OF_YEAR.get(times.dt.calendar, 366)
    if own == n_days:
        day = day_of_year(times)
    elif (own, n_days) == (365, 366):
        # the same dates but 29 February, which is 60 in the climatology
        day = calendar_day(times.dt.month, times.dt.day).rename("dayofyear")
    else:
        raise ValueError(
            f"the climatology has {n_days} days and the calendar of the data {own}: "
            "convert the data with ds.convert_calendar first"
        )
    return day.drop_vars("dayofyear", errors="ignore")


def detect_marine_heatwaves(
    ds: xr.Dataset,
    *,
    sst_var: str = "sst",
    climatology: xr.Dataset | None = None,
    percentile: float = 90.0,
    min_duration: int = 5,
    max_gap: int = 2,
    min_area: float | None = None,
) -> xr.Dataset:
    """Marine heatwaves: warm days in a row, joined in space.

    In each cell, a heatwave is ``min_duration`` days or more above the threshold
    of the day of the year, and two of them with ``max_gap`` days or fewer between
    count as one (Hobday et al. 2016). Cells that are in one on the same day and
    touch, or on days in a row, then belong to the same event, so an event can
    last longer, and move further, than the heatwave of any one cell.

    Args:
        ds: Daily temperature on ``time``, ``lat``, ``lon``, one map a day.
        sst_var: The variable.
        climatology: ``climatology`` and ``threshold``, as `heatwave_climatology`
            gives them. If not given, they are those of ``ds``. To score a model,
            give both datasets the climatology of the reference, or a bias is lost
            in the model's own threshold. Data without leap days can take one
            with them.
        percentile: The percentile of the threshold, 0 to 100; it has no effect
            with a ``climatology``.
        min_duration: The shortest heatwave of a cell, days.
        max_gap: The longest gap that is bridged, days.
        min_area: Leaves out events whose area never reaches it, m².

    Returns:
        The objects Dataset (see `xrops.phenomena`). The intensity is the departure
        from the climatological mean, not from the threshold. A day that is NaN is
        in no heatwave and ends one.

    Raises:
        ValueError: If the times are not one day apart, or ``climatology`` has no
            ``climatology`` and ``threshold`` on ``dayofyear``, or is of another
            calendar.

    References:
        Hobday et al. (2016), https://doi.org/10.1016/j.pocean.2015.12.014

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> time = np.arange("2000-01-01", "2006-01-01", dtype="datetime64[D]")
        >>> sst = np.full((time.size, 3, 4), 15.0)
        >>> sst[900:910, 1, 1:3] += 3.0
        >>> ds = xr.Dataset(
        ...     {"sst": (("time", "lat", "lon"), sst)},
        ...     coords={"time": time.astype("M8[ns]"), "lat": [40.0, 41.0, 42.0],
        ...             "lon": [0.0, 1.0, 2.0, 3.0]},
        ... )
        >>> waves = detect_marine_heatwaves(ds)
        >>> waves.sizes["event"], int(waves["duration"][0].dt.days)
        (1, 10)
    """
    if "time" not in ds[sst_var].dims:
        raise ValueError(f"{sst_var!r} needs a 'time' dimension")
    sst = planes(ds[sst_var].compute())
    steps = sst["time"].diff("time")
    if not (steps == np.timedelta64(1, "D")).all():
        raise ValueError(
            "heatwaves need one map for each day: reindex the times to daily, with "
            "NaN where there is no map"
        )
    if climatology is None:
        climatology = heatwave_climatology(ds, sst_var=sst_var, percentile=percentile)
    missing = {"climatology", "threshold"} - set(climatology.data_vars)
    if missing or "dayofyear" not in climatology.dims:
        raise ValueError(
            "climatology must have 'climatology' and 'threshold' on 'dayofyear', as "
            "heatwave_climatology gives them"
        )
    daily = climatology[["climatology", "threshold"]].compute()
    # arithmetic would drop the cells that only one of them has
    xr.align(sst, daily, join="exact", exclude={"time", "dayofyear"})
    # --- the climatology on each date, NaN where it has no such day ---
    day = _day_in(sst["time"], int(daily["dayofyear"].max()))
    wanted = np.unique(np.concatenate([daily["dayofyear"].values, day.values]))
    daily = daily.reindex(dayofyear=wanted).sel(dayofyear=day).drop_vars("dayofyear")
    daily = daily.transpose(*sst.dims)
    departure = sst.values - daily["climatology"].values
    hot = sst.values > daily["threshold"].values
    known = np.isfinite(departure) & np.isfinite(daily["threshold"].values)
    waves = runs(hot, min_length=min_duration, max_gap=max_gap, valid=known, axis=0)
    labels = label_cells(
        waves > 0,
        through_time=True,
        connectivity=8,
        periodic=LonLatGrid.of(sst).periodic,
    )
    labels = keep_events(labels, sst, min_duration=None, min_area=min_area)
    return build_objects(
        labels,
        sst,
        intensity=departure,
        sign=1.0,
        units=ds[sst_var].attrs.get("units"),
        timeless=False,
        attrs={"variable": sst_var},
    )
