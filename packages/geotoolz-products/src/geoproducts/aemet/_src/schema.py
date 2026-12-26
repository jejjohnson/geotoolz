"""AEMET field-name → canonical :class:`Variable` mappings.

The daily and hourly endpoints overlap conceptually but use different
field names for the same physical quantity (e.g. ``tmed`` daily mean vs
``ta`` instantaneous air temperature). Each endpoint therefore gets its
own mapping so ``AemetSource`` can translate without guessing.
"""

from __future__ import annotations

from collections.abc import Mapping

from geocontracts import (
    AIR_TEMPERATURE,
    AIR_TEMPERATURE_DAILY_MAX,
    AIR_TEMPERATURE_DAILY_MEAN,
    AIR_TEMPERATURE_DAILY_MIN,
    AIR_TEMPERATURE_MAX,
    AIR_TEMPERATURE_MIN,
    DEW_POINT_TEMPERATURE,
    MEAN_SEA_LEVEL_PRESSURE_HPA,
    PRECIPITATION_AMOUNT,
    RELATIVE_HUMIDITY,
    SOIL_TEMPERATURE_5CM,
    SOIL_TEMPERATURE_20CM,
    SUNSHINE_DURATION,
    SUNSHINE_DURATION_DAILY,
    SURFACE_PRESSURE_HPA,
    SURFACE_PRESSURE_MAX_HPA,
    SURFACE_PRESSURE_MIN_HPA,
    SURFACE_SNOW_THICKNESS,
    VISIBILITY,
    WIND_FROM_DIRECTION,
    WIND_FROM_DIRECTION_DAILY,
    WIND_FROM_DIRECTION_OF_GUST,
    WIND_SPEED,
    WIND_SPEED_DAILY_MEAN,
    WIND_SPEED_OF_GUST,
    WIND_SPEED_OF_GUST_DAILY,
    Variable,
)


HOURLY_FIELDS: Mapping[str, Variable] = {
    "ta": AIR_TEMPERATURE,
    "tamin": AIR_TEMPERATURE_MIN,
    "tamax": AIR_TEMPERATURE_MAX,
    "tpr": DEW_POINT_TEMPERATURE,
    "hr": RELATIVE_HUMIDITY,
    "prec": PRECIPITATION_AMOUNT,
    "pres": SURFACE_PRESSURE_HPA,
    "pres_nmar": MEAN_SEA_LEVEL_PRESSURE_HPA,
    "vv": WIND_SPEED,
    "dv": WIND_FROM_DIRECTION,
    "vmax": WIND_SPEED_OF_GUST,
    "dmax": WIND_FROM_DIRECTION_OF_GUST,
    "inso": SUNSHINE_DURATION,
    "vis": VISIBILITY,
    "nieve": SURFACE_SNOW_THICKNESS,
    "tss5cm": SOIL_TEMPERATURE_5CM,
    "tss20cm": SOIL_TEMPERATURE_20CM,
}


DAILY_FIELDS: Mapping[str, Variable] = {
    "tmed": AIR_TEMPERATURE_DAILY_MEAN,
    "tmin": AIR_TEMPERATURE_DAILY_MIN,
    "tmax": AIR_TEMPERATURE_DAILY_MAX,
    "prec": PRECIPITATION_AMOUNT,
    "velmedia": WIND_SPEED_DAILY_MEAN,
    "racha": WIND_SPEED_OF_GUST_DAILY,
    "dir": WIND_FROM_DIRECTION_DAILY,
    "presMax": SURFACE_PRESSURE_MAX_HPA,
    "presMin": SURFACE_PRESSURE_MIN_HPA,
    "sol": SUNSHINE_DURATION_DAILY,
}


# Daily endpoint extras that are useful but not numeric (hour-of-extreme
# strings). Kept as a separate set so the loader can pass them through
# without attempting float conversion.
DAILY_PASSTHROUGH_FIELDS: frozenset[str] = frozenset(
    {"horatmin", "horatmax", "horaracha", "horaPresMax", "horaPresMin"}
)


# Monthly-annual endpoint — same physical quantities as daily but
# aggregated; AEMET uses a different field vocabulary.
MONTHLY_FIELDS: Mapping[str, Variable] = {
    # ``tm_mes`` is the monthly mean; ``tm_min`` / ``tm_max`` are the
    # *means of daily* min/max over the month (the usual climate
    # quantities). ``ta_min`` / ``ta_max`` are the *absolute* extremes
    # of the month, annotated with their day (``"-1.8(23)"``); the day
    # goes to ``MONTHLY_DAY_FIELDS``.
    "tm_mes": AIR_TEMPERATURE_DAILY_MEAN,
    "tm_min": AIR_TEMPERATURE_DAILY_MIN,
    "tm_max": AIR_TEMPERATURE_DAILY_MAX,
    "ta_min": AIR_TEMPERATURE_MIN,
    "ta_max": AIR_TEMPERATURE_MAX,
    "p_mes": PRECIPITATION_AMOUNT,
    "w_med": WIND_SPEED_DAILY_MEAN,
    "w_racha": WIND_SPEED_OF_GUST_DAILY,
    "q_med": SURFACE_PRESSURE_HPA,
    "q_max": SURFACE_PRESSURE_MAX_HPA,
    "q_min": SURFACE_PRESSURE_MIN_HPA,
    "hr": RELATIVE_HUMIDITY,
    "inso": SUNSHINE_DURATION_DAILY,
}


# Monthly fields with no entry in the Variable registry: AEMET name →
# (output name, long name, units). The counts carry ``units="1"``, not
# ``"days"``, which xarray would decode to a timedelta.
MONTHLY_EXTRA_FIELDS: Mapping[str, tuple[str, str, str]] = {
    "p_max": (
        "precipitation_amount_daily_max",
        "Largest daily precipitation of the month",
        "mm",
    ),
    "np_010": ("days_precip_ge_1mm", "Days with 1 mm of precipitation or more", "1"),
    "np_100": ("days_precip_ge_10mm", "Days with 10 mm of precipitation or more", "1"),
    "np_300": ("days_precip_ge_30mm", "Days with 30 mm of precipitation or more", "1"),
    "nt_30": ("days_tmax_ge_30c", "Days with a maximum of 30 degC or more", "1"),
    "nt_00": ("days_tmin_le_0c", "Days with a minimum of 0 degC or less", "1"),
    "nw_55": ("days_wind_ge_55kmh", "Days with wind of 55 km/h or more", "1"),
    "nw_91": ("days_wind_ge_91kmh", "Days with wind of 91 km/h or more", "1"),
}


# Monthly fields annotated with the day of the extreme: AEMET name → the
# variable that holds that day, ``<variable>_day``.
MONTHLY_DAY_FIELDS: Mapping[str, str] = {
    field: f"{name}_day"
    for field, name in {
        "ta_min": AIR_TEMPERATURE_MIN.name,
        "ta_max": AIR_TEMPERATURE_MAX.name,
        "p_max": MONTHLY_EXTRA_FIELDS["p_max"][0],
        "w_racha": WIND_SPEED_OF_GUST_DAILY.name,
        "q_max": SURFACE_PRESSURE_MAX_HPA.name,
        "q_min": SURFACE_PRESSURE_MIN_HPA.name,
    }.items()
}


# What `AemetSource.get_monthly` returns beside `MONTHLY_FIELDS`: output
# name → attributes.
MONTHLY_EXTRA_ATTRS: Mapping[str, Mapping[str, str]] = {
    **{
        name: {"long_name": long_name, "units": units}
        for name, long_name, units in MONTHLY_EXTRA_FIELDS.values()
    },
    WIND_FROM_DIRECTION_OF_GUST.name: WIND_FROM_DIRECTION_OF_GUST.cf_attrs(),
    **{
        name: {"long_name": f"Day of the month of {name.removesuffix('_day')}"}
        | {"units": "1"}
        for name in MONTHLY_DAY_FIELDS.values()
    },
}


# Climate-normals endpoint. AEMET returns a 12-month climatology per
# station with its own field vocabulary; map the surfaced fields to the
# same canonical Variables the catalog advertises for ``aemet_normals``
# so normals datasets are consistent with the other climatological
# endpoints (and filterable by ``Variable`` / canonical name).
NORMALS_FIELDS: Mapping[str, Variable] = {
    "tm_mes": AIR_TEMPERATURE_DAILY_MEAN,
    "ta_min": AIR_TEMPERATURE_DAILY_MIN,
    "ta_max": AIR_TEMPERATURE_DAILY_MAX,
    "p_mes": PRECIPITATION_AMOUNT,
    "inso": SUNSHINE_DURATION_DAILY,
}


def canonical_for(endpoint: str, field: str) -> Variable | None:
    """Return the canonical :class:`Variable` for ``field`` in ``endpoint``.

    ``endpoint`` is one of ``"hourly"``, ``"daily"``, ``"monthly"``,
    ``"normals"``. Returns ``None`` for fields that aren't mapped (station
    metadata, hour-of-extreme columns, AEMET-internal extras).
    """
    match endpoint:
        case "hourly":
            return HOURLY_FIELDS.get(field)
        case "daily":
            return DAILY_FIELDS.get(field)
        case "monthly":
            return MONTHLY_FIELDS.get(field)
        case "normals":
            return NORMALS_FIELDS.get(field)
        case _:
            raise ValueError(f"unknown endpoint: {endpoint!r}")
