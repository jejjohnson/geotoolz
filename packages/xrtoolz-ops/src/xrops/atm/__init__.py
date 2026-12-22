"""Atmospheric physics operators.

Layer-0 primitives are implemented in :mod:`xrops.atm._src` and
re-exported here.

Content:

- ``open_wrfout``: WRF-ARW ``wrfout`` → CF Dataset on ``(time, level, y,
  x)`` (time decode, destagger, physical temperature / pressure, height
  above ground), with the ``destagger`` / ``wrf_time`` / ``wrf_wind`` /
  ``wrf_height_agl`` / ``wrf_temperature`` helpers it is built from.
- Wind diagnostics: ``wind_speed``, ``wind_direction`` (meteorological
  "from" bearing by default) and their inverse ``wind_components``.
- Vertical-column diagnostics: ``column_integral`` (the trapezoid
  rule), ``hypsometric_height`` (pressure levels → geopotential
  height) and ``pbl_height_bulk_richardson``.
- Thermodynamics on pressure levels: ``potential_temperature``,
  ``equivalent_potential_temperature``, ``virtual_temperature``,
  ``saturation_vapour_pressure``, ``relative_humidity``,
  ``vertical_velocity_hydrostatic``,
  ``total_column_water`` and ``integrated_water_transport``. The lapse
  rate is :func:`xrops.ocn.lapse_rate`, with ``positive="up"`` on
  heights.
- Layer-1 ``Operator`` wrappers (:mod:`xrops.atm.operators`), all
  re-exported here.

Trace-gas physics lives under :mod:`xrops.atm.gas`.
"""

from xrops.atm._src.thermodynamics import (
    equivalent_potential_temperature,
    integrated_water_transport,
    potential_temperature,
    relative_humidity,
    saturation_vapour_pressure,
    total_column_water,
    vertical_velocity_hydrostatic,
    virtual_temperature,
)
from xrops.atm._src.vertical import (
    column_integral,
    hypsometric_height,
    pbl_height_bulk_richardson,
)
from xrops.atm._src.wind import wind_components, wind_direction, wind_speed
from xrops.atm._src.wrf import (
    destagger,
    open_wrfout,
    wrf_height_agl,
    wrf_temperature,
    wrf_time,
    wrf_wind,
)
from xrops.atm.operators import (
    ColumnIntegral,
    EquivalentPotentialTemperature,
    HypsometricHeight,
    IntegratedWaterTransport,
    PBLHeightBulkRichardson,
    PotentialTemperature,
    RelativeHumidity,
    SaturationVapourPressure,
    TotalColumnWater,
    VerticalVelocityHydrostatic,
    VirtualTemperature,
    WindComponents,
    WindDirection,
    WindSpeed,
)


__all__ = [
    "ColumnIntegral",
    "EquivalentPotentialTemperature",
    "HypsometricHeight",
    "IntegratedWaterTransport",
    "PBLHeightBulkRichardson",
    "PotentialTemperature",
    "RelativeHumidity",
    "SaturationVapourPressure",
    "TotalColumnWater",
    "VerticalVelocityHydrostatic",
    "VirtualTemperature",
    "WindComponents",
    "WindDirection",
    "WindSpeed",
    "column_integral",
    "destagger",
    "equivalent_potential_temperature",
    "hypsometric_height",
    "integrated_water_transport",
    "open_wrfout",
    "pbl_height_bulk_richardson",
    "potential_temperature",
    "relative_humidity",
    "saturation_vapour_pressure",
    "total_column_water",
    "vertical_velocity_hydrostatic",
    "virtual_temperature",
    "wind_components",
    "wind_direction",
    "wind_speed",
    "wrf_height_agl",
    "wrf_temperature",
    "wrf_time",
    "wrf_wind",
]
