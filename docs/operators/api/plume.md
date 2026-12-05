# Plume (moved)

The plume operators moved to plumax in [geotoolz#482](https://github.com/jejjohnson/geotoolz/issues/482): `PlumeMask`, `PlumeContours`, `PlumeFootprint`, `PlumeShapeFilter`, `PlumeColumnStats`, `PlumeQNDFeatures`, `ColumnToMass`, `IMEEstimate`, `CrossSectionalFlux` and `WindAdvectionCone` are in `plumax.geo`, and `SBMP` is in `radtrax.geo`. Install them with `pip install "plumax[geo]"` and `pip install "radtrax[geo]"`.

Importing `geoops.plume` raises an `ImportError` that names the new home. geoops cannot re-export them, because plumax and radtrax depend on geoops.

One number changes on the move. `plumax.geo.ColumnToMass` defaults to 288.15 K (the ISA sea level) where `geoops.plume` used 298.15 K, so it gives 3.4 % more mass, and so more IME and flux, unless you pass `temperature_k=298.15`.

See the [plumax](https://github.com/jejjohnson/plumax) and [radtrax](https://github.com/jejjohnson/radtrax) documentation.
