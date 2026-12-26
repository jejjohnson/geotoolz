# API reference

## `geoproducts`

The reader base class and `stack`. The contract is in
[Concepts](concepts.md).

::: geoproducts.ProductReader
::: geoproducts.ProductContract
::: geoproducts.stack

## `geoproducts.toy_sensor`

The in-memory reference readers: `Reader` on an affine grid, and
`SwathReader`, the same bands in sensor geometry (a `geoarray.GeoSwath`).

::: geoproducts.toy_sensor.Reader
::: geoproducts.toy_sensor.SwathReader
::: geoproducts.toy_sensor.presets

## `geoproducts.goes`

GOES-R ABI L1b and L2 readers, NOAA bucket helpers, recipes and presets
([guide](goes.md)).

::: geoproducts.goes.l1b
::: geoproducts.goes.l2
::: geoproducts.goes.aws
::: geoproducts.goes.recipes
::: geoproducts.goes.presets
::: geoproducts.goes.constants

## `geoproducts.himawari`

Himawari AHI HSD and L2 readers, NOAA bucket helpers, recipes and presets
([guide](himawari.md)).

::: geoproducts.himawari.reader
::: geoproducts.himawari.l2
::: geoproducts.himawari.aws
::: geoproducts.himawari.recipes
::: geoproducts.himawari.presets
::: geoproducts.himawari.constants

## `geoproducts.sentinel1`

The Sentinel-1 GRD reader: annotation, calibration and noise as arrays, and the digital numbers as a `geoarray.Scene` ([guide](sentinel1.md)).

::: geoproducts.sentinel1

## `geoproducts.emit`

The EMIT L1B radiance reader: the swath in sensor geometry as a `geoarray.Scene`, with its GLT and, from the OBS file, the sun and sensor angles ([guide](emit.md); `[emit]` extra).

::: geoproducts.emit

## Archive sources

What the archive services below take and describe ([guide](archives.md)).

::: geoproducts.DataSource
::: geoproducts.DatasetInfo
::: geoproducts.DatasetKind
::: geoproducts.Request
::: geoproducts.Station
::: geoproducts.StationCollection
::: geoproducts.CatalogEntry
::: geoproducts.all_entries
::: geoproducts.describe

## `geoproducts.cmems`

::: geoproducts.cmems

## `geoproducts.cds`

::: geoproducts.cds

## `geoproducts.aemet`

::: geoproducts.aemet

## `geoproducts.gebco`

GEBCO and ETOPO bathymetry ([guide](archives.md#bathymetry)).

::: geoproducts.gebco

## `geoproducts.local`

Methane L2 files on disk ([guide](local-methane.md)).

::: geoproducts.local

## `geoproducts.carbonmapper`

The Carbon Mapper plume catalogue and STAC client, typed records and
rasters ([guide](carbonmapper.md); `[carbonmapper]` extra).

::: geoproducts.carbonmapper.config
::: geoproducts.carbonmapper.api_queries
::: geoproducts.carbonmapper.download
::: geoproducts.carbonmapper.plume
::: geoproducts.carbonmapper.source
::: geoproducts.carbonmapper.products
::: geoproducts.carbonmapper.image
::: geoproducts.carbonmapper.rasters
::: geoproducts.carbonmapper.sources_raster

until their docstrings render cleanly; see their source for the
arguments.
