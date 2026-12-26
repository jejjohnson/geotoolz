# Archive services: CMEMS, CDS, AEMET, GEBCO

The archive readers are the part of `geoproducts` that asks a service for data. Each turns a typed *request* (variables, a bounding box, a time window) into the exact payload that archive expects, and hands back an `xarray.Dataset`, because what they serve is cubes over time, station series, profiles and along-track data. A single scene on an affine grid is a [`ProductReader`](concepts.md) and a `GeoArray` instead.

```text
 geocatalog ──▶ geoproducts ──▶ xrops ──▶ geopatcher
  index files    fetch the       operate    split → op
  / STAC         arrays          on data    → stitch
```

[`geocatalog`](../catalog/index.md) indexes where files are; these readers fetch from API services that have their own authentication and server-side subsetting.

```python
from geoproducts import CATALOG, cmems
from geocontracts import BBox, TimeRange

source = cmems.CMEMSSource()                      # credentials from the environment or ~/.cmems
glorys = source.open(
    CATALOG["glorys12.daily"].dataset_id,         # a short name, or the service's own id
    variables=["thetao", "so"],
    bbox=BBox(lon_min=-80, lon_max=-50, lat_min=30, lat_max=45),
    time=TimeRange.parse("2020-01-01", "2020-01-31"),
)
```

## Extras

Every provider imports on a base install. Its client and xarray come with its extra, and are loaded at first use:

| Extra | Pulls | Covers |
|---|---|---|
| `cmems` | `copernicusmarine`, xarray | Copernicus Marine: `cmems.CMEMSSource` |
| `cds` | `cdsapi`, `netcdf4`, xarray | Climate Data Store reanalysis (ERA5): `cds.CDSSource` |
| `cds-insitu` | `cds`, `geopandas`, `pyarrow`, `loguru` | CDS land and marine stations, and `cds.CDSInsituArchive` |
| `aemet` | `httpx`, `geopandas`, `pyarrow`, `loguru`, `netcdf4`, xarray | AEMET OpenData: `aemet.AemetSource`, `aemet.AemetArchive` |
| `grib` | `cfgrib` | `CDSSource` with `format="grib"` |
| `gebco` | `netcdf4`, xarray | [GEBCO and ETOPO bathymetry](#bathymetry): `gebco.GEBCOSource` |
| `local` | `netcdf4`, `pyproj`, xarray | [methane L2 files on disk](local-methane.md) |

## The request vocabulary

The typed primitives know how to serialize *themselves* into each service's
payload dialect — the per-service knowledge lives on the type, not scattered
through the adapters:

```python
from geocontracts import BBox, TimeRange

bbox = BBox(lon_min=-80, lon_max=-50, lat_min=30, lat_max=45)   # Gulf Stream
time = TimeRange.parse("2020-01-01", "2020-01-31")

bbox.as_cmems()     # {'minimum_longitude': -80, 'maximum_longitude': -50, ...}
bbox.as_cds_area()  # CDS wants [North, West, South, East] → [45, -80, 30, -50]
time.as_cds_form()  # CDS wants exploded lists → {'year': [...], 'month': [...]}
```

`BBox` understands the antimeridian, normalizes between `[-180, 180]` and
`[0, 360]`, and can emit an `xarray.sel()` selector. `TimeRange` carries an
optional sampling frequency. `DepthRange` / `PressureLevels` cover the vertical
axis, and the whole lot composes into a single `Request`.

## Credentials

Each `load_*` helper resolves in a fixed order — explicit arguments, then
`path=` (a config file; the lookup stops there), then environment variables,
then a `.env` walked up from the working directory, then the service's own
dotfile (`~/.cmems`, `~/.cdsapirc`, `~/.aemet`). Adapters constructed with
`credentials=None` run that resolution automatically, so a notebook started
under `docs/` still picks up the project-root `.env`. `GEBCOSource` needs no
account.

## The cache

`CDSSource` and `GEBCOSource` keep what they downloaded under `~/.cache/geoproducts/<provider>/<dataset>/`, one file per request; `GEOPRODUCTS_CACHE` moves the folder. The readers used `~/.cache/xrproducts` and `XRPRODUCTS_CACHE` before they moved here, so an old cache is not found and is downloaded again once.

## ERA5 pressure levels

`reanalysis-era5-pressure-levels` (catalog short
name `era5.pressure_levels`) now describes the CDS pressure-level fields
`u`, `v`, `w` (omega, Pa s⁻¹), `t`, `z` (geopotential) and `q`, each with a
`cds` alias so
`CDSSource(...).download("reanalysis-era5-pressure-levels", Path("uv.nc"), variables=["u", "v"], levels=PressureLevels([1000, 925]))`
emits the CDS form names without hand-typing them (`era5.pressure_levels`
is the catalog short name for that dataset id — see
`describe("era5.pressure_levels")`). The single-level preset gains `blh`
(boundary-layer height). The `wrf` aliases on `u`, `v` and `blh` name the
raw `wrfout` variables that map onto the same CF quantity; `q` carries no
`wrf` alias because `QVAPOR` is a mixing ratio w.r.t. dry air and must be
converted (`q = r / (1 + r)`) before it is CF specific humidity.

## ERA5 wind stress and heat fluxes

What an ocean model is forced with, as monthly means (catalog short name
`era5.single_levels.monthly`). A 31-year mean over the Gulf Stream:

```python
from geocontracts import LSM, MSLHF, MSNLWRF, MSNSWRF, MSSHF, TAUX, TAUY, BBox, TimeRange

from geoproducts import CATALOG, cds
from xrops.ocn import net_heat_flux

ds = cds.CDSSource().open(
    CATALOG["era5.single_levels.monthly"].dataset_id,
    variables=[TAUX, TAUY, MSNLWRF, MSNSWRF, MSLHF, MSSHF, LSM],
    bbox=BBox(-82.0, -40.0, 25.0, 45.0),
    time=TimeRange.parse("1993-01", "2023-12"),
)
ds = net_heat_flux(ds)  # adds qnet, W m-2
climatology = ds.mean("valid_time")
```

`xrops.ocn.build_basin_bundle` puts this and the [bathymetry](#bathymetry) on the grid
of a model ([Mediterranean basin](../xarray/notebooks/basin_bundle_med_sea.ipynb)).

| Registry entry | Name in the dataset | Name in a CDS file | Units |
|---|---|---|---|
| `TAUX`, `TAUY` | `tau_x`, `tau_y` | `avg_iews`, `avg_inss` (before: `metss`, `mntss`) | N m⁻² |
| `MSNLWRF`, `MSNSWRF` | `msnlwrf`, `msnswrf` | `avg_snlwrf`, `avg_snswrf` | W m⁻² |
| `MSLHF`, `MSSHF` | `mslhf`, `msshf` | `avg_slhtf`, `avg_ishf` | W m⁻² |
| `LSM` | `lsm` | `lsm` | fraction of land, 0 to 1 |

**Signs.** These are ERA5's *mean* fields, and all are positive downward: a
positive `tau_x` pushes the ocean eastward, and a positive heat flux warms it.
Latent heat flux is therefore negative nearly everywhere. ERA5's accumulated
fields (`ewss`, `nsss`, `slhf`, `sshf`) are N m⁻² s or J m⁻² per time step;
`net_heat_flux` refuses them.

A monthly mean is stamped at 00:00 on the first day of its month, so
`TimeRange.parse("1993-01", "2023-12")` covers whole years. `mean("valid_time")`
gives a month of 28 days the weight of one of 31.

## Bathymetry

`GEBCOSource` gives the sea floor of a box, on a 15 arc-second grid (about 460 m
in latitude). It fetches only the box, without a login, and keeps it in the cache:

```python
from geocontracts import BBox

from geoproducts import gebco

source = gebco.GEBCOSource()
ds = source.open("gebco_2026", bbox=BBox(-82.0, -40.0, 25.0, 45.0))  # Gulf Stream
ds["bathymetry"]  # (lat, lon) float32, m, positive down, 0 on land
ds["land_mask"]   # (lat, lon) int8, 1 where the elevation is 0 or more
```

| Short name | `dataset_id` | Grid | Server |
|---|---|---|---|
| `gebco.2026` | `gebco_2026` (default) | GEBCO 2026, top of the ice | CEDA, OPeNDAP |
| `gebco.2026.sub_ice` | `gebco_2026_sub_ice` | GEBCO 2026, bedrock under the ice | CEDA, OPeNDAP |
| `etopo.2022` | `etopo_2022_15s` | ETOPO 2022, on the same cells | NOAA CoastWatch, ERDDAP |

- **Elevation.** The grids store height, positive up. Ask for it with
  `variables=["elevation"]`.
- **Longitudes** follow the box and always increase, so a box across the
  antimeridian, `BBox(170, -170, -5, 5)`, comes back as 170 to 190.
- **Size.** This box is 4800 by 10080 cells, 200 MB on the wire. `stride=4` keeps
  every fourth cell in each direction. It samples and does not average, so use it
  for a quick look, and average the full grid when the volume matters.
- **A file you have.** `source.open(path="GEBCO_2026.nc", bbox=...)` reads the box
  from it and fetches nothing. The global file is never downloaded for you.
- **Provenance.** A fetched box records `release`, `doi`, `source_url` and
  `elevation_sha256`, a checksum of its elevations: two boxes with the same one
  hold the same sea floor.

Land below sea level, such as the shores of the Caspian, comes out as water, and so
do lakes whose bed is below it. `xrops.mask.bathymetry_to_mask` cleans the coast, and
`xrops.transforms.remove_small_objects_2d` drops the lakes. ETOPO's sea floor sits one cell
west of GEBCO's in the places we compared, so do not mix the two at full
resolution. The tutorial
[Gulf Stream bathymetry](notebooks/gebco_gulf_stream.ipynb) goes from the server to
that mask.

## AEMET monthly extremes

AEMET's monthly answer holds two kinds of maximum. `aemet_monthly` returns both:

| Variable | What it is |
|---|---|
| `air_temperature_daily_max`, `air_temperature_daily_min` | the mean over the month of the daily maxima and minima |
| `air_temperature_max`, `air_temperature_min` | the highest and lowest temperature of the month |
| `precipitation_amount_daily_max` | the largest daily precipitation of the month |
| `wind_speed_of_gust_daily`, `wind_from_direction_of_gust` | the strongest gust of the month and where it came from |
| `surface_pressure_max_hpa`, `surface_pressure_min_hpa` | the highest and lowest station pressure of the month |
| `<extreme>_day` | the day of the month each extreme fell on |
| `days_precip_ge_1mm`, `days_tmax_ge_30c`, `days_wind_ge_91kmh`, … | how many days of the month passed a threshold |

These are block maxima, ready for an extreme-value fit. The whole network since 1920 takes many hours at the pace AEMET allows, so fetch it with `AemetArchive.backfill`, which stores each station as it arrives. If it stops, run it again and it goes on with the stations that are missing:

```python
from pathlib import Path

from geoproducts.aemet import AemetArchive, AemetSource

# One worker and a second between calls: faster settings have had keys revoked.
source = AemetSource(max_workers=1, min_interval_s=1.0)
archive = AemetArchive(Path("aemet"), source)

stations = archive.load_stations().filter(province="Valencia")
archive.backfill("aemet_monthly", stations=stations, since="1950-01-01")
ds = archive.load_dataset("aemet_monthly")   # (station, time)
```

`since` also takes one date per station id, which avoids asking for the years before a station opened.

An `aemet_monthly.parquet` written before these variables existed keeps its old rows without them, and `backfill` skips its stations. Use a new folder to fetch them.

## API reference

- [`geoproducts.cmems`, `cds`, `aemet`, `gebco` and `local`](https://jejjohnson.github.io/geotoolz/reference/products/api/#geoproductscmems)
- [Reader architecture](../xarray/design/reader/architecture.md)
