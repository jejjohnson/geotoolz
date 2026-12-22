---
title: From the map to the answer
subtitle: "From gridded fields to answers about the ocean, the air, the land and the ice, with xrtoolz: 87 notebooks in thirteen parts"
short_title: From the map to the answer
description: "The contents of the second geotoolz tutorial series: 87 notebooks in 25 chapters and thirteen parts, from L3 fields to answers, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

A map of sea level, of rain or of sea ice is not yet an answer. Somebody wants to know how fast the Gulf Stream flows, whether this summer's sea was unusually warm, how much rain fell on Valencia, or whether the Arctic ice is shrinking. To answer, you have to bring fields from many archives onto one grid, fill their holes, remove the seasons, take derivatives on a sphere, find the scales and modes they hold, check them against what was measured, and store them so the next person can start where you stopped. This series does all of that on one carrier, the xarray `Dataset`, with the operators of [xrtoolz](https://github.com/jejjohnson/geotoolz/tree/main/packages/xrtoolz-ops). It is the second half of a pair: the first series, [From the archive to the map](archive-to-map.md), ends where this one starts. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 30 notebooks with a ★ are the core path, which goes from one request to a scored, stored answer, and can be read alone and in order. If you only care about one sphere, read [Part I](#mta-part-1) to [Part V](#mta-part-5) and then jump to the ocean ([Part VI](#mta-part-6)), the atmosphere ([Part VII](#mta-part-7)), or the land and the ice ([Part VIII](#mta-part-8)). If you already have your fields on one grid, start at [Part V](#mta-part-5).

**Where this series starts.** It starts where the carrier changes. Up to level L2 a scene is a raster with a transform and bands, and the first series works on it as a `GeoArray`. From level L3 a field is a cube with named dimensions, such as time, depth, latitude and longitude, and this series works on it with xarray. Notebook [1.2](#mta-ch1) of this series is also notebook 21.4, the last of the first.

**Who does what.** [xrops](../xarray/index.md) holds the operators on fields, geoproducts reads the archives by name, [geopatcher](../patcher/index.md) cuts cubes into pieces, [geocatalog](../catalog/index.md) matches fields with observations, and [geocloud](../cloud/index.md) stores them. A few chapters borrow from neighbours of the stack: geophysix for the thermodynamics of air and pyrox-xtreme for thresholds and spells. Every step is a `pipekit_ops.Operator`, so any two of them chain with `Sequential` or `|`. Each chapter has an *Under the hood* paragraph that names the operators it uses.

**What the letters mean.** [One table](#mta-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Status.** *New* means the notebook has not been written. *Rework* means that a notebook or a how-to in these docs already does part of it, and moves into the series. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#mta-build-list) says what is missing. Every number under *Where it breaks* was measured, on a small made-up version of the problem it names.

(mta-contents)=
## Contents

The name in brackets is the [system](#mta-systems) the notebook runs on.

```text
From the map to the answer (87)   ★ core path (30)   ⚒ needs new code (3)

I · The whole path (2)
└── 1 One field, start to finish
    ├── ★ 1.1 Gulf Stream: sea level, currents, eddies, a score  [Gulf Stream]
    └── ★ 1.2 The carrier changes: from GeoArray to Dataset  [Lake Tahoe]

II · Where fields come from (7)
├── 2 Archives by name
│   ├── ★ 2.1 ERA5 and CMEMS: a request is a region and a time  [Gulf Stream]
│   ├──   2.2 Rain gauges: station networks as points  [Valencia]
│   ├──   2.3 Satellite L2 as a field: TROPOMI methane  [Permian basin]
│   └──   2.4 Model output (WRF) as a cube  [WRF valley run]
└── 3 Not every field is a grid
    ├── ★ 3.1 Points and profiles: stations and casts  [Mediterranean]
    ├── ★ 3.2 Tracks: along-track altimetry  [Gulf Stream]
    └──   3.3 Cubes: time, depth and variables in one Dataset  [Gulf Stream]

III · Conventions and regions (4)
├── 4 Conventions
│   ├── ★ 4.1 CF conventions: names, units and time  [Gulf Stream]
│   └──   4.2 Bad coordinates: longitude, latitude, time  [Mediterranean]
└── 5 Regions and masks
    ├── ★ 5.1 Regions: boxes, polygons and named seas  [Mediterranean]
    └──   5.2 Land, ocean and country masks on a cube  [Mediterranean]

IV · Onto one grid (L2 to L3) (10)
├── 6 Regrid
│   ├── ★ 6.1 Conservative regridding: area and flux  [Valencia]
│   ├──   6.2 Coarsen and refine  [Gulf Stream]
│   └──   6.3 Vertical: pressure, sigma, isopycnal levels  [Gulf Stream]
├── 7 From points and tracks to a grid
│   ├── ★ 7.1 Binning, IDW and kernel density on a grid  [Gulf Stream]
│   ├──   7.2 Scattered data: griddata and RBF  [Valencia]
│   └──   7.3 Back to points: sample a field along a track  [Gulf Stream]
└── 8 Gaps and smoothing
    ├── ★ 8.1 Fill a field: climatology, Laplacian, biharmonic  [Mediterranean]
    ├──   8.2 Fill in time, fill in space  [Mediterranean]
    ├── ★ 8.3 Smoothing with holes: a masked Gaussian  [Mediterranean]
    └──   8.4 Low-pass and moving-average filters  [Gulf Stream]

V · Time (4)
└── 9 Climatology and anomalies
    ├── ★ 9.1 A climatology: mean, seasons, smoothed  [Mediterranean]
    ├── ★ 9.2 Anomalies: remove the cycle, add it back  [Mediterranean]
    ├──   9.3 Resample time: daily to monthly, and back  [Valencia]
    └──   9.4 Time as a feature: cyclical encodings  [Mediterranean]

VI · Calculus and the ocean (8)
├── 10 Calculus on a sphere
│   ├── ★ 10.1 Gradients with masks and metric terms  [Gulf Stream]
│   └──   10.2 Divergence, curl and Laplacian  [Gulf Stream]
├── 11 The ocean
│   ├── ★ 11.1 Geostrophy: currents from sea level  [Gulf Stream]
│   ├── ★ 11.2 Vorticity, strain, Okubo–Weiss: finding eddies  [Gulf Stream]
│   ├──   11.3 Kinetic energy and eddy kinetic energy  [Gulf Stream]
│   └──   11.4 Stratification: N² and the mixed layer  [Gulf Stream]
└── 12 Budgets
    ├──   12.1 A control volume and the flux through its walls  [Gulf Stream]
    └──   12.2 Heat, salt and volume residuals  [Gulf Stream]

VII · The atmosphere (10)
├── 13 State and columns
│   ├── ★ 13.1 Wind speed and direction from components  [Valencia]
│   ├── ★ 13.2 Pressure levels to heights: the hypsometric equation  [Iberia]
│   ├──   13.3 Potential and virtual temperature: is it stable?  [Iberia]
│   ├──   13.4 Boundary-layer height: bulk Richardson  [Iberia]
│   ├── ★ 13.5 Column integrals: precipitable water and XCH₄  [Permian basin]
│   └──   13.6 WRF output: destagger, height above ground, winds  [WRF valley run]
└── 14 Weather from fields
    ├──   14.1 Atmospheric rivers: integrated vapour transport  [California coast]
    ├──   14.2 Rain: accumulations, intensity and wet days  [Valencia]
    ├── ★ 14.3 Heatwaves: seasonal percentile thresholds and spells  [Iberia]
    └──   14.4 Downscaling ERA5 into a valley with terrain  [Alps]

VIII · Land and ice (9)
├── 15 Land
│   ├── ★ 15.1 ERA5-Land: soil moisture, snow depth, skin temperature  [Iberia]
│   ├──   15.2 Land stations: the surface in-situ network  [Alps]
│   ├──   15.3 Vegetation through time: an NDVI climatology on a cube  [Iberia]
│   ├──   15.4 Snow cover: from NDSI scenes to a monthly fraction  [Alps]
│   └──   15.5 Drought: SPI and SPEI from rain and evaporation  ⚒  [Iberia]
└── 16 Ice
    ├──   16.1 Sea-ice concentration from OSTIA, onto a polar grid  [Arctic]
    ├──   16.2 Sea-ice extent and area: thresholds and cell areas  [Arctic]
    ├──   16.3 Sea-ice drift: optical flow between two days  [Arctic]
    └──   16.4 Ice-sheet elevation change from altimetry tracks  ⚒  [Greenland]

IX · Scales and modes (8)
├── 17 Spectra
│   ├── ★ 17.1 Power spectra: windows, detrending, slopes  [Gulf Stream]
│   ├──   17.2 Isotropic spectra of a 2-D field  [Gulf Stream]
│   ├──   17.3 Rotary spectra and coherence  [Gulf Stream]
│   └──   17.4 Spectral fluxes of energy and enstrophy  [Gulf Stream]
└── 18 Wavelets and modes
    ├── ★ 18.1 Wavelets: scalogram, cone of influence  [Mediterranean]
    ├──   18.2 Band-pass by wavelength  [Gulf Stream]
    ├── ★ 18.3 EOFs: the modes of a field  [Tropical Pacific]
    └──   18.4 ICA and NMF  [Tropical Pacific]

X · Scale it up on cubes (7)
├── 19 Cubes in pieces
│   ├── ★ 19.1 Patches of a cube: any dims, any carrier  [Gulf Stream]
│   ├──   19.2 Temporal patches and stencils  [Mediterranean]
│   ├──   19.3 Chunked cubes with Dask  [Mediterranean]
│   └──   19.4 Raster operators lifted onto a cube  [Iberia]
└── 20 Models on a cube
    ├── ★ 20.1 An estimator on a cube: fit once, apply anywhere  [Gulf Stream]
    ├──   20.2 A JAX or sklearn model as an operator  [Gulf Stream]
    └──   20.3 Fourier features of space and time  [Mediterranean]

XI · Is it right? (10)
├── 21 Matchups
│   ├── ★ 21.1 Satellite against station, in space and time  [Valencia]
│   ├──   21.2 Model states against observations  [Gulf Stream]
│   └──   21.3 Exact grid alignment  [Gulf Stream]
├── 22 Scores
│   ├── ★ 22.1 Bias, RMSE and correlation by region  [Gulf Stream]
│   ├── ★ 22.2 Effective resolution: the PSD score  [Gulf Stream]
│   ├──   22.3 Probabilistic: CRPS, rank histogram, reliability  [Gulf Stream]
│   ├──   22.4 Structure: SSIM and gradient differences  [Gulf Stream]
│   └──   22.5 Is one better? The Diebold–Mariano test  [Gulf Stream]
└── 23 Panels
    ├──   23.1 Maps, Hovmöller diagrams and time series  [Gulf Stream]
    └──   23.2 Skill by lead time and by scale  [Gulf Stream]

XII · Store it (3)
└── 24 Write it
    ├── ★ 24.1 Zarr: chunks for reading by time or by space  [Mediterranean]
    ├──   24.2 Icechunk: versions and transactions  ⚒  [Mediterranean]
    └──   24.3 NetCDF that others can read  [Mediterranean]

XIII · Put it to work (5)
└── 25 Capstones
    ├──   25.1 Gulf Stream eddies from altimetry  [Gulf Stream]
    ├──   25.2 A marine heatwave in the Mediterranean  [Mediterranean]
    ├──   25.3 The Arctic sea-ice minimum, year by year  [Arctic]
    ├──   25.4 Valencia: ERA5 rain against the gauges  [Valencia]
    └──   25.5 Methane over a basin from TROPOMI  [Permian basin]
```

(mta-systems)=
## The systems

Every example is a place you could go and look at. Each one is small enough to run in a notebook, on subsampled fields or on made-up data with the same shape.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Lake Tahoe | a lake in the mountains, the last scene of the first series | the hand-over from `GeoArray` to xarray |
| Gulf Stream | a fast current off the American coast, with eddies on both sides, seen by altimeters and by an ocean model | the running example, from sea level to scores |
| Mediterranean | a warm, almost closed sea with coasts everywhere | climatologies, gaps, coasts and a marine heatwave |
| Valencia | the October 2024 flood, with rain gauges and ERA5 | stations, rain totals and matchups |
| Iberia | a peninsula of dry plains and high plateaus | the air above the land, heatwaves, drought and soil |
| Alps | steep valleys under coarse grid cells | heights, lapse rates, stations and snow |
| California coast | atmospheric rivers that come in from the Pacific | moisture carried by the wind |
| WRF valley run | a made-up regional model run over a valley | model output on staggered grids |
| Permian basin | a large oil and gas basin, seen by TROPOMI | methane columns from a satellite |
| Tropical Pacific | sea surface temperature over decades | the modes of a field |
| Arctic | sea ice that grows every winter and melts every summer | concentration, extent and area |
| Greenland | an ice sheet seen by altimeters | elevation change from tracks |

(mta-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector and a bold capital is a matrix. A field is an array with named dimensions, such as $(T, N_z, N_\varphi, N_\lambda)$ for time, depth or height, latitude and longitude. Each chapter defines what it adds before its equations.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $\lambda$, $\varphi$ | numbers | longitude and latitude, in degrees or radians as the chapter says |
| $z$, $p$ | numbers | height in m, or pressure in hPa |
| $t$ | a number | time |
| $f$ | a field | any scalar field, such as temperature or sea level |
| $u$, $v$ | fields | the eastward and northward velocities, in m s⁻¹ |
| $\eta$ | a field | sea surface height, in m |
| $R$ | a number | the radius of the Earth, 6,371 km |
| $\Omega$ | a number | the Earth's rotation rate, $7.29 \times 10^{-5}$ s⁻¹ |
| $f_c$ | a field | the Coriolis parameter $2 \Omega \sin \varphi$ |
| $g$ | a number | gravity, 9.81 m s⁻² |
| $A$ | a field | the area of a grid cell, in m² |
| $\bar{f}$ | a field | a climatology of $f$, its usual value for that place and time of year |
| $f'$ | a field | an anomaly, $f - \bar{f}$ |
| $T$ | an integer | the number of time steps |

(mta-part-1)=
## Part I · The whole path

*How do you get from a map to an answer?*

**What it is.** One notebook goes all the way once: read sea level over the Gulf Stream, cut out the region, put it on a grid, turn it into currents and eddies, and score it against another product. The other is the seam with the first series: a `GeoArray` becomes an xarray field, and the notebook says what crosses and what doesn't.

**The essence.** See the whole road once before you study the stones.

**Objectives.** By the end of the part you can:

- build a pipeline from a request to a score and name each operator in it;
- turn a `GeoArray` into a `Dataset` and back without losing its place.

(mta-ch1)=
### 1 · One field, start to finish

**ELI5.** You have a map of the sea's surface, a little higher here and a little lower there, like a crumpled sheet. Water slides along the slopes of that sheet, so from the map alone you can work out where the currents go and where they swirl. Then you check your answer against somebody else's map, to see how far to trust it. This chapter does that once, quickly, for the Gulf Stream.

**What it is.** The first notebook reads gridded sea level and an ocean model over the Gulf Stream, subsets both to one box and one month, regrids them to one grid, computes geostrophic currents and vorticity, and scores one against the other. Every step comes back later with a chapter of its own. The second notebook is the hand-over from the first series: a `GeoArray` scene becomes a `DataArray` or a `Dataset`, with named dimensions, coordinates and attributes, and goes back again.

**The essence.** Named dimensions are what let one operator work on any field.

**Objectives.** By the end of the chapter you can:

- chain read, subset, regrid, compute and score with `Sequential`;
- weight an average by the area of each cell;
- cross between `GeoArray` and xarray.

**Symbols.** $w_i$ is the weight of cell $i$.

**Key equations**

- Area of a cell on a latitude–longitude grid: $A = R^2 \cos \varphi  \Delta \lambda  \Delta \varphi$, with the angles in radians
- Area-weighted mean: $\langle f \rangle = \frac{\sum_i w_i f_i}{\sum_i w_i}$, with $w_i = \cos \varphi_i$

**Under the hood.** `geoproducts.cmems.CMEMSSource` reads the products, `xrops.geom.SubsetBBox` cuts the box, `xrops.interpolate.RegridLike` puts both on one grid, `xrops.ocn.GeostrophicVelocities` and `RelativeVorticity` compute the flow, and `xrops.metrics.RMSE` scores it. `geoarray.interop.xarray.to_xarray` and `from_xarray` cross the seam.

**Read more.** [The xarray lane](../xarray/index.md) and [Operators and pipelines](../xarray/notebooks/operators_pipeline_demo.ipynb).

**Where it breaks.** Average a field over the globe without weighting by the area of each cell, and the poles count as much as the tropics. For a sea surface temperature that falls from 28 °C at the equator to 0 °C at the poles, the plain mean is 14.0 °C and the area-weighted mean is 18.7 °C. Over a box from 25° N to 45° N the error is only 0.2 °C, which is why it hides in small studies.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 1.1 ★ | Gulf Stream: sea level, currents, eddies, a score | Gulf Stream | read, subset, regrid, geostrophy, vorticity, score; one pipeline | rework, [operators and pipelines](../xarray/notebooks/operators_pipeline_demo.ipynb), [ocean kinematics from GLORYS and DUACS](../xarray/notebooks/ocean_kinematics_glorys_duacs.ipynb) |
| 1.2 ★ | The carrier changes: from GeoArray to Dataset | Lake Tahoe | to_xarray, named dims, coordinates, attributes, what crosses | new, from [cross to xarray](../array/how-to/xarray.md) |

(mta-part-2)=
## Part II · Where fields come from

*Where is the field, and what shape is it really?*

**What it is.** Fields come from reanalyses, ocean services, weather stations, satellites and models, and each archive has its own way to ask. This part asks each of them with one request, and then meets the data that are not grids at all: stations, profiles and tracks.

**The essence.** Ask every archive the same question, and keep the answer in the shape it really has.

**Objectives.** By the end of the part you can:

- request ERA5, CMEMS and station data with one request object;
- read satellite L2 and model output as fields;
- keep points, profiles and tracks as what they are.

(mta-ch2)=
### 2 · Archives by name

**ELI5.** There are many libraries of weather and ocean maps, and every librarian wants the question asked differently. One wants a box drawn on a map, another wants a list of station numbers, a third wants a password and a form. It is easier to learn one way of asking, and let a helper translate it for each librarian.

**What it is.** The first notebook requests ERA5 from the Climate Data Store and sea level from the Copernicus Marine Service with one `Request`: a region, a time range and a list of variables, with presets for common products. The second reads rain-gauge networks from AEMET as station series with their metadata. The third reads TROPOMI methane, a satellite L2 product, as a field with its quality values and averaging kernels. The fourth reads the output of a WRF run, with its staggered grids and its own idea of time.

**The essence.** A request is a place, a time and a list of variables, whoever you ask.

**Objectives.** By the end of the chapter you can:

- request a reanalysis, an ocean product or a station network by region and time;
- screen a satellite L2 product by its quality value;
- read model output into a cube with real times and heights.

**Symbols.** $P_h$ is an hourly rain accumulation, stamped at the end of its hour.

**Key equations**

- A daily total from hourly accumulations: $P_\text{day} = \sum_{h = 1}^{24} P_h$, where hour $h$ ends at $h$ o'clock, so the value stamped 00:00 belongs to the day before

**Under the hood.** `geocontracts` holds `BBox` and `TimeRange`, and `geoproducts` holds `Request` and one namespace per archive: `cds.CDSSource`, `cmems.CMEMSSource` and `aemet.AemetSource`, each with its `load_*` for credentials, and `local.open_tropomi_ch4_l2` for TROPOMI. `xrops.atm.open_wrfout` reads WRF.

**Read more.** [the archive readers](../products/archives.md) and [screen a TROPOMI granule](../xarray/recipes/tropomi_ch4_screen.md).

**Where it breaks.** Hourly rain is stored as the amount that fell in the hour ending at the time stamp. Take a storm of 230 mm from 21:00 to 03:00, with 130 mm before midnight, and group the hours by the date of their stamps. The first day gets 50 mm and the second 180 mm: the wettest hour, which ended at midnight, is booked on the wrong day.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 2.1 ★ | ERA5 and CMEMS: a request is a region and a time | Gulf Stream | Request, BBox, TimeRange, presets, credentials, caches | rework, [CMEMS SST products](../xarray/notebooks/cmems_sst_products.ipynb); from [the archive readers](../products/archives.md) |
| 2.2 | Rain gauges: station networks as points | Valencia | stations, daily and hourly series, station metadata | new |
| 2.3 | Satellite L2 as a field: TROPOMI methane | Permian basin | L2 pixels, quality values, averaging kernels, screening | new, from [screen a TROPOMI granule](../xarray/recipes/tropomi_ch4_screen.md), [methane plume products](../xarray/recipes/methane_plume_products.md) |
| 2.4 | Model output (WRF) as a cube | WRF valley run | staggered grids, destaggering, times, heights | new |

(mta-ch3)=
### 3 · Not every field is a grid

**ELI5.** A weather station is a single thermometer in a garden, a ship drops a thermometer down on a rope, and a satellite flies a straight line and measures only beneath itself. None of these makes a map. If you pretend they do, you fill the gaps with guesses and forget which numbers were real.

**What it is.** The first notebook keeps stations as points and casts as profiles: a time series per place, and a depth axis per cast. The second keeps altimetry as tracks: sea level along the path of each satellite, with its own time for every point. The third puts time, depth and several variables in one `Dataset`, and shows when a `DataTree` is the better shape.

**The essence.** Keep each measurement where it was made, and grid only when the question needs a grid.

**Objectives.** By the end of the chapter you can:

- hold stations, profiles and tracks in xarray without gridding them;
- say how much of a field a set of tracks can see;
- build a cube with several variables and depths.

**Symbols.** $D$ is the distance between neighbouring tracks, and $r$ is the radius of an eddy.

**Key equations**

- The chance that one set of parallel tracks crosses an eddy: $\min(1, 2r / D)$

**Under the hood.** `geoproducts.StationCollection` holds stations, `xrops.ocn.calculate_ssh_alongtrack` builds sea level along a track, and `xrops.interpolate.AlongTrack` holds tracks.

**Read more.** [Along-track SSH](../xarray/notebooks/ocean_alongtrack_ssh.ipynb) and [the CMEMS SSH products](../xarray/notebooks/cmems_ssh_products.ipynb).

**Where it breaks.** Tracks are lines, and eddies fall between them. With tracks 200 km apart, half of the eddies with a radius of 50 km are not crossed at all, and with tracks 300 km apart two thirds are missed. A map made from one day of one mission shows the eddies the tracks hit, not the eddies that are there.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 3.1 ★ | Points and profiles: stations and casts | Mediterranean | stations, Argo-like casts, depth axes | new |
| 3.2 ★ | Tracks: along-track altimetry | Gulf Stream | along-track sea level, missions, filtering | rework, [along-track SSH](../xarray/notebooks/ocean_alongtrack_ssh.ipynb), [CMEMS SSH products](../xarray/notebooks/cmems_ssh_products.ipynb) |
| 3.3 | Cubes: time, depth and variables in one Dataset | Gulf Stream | dims, coordinates, data variables, DataTree | new |

(mta-part-3)=
## Part III · Conventions and regions

*Do the coordinates mean what you think they mean?*

**What it is.** Two fields can hold the same numbers and still disagree about names, units, calendars, which way latitude runs and where longitude starts. This part makes fields agree on all of that, and then cuts out the regions and the masks a question needs.

**The essence.** Agree on the names before you compare the numbers.

**Objectives.** By the end of the part you can:

- read and write CF names, units and times;
- repair longitudes, latitudes and times that break selections;
- cut out regions and mask land, ocean and countries.

(mta-ch4)=
### 4 · Conventions

**ELI5.** One friend writes the date as day, month, year, another as month, day, year, and a third counts days since some birthday. All three are right, and all three will confuse you if you mix their notes. Fields have the same problem with names, units, times and which way the map is drawn.

**What it is.** The first notebook reads and writes the CF conventions: standard names, units, calendars and time decoding. The second repairs coordinates that break selections: longitudes from 0 to 360, latitudes that run from north to south, and times that are not times.

**The essence.** A field is only as comparable as its metadata.

**Objectives.** By the end of the chapter you can:

- rename variables to and from CF standard names;
- decode times in any calendar;
- select by latitude and longitude on any convention.

**Symbols.** None beyond the shared table.

**Key equations**

- From 0–360 to −180–180: $\lambda \leftarrow ((\lambda + 180) \bmod 360) - 180$, then sort

**Under the hood.** `xrops.cf` holds `DecodeCFTime`, `RenameToCFStandardNames`, `RenameFromCFStandardNames`, `ValidateLongitude`, `ValidateLatitude` and `ValidateTime`, and `xrops.transforms.encoders` holds `lon_360_to_180` and `lat_90_to_180`.

**Read more.** [The xarray lane](../xarray/index.md).

**Where it breaks.** ERA5 stores latitudes from 90 down to −90, and longitudes from 0 to 360. On such a grid, selecting latitudes from 30 to 45 returns no rows at all, with no error. Selecting longitudes from −10 to 5 returns 21 of the 61 columns you wanted, the ones east of Greenwich.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 4.1 ★ | CF conventions: names, units and time | Gulf Stream | standard names, units, calendars, decoding | new |
| 4.2 | Bad coordinates: longitude, latitude, time | Mediterranean | 0 to 360 longitudes, descending latitudes, broken times | new |

(mta-ch5)=
### 5 · Regions and masks

**ELI5.** To talk about the Mediterranean, you have to say where it stops, and which squares of your map are sea and which are land. Along a coast, a square can be half of each, and you have to decide. Tiny islands are the hardest: they can be lost entirely, or take a whole square.

**What it is.** The first notebook cuts out regions: boxes, polygons and named seas, and subsets a cube to them. The second adds land, ocean and country masks to a cube, and says what happens on coasts and small islands.

**The essence.** A mask on a grid is a polygon rounded to whole cells.

**Objectives.** By the end of the chapter you can:

- subset a cube to a box, a polygon or a named region;
- add land, ocean and country masks;
- say how much a mask gets wrong at the scale of a cell.

**Symbols.** $m$ is a mask, 1 inside and 0 outside.

**Key equations**

- The area of a masked region: $\sum_i m_i A_i$

**Under the hood.** `xrops.geom` holds `SubsetBBox`, `SubsetToRegion`, `REGIONS`, `custom_region` and `Rasterize`, and `xrops.mask` holds `AddLandMask`, `AddOceanMask`, `AddCountryMask` and `ApplyMask`.

**Read more.** [The xarray lane](../xarray/index.md).

**Where it breaks.** Mask islands by whether a cell's centre falls inside them. On average the area comes out right, but one island at a time it doesn't. For an island with a radius of 0.7 cells the area is off by 32% either way, for 1.5 cells by 11%, and only from about 3 cells does it settle within 4%.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 5.1 ★ | Regions: boxes, polygons and named seas | Mediterranean | bounding boxes, polygons, named regions, subsets | new |
| 5.2 | Land, ocean and country masks on a cube | Mediterranean | land, ocean and country masks, coasts | new |

(mta-part-4)=
## Part IV · Onto one grid (L2 to L3)

*How do you put everything on the same squares?*

**What it is.** Fields come on different grids, observations come as points and tracks, and all of them have holes. This part regrids fields, grids points and tracks, fills gaps, and smooths without letting land leak into sea.

| From | To | Watch for |
| --- | --- | --- |
| another grid | your grid | totals that are not conserved |
| points and tracks | a grid | empty cells and bull's-eyes |
| a field with holes | a full field | fills that invent detail |

**The essence.** Every regridding is an average, so choose the average that keeps what you will add up.

**Objectives.** By the end of the part you can:

- regrid fields conservatively, and coarsen and refine them;
- grid points and tracks, and sample a field back at points;
- fill gaps and smooth near coasts without bias.

(mta-ch6)=
### 6 · Regrid

**ELI5.** Pour a jug of water over a tray of small cups, then tip the cups into a tray of bigger cups. If you pour carefully, no water is lost. If you only look at the cup in the middle of each big cup and copy its level, you lose some water and spill it in other places.

**What it is.** The first notebook regrids conservatively: each new cell gets the area-weighted mean of the cells it overlaps, so totals are kept. The second coarsens and refines by whole factors, and says what each loses. The third remaps the vertical: pressure levels, sigma levels, heights and isopycnals.

**The essence.** If you will add it up later, regrid it conservatively now.

**Objectives.** By the end of the chapter you can:

- regrid rain or flux without losing any of it;
- coarsen and refine a field, and know when not to;
- move a field between vertical coordinates.

**Symbols.** $a_{Ij}$ is the area that source cell $j$ shares with target cell $I$.

**Key equations**

- Conservative regridding: $F_I = \frac{\sum_j a_{Ij} f_j}{\sum_j a_{Ij}}$

**Under the hood.** `xrops.interpolate` holds `RegridConservative`, `RegridLike`, `Coarsen`, `Refine`, `ToPressureLevels`, `ToSigma`, `ToHeight`, `ToIsopycnal` and `RemapAxis`.

**Read more.** [Stratification from GLORYS](../xarray/notebooks/ocean_stratification_glorys.ipynb).

**Where it breaks.** Take convective rain on a 0.1° grid and bring it to 0.3°. Conservative regridding keeps the total exactly, while bilinear loses 1.2% of it. Cell by cell, bilinear differs from conservative by 40% of the field's spread, and its wettest cell is 1.4 times the conservative one, because it copies a point instead of averaging an area.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 6.1 ★ | Conservative regridding: area and flux | Valencia | cell overlaps, conservation, rain totals | new |
| 6.2 | Coarsen and refine | Gulf Stream | block means, refinement, what each loses | new |
| 6.3 | Vertical: pressure, sigma, isopycnal levels | Gulf Stream | vertical coordinates, remapping between them | rework, [stratification from GLORYS](../xarray/notebooks/ocean_stratification_glorys.ipynb) |

(mta-ch7)=
### 7 · From points and tracks to a grid

**ELI5.** Sixty friends each tell you the temperature in their own garden, and you have to colour a whole map. Near a friend you can be sure, between friends you have to guess, and the way you guess shows up as blobs and smears on the map. Some ways of guessing are much better than others.

**What it is.** The first notebook bins points and tracks onto a grid, and compares binning with inverse-distance weighting and kernel density. The second interpolates scattered data with triangulation and radial basis functions. The third goes back: it samples a gridded field at points and along tracks, in space and in time.

**The essence.** The gaps between observations get the shape of your interpolator, not of the field.

**Objectives.** By the end of the chapter you can:

- bin, weight and smooth points onto a grid;
- interpolate scattered stations;
- sample a field along a track.

**Symbols.** $d_k$ is the distance to observation $k$, and $\phi$ is a radial basis function.

**Key equations**

- Inverse distance: $\hat{f}(\mathbf{x}) = \frac{\sum_k d_k^{-p} f_k}{\sum_k d_k^{-p}}$
- Radial basis functions: $\hat{f}(\mathbf{x}) = \sum_k c_k \phi(\lVert \mathbf{x} - \mathbf{x}_k \rVert)$, with $c_k$ chosen so that $\hat{f}$ passes through every observation

**Under the hood.** `xrops.interpolate` holds `Bin2D`, `Histogram2D`, `IDWToGrid`, `KDEToGrid`, `GriddataToGrid`, `PointsToGrid`, `SampleAtPoints`, `IDWToPoints` and `AlongTrack`.

**Read more.** [The CMEMS SST products](../xarray/notebooks/cmems_sst_products.ipynb).

**Where it breaks.** Scatter 60 stations over a smooth field and fill the grid between them. Inverse distance with power 2 leaves an error of 70% of the field's spread, because it makes flat plateaus around each station. A thin-plate radial basis function on the same stations leaves 47%.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 7.1 ★ | Binning, IDW and kernel density on a grid | Gulf Stream | bins, inverse distance, kernel density, empty cells | rework, [CMEMS SSH products](../xarray/notebooks/cmems_ssh_products.ipynb), [CMEMS SST products](../xarray/notebooks/cmems_sst_products.ipynb) |
| 7.2 | Scattered data: griddata and RBF | Valencia | triangulation, radial basis functions, smoothness | new |
| 7.3 | Back to points: sample a field along a track | Gulf Stream | interpolation in space and time onto points | rework, [along-track SSH](../xarray/notebooks/ocean_alongtrack_ssh.ipynb) |

(mta-ch8)=
### 8 · Gaps and smoothing

**ELI5.** Your map of the sea has holes where clouds hid it, and hard edges where the land starts. If you blur the map to make it smoother, the land's emptiness leaks into the sea like ink, and the coast turns cold. You have to blur only with sea, and fill holes with sensible guesses.

**What it is.** The first notebook fills a field from its climatology, by Laplacian and by biharmonic fills. The second compares filling in time with filling in space. The third smooths with holes: a masked Gaussian that ignores land and missing cells. The fourth filters with low-pass and moving-average filters, and says what each cut-off keeps.

**The essence.** Smooth only with what is there, and divide by how much of it there was.

**Objectives.** By the end of the chapter you can:

- fill gaps in a field and say which fill to use;
- smooth near coasts without bias;
- low-pass a field at a chosen scale.

**Symbols.** $G_\sigma$ is a Gaussian of width $\sigma$, and $m$ is 1 where the field is valid.

**Key equations**

- Masked smoothing: $\tilde{f} = \frac{G_\sigma * (m f)}{G_\sigma * m}$
- Laplacian fill: $\nabla^2 f = 0$ inside the gap

**Under the hood.** `xrops.interpolate` holds `FillNaNClimatology`, `FillNaNLaplacian`, `FillNaNBiharmonic`, `FillNaNRBF`, `FillNaNTemporal`, `FillNaNSpatial`, `GaussianSmoothMasked`, `LowpassFilter` and `MovingAverage`.

**Read more.** [NaN-aware smoothing](../xarray/notebooks/nan_aware_smoothing.ipynb).

**Where it breaks.** Smooth a sea surface temperature with a Gaussian of width $\sigma = 3$ cells after setting the land to zero. On the coast the sea comes out 8.8 °C too cold, 3 cells offshore 2.5 °C too cold, and 6 cells offshore still 0.3 °C too cold. Divide by the smoothed mask, and the bias is zero everywhere.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 8.1 ★ | Fill a field: climatology, Laplacian, biharmonic | Mediterranean | fills from a climatology, harmonic and biharmonic fills | new |
| 8.2 | Fill in time, fill in space | Mediterranean | temporal fills, spatial fills, which to use | new |
| 8.3 ★ | Smoothing with holes: a masked Gaussian | Mediterranean | normalised convolution, coasts, NaN-aware filters | rework, [NaN-aware smoothing](../xarray/notebooks/nan_aware_smoothing.ipynb) |
| 8.4 | Low-pass and moving-average filters | Gulf Stream | FIR filters, cut-offs, moving averages | new |

(mta-part-5)=
## Part V · Time

*What is usual for this place and this day of the year?*

**What it is.** Most of what changes in a field from month to month is the seasons. This part estimates the usual value for each place and day of the year, removes it to leave anomalies, changes the time step, and turns the date into numbers a model can use.

**The essence.** An anomaly is only as good as the climatology you took away.

**Objectives.** By the end of the part you can:

- build a smoothed climatology and the anomalies around it;
- resample in time and keep accumulations right;
- encode the season as features.

(mta-ch9)=
### 9 · Climatology and anomalies

**ELI5.** A warm day in July is not news, and the same warmth in January is. To tell which days were unusual, you first need the usual day for each date of the year, which you get by averaging many years. With only a few years, the usual day is itself a bit random, and you will call ordinary days unusual.

**What it is.** The first notebook builds a climatology: the mean for each day of the year or each season, and a smoothed version that borrows from neighbouring days. The second removes the climatology to give anomalies, and adds it back after working on them. The third resamples time, from hourly to daily and daily to monthly, keeping sums for accumulations and means for states. The fourth turns time into features: the sine and cosine of the day of year, and an ordinal time.

**The essence.** Smooth the climatology across days, because a few years cannot pin down each date alone.

**Objectives.** By the end of the chapter you can:

- compute raw and smoothed climatologies and their anomalies;
- resample in time without mixing sums and means;
- encode the season so that December 31 sits next to January 1.

**Symbols.** $d$ is the day of the year, $N$ the number of years, and $P$ the length of the year in days.

**Key equations**

- Day-of-year climatology: $\bar{f}(d) = \frac{1}{N} \sum_{n = 1}^{N} f_n(d)$
- Anomaly: $f' = f - \bar{f}(d)$
- Cyclical encoding: $\left(\sin \frac{2 \pi d}{P}, \cos \frac{2 \pi d}{P}\right)$

**Under the hood.** `xrops.anomaly` holds `CalculateClimatology`, `CalculateClimatologySmoothed`, `RemoveClimatology` and `AddClimatology`, `xrops.interpolate.ResampleTime` changes the time step, and `xrops.transforms` holds `CyclicalEncode`, `EncodeTimeCyclical` and `EncodeTimeOrdinal`.

**Read more.** [The xarray lane](../xarray/index.md).

**Where it breaks.** Take daily anomalies with a spread of 1 and a day-to-day correlation of 0.8, and estimate the climatology from a few years. With 5 years, the raw day-of-year mean is off by 0.43 on a typical day, and a 31-day smoothing brings that down to 0.19. Even 30 years leave 0.20 raw and 0.10 smoothed, so the smoothing matters more than another decade.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 9.1 ★ | A climatology: mean, seasons, smoothed | Mediterranean | day-of-year means, seasons, smoothing a climatology | new |
| 9.2 ★ | Anomalies: remove the cycle, add it back | Mediterranean | anomalies, removing and restoring the cycle | new |
| 9.3 | Resample time: daily to monthly, and back | Valencia | resampling, accumulations, calendars | new |
| 9.4 | Time as a feature: cyclical encodings | Mediterranean | sine and cosine of the season, ordinal time | new |

(mta-part-6)=
## Part VI · Calculus and the ocean

*How do you take a derivative on a round Earth with coasts?*

**What it is.** Currents, eddies, fronts and budgets are all derivatives and integrals of fields. On a sphere a degree of longitude shrinks towards the poles, and at a coast the stencil runs into land. This part takes derivatives that know both, then uses them for the ocean and for budgets.

**The essence.** A derivative is a difference divided by a distance, and on a sphere the distance changes with latitude.

**Objectives.** By the end of the part you can:

- take gradients, divergence, curl and Laplacian with metric terms and masks;
- compute currents, vorticity, strain, eddy energy and stratification;
- close the budget of a box.

(mta-ch10)=
### 10 · Calculus on a sphere

**ELI5.** On a globe, the lines of longitude meet at the poles, so a step of one degree east is long at the equator and short in Norway. If you forget that, slopes near the poles come out far too gentle or far too steep. And at the coast, a slope needs a neighbour on both sides, which the land does not provide.

**What it is.** The first notebook takes gradients on a latitude–longitude grid with the metric terms of the sphere and a land mask. The second builds divergence, curl and the Laplacian from them, and says where each loses cells at the coast.

**The essence.** Divide by $R \cos \varphi  \Delta \lambda$, not by a fixed number of kilometres.

**Objectives.** By the end of the chapter you can:

- compute grid metrics from coordinates;
- take gradients, divergence, curl and Laplacian of masked fields;
- say how many coastal cells each operator loses.

**Symbols.** $x$ and $y$ are distances eastward and northward, in m.

**Key equations**

- Eastward derivative: $\frac{\partial f}{\partial x} = \frac{1}{R \cos \varphi} \frac{\partial f}{\partial \lambda}$
- Northward derivative: $\frac{\partial f}{\partial y} = \frac{1}{R} \frac{\partial f}{\partial \varphi}$
- Divergence: $\nabla \cdot \mathbf{u} = \frac{1}{R \cos \varphi} \left( \frac{\partial u}{\partial \lambda} + \frac{\partial (v \cos \varphi)}{\partial \varphi} \right)$
- Curl: $\zeta = \frac{1}{R \cos \varphi} \left( \frac{\partial v}{\partial \lambda} - \frac{\partial (u \cos \varphi)}{\partial \varphi} \right)$

**Under the hood.** `xrops.grad` holds `Gradient`, `Difference`, `gradient`, `divergence`, `curl`, `laplacian`, `partial` and `grid_metrics_from_coords`.

**Read more.** [xrtoolz grad](../xarray/packages/grad.md) and [the grad quickstart](../xarray/notebooks/xrgrad_quickstart.ipynb).

**Where it breaks.** Use 111 km for a degree of longitude everywhere, and the distance between cells is too large, so the eastward gradient comes out too small by a factor of $\cos \varphi$. The true gradient is 1.15 times the computed one at 30°, 1.41 times at 45°, 2 times at 60° and 3.9 times at 75°. At a coast, a centred gradient on a toy quarter-degree coastline loses 3.2% of the ocean cells, and the vorticity of a geostrophic flow, which is two derivatives deep, loses 6.5%.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 10.1 ★ | Gradients with masks and metric terms | Gulf Stream | metric terms, cos(lat), masks at the coast | rework, [grad quickstart](../xarray/notebooks/xrgrad_quickstart.ipynb) |
| 10.2 | Divergence, curl and Laplacian | Gulf Stream | divergence, vorticity, Laplacian on a sphere | rework, [grad quickstart](../xarray/notebooks/xrgrad_quickstart.ipynb) |

(mta-ch11)=
### 11 · The ocean

**ELI5.** On a spinning Earth, water does not run straight downhill: it turns and flows along the slope, around the high and low spots of the sea surface. So a map of sea level is also a map of currents, and the places where the flow spins are eddies. Near the equator the spinning fades, and the trick stops working.

**What it is.** The first notebook computes geostrophic currents from sea level. The second finds eddies with vorticity, strain and the Okubo–Weiss parameter. The third computes kinetic energy and eddy kinetic energy, the energy of the departures from the mean flow. The fourth computes density, the buoyancy frequency and the mixed-layer depth from temperature and salinity profiles.

**The essence.** Sea level slopes are currents, divided by a Coriolis parameter that vanishes at the equator.

**Objectives.** By the end of the chapter you can:

- compute geostrophic velocities and say where they are noise;
- find eddy cores with the Okubo–Weiss parameter;
- compute eddy kinetic energy, $N^2$ and the mixed-layer depth.

**Symbols.** $\zeta$ is the relative vorticity, $s_n$ and $s_s$ the normal and shear strain, $W$ the Okubo–Weiss parameter, $\rho$ density and $N^2$ the buoyancy frequency squared.

**Key equations**

- Geostrophy: $u = -\frac{g}{f_c} \frac{\partial \eta}{\partial y}$ and $v = \frac{g}{f_c} \frac{\partial \eta}{\partial x}$
- Okubo–Weiss: $W = s_n^2 + s_s^2 - \zeta^2$, with $s_n = \frac{\partial u}{\partial x} - \frac{\partial v}{\partial y}$ and $s_s = \frac{\partial v}{\partial x} + \frac{\partial u}{\partial y}$; eddy cores have $W < 0$
- Eddy kinetic energy: $\mathrm{EKE} = \frac{1}{2} \left( u'^2 + v'^2 \right)$
- Buoyancy frequency: $N^2 = -\frac{g}{\rho_0} \frac{\partial \rho}{\partial z}$

**Under the hood.** `xrops.ocn` holds `GeostrophicVelocities`, `coriolis_parameter`, `RelativeVorticity`, `StrainMagnitude`, `OkuboWeiss`, `KineticEnergy`, `EddyKineticEnergy`, `density_from_ts`, `BruntVaisalaFrequency` and `MixedLayerDepth`.

**Read more.** [Ocean kinematics from GLORYS and DUACS](../xarray/notebooks/ocean_kinematics_glorys_duacs.ipynb) and [stratification from GLORYS](../xarray/notebooks/ocean_stratification_glorys.ipynb).

**Where it breaks.** Put 2 cm of independent noise on each cell of a 25 km sea-level grid and take centred differences. The geostrophic velocity noise is 0.05 m s⁻¹ at 45°, 0.08 at 30°, 0.15 at 15°, 0.44 at 5° and 1.1 at 2°, larger than most real currents.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 11.1 ★ | Geostrophy: currents from sea level | Gulf Stream | geostrophic balance, the Coriolis parameter, the equator | rework, [ocean kinematics from GLORYS and DUACS](../xarray/notebooks/ocean_kinematics_glorys_duacs.ipynb) |
| 11.2 ★ | Vorticity, strain, Okubo–Weiss: finding eddies | Gulf Stream | vorticity, strain, the Okubo–Weiss parameter, eddy cores | rework, [ocean kinematics from GLORYS and DUACS](../xarray/notebooks/ocean_kinematics_glorys_duacs.ipynb) |
| 11.3 | Kinetic energy and eddy kinetic energy | Gulf Stream | kinetic energy, eddy kinetic energy, means | rework, [ocean kinematics from GLORYS and DUACS](../xarray/notebooks/ocean_kinematics_glorys_duacs.ipynb) |
| 11.4 | Stratification: N² and the mixed layer | Gulf Stream | density, buoyancy frequency, mixed-layer depth | rework, [stratification from GLORYS](../xarray/notebooks/ocean_stratification_glorys.ipynb) |

(mta-ch12)=
### 12 · Budgets

**ELI5.** Draw a box in the sea. Whatever heat, salt or water comes in through the walls and doesn't come out must have stayed inside. If your numbers say otherwise, either something happened inside the box, or your numbers are wrong, and the leftover tells you which.

**What it is.** The first notebook draws a control volume, integrates over it, and sums the fluxes through its walls. The second computes the residuals of the heat, salt and volume budgets, and says how much of a residual is physics and how much is the grid.

**The essence.** A budget closes only if the fluxes are computed on the walls of the cells you integrate over.

**Objectives.** By the end of the chapter you can:

- integrate over a control volume and its walls;
- compute heat, salt and volume residuals;
- tell a numerical residual from a physical one.

**Symbols.** $V$ is the control volume, $\partial V$ its walls, $\hat{\mathbf{n}}$ the outward normal and $c$ a tracer.

**Key equations**

- Tracer budget: $\frac{\mathrm{d}}{\mathrm{d}t} \int_V c  \mathrm{d}V = -\oint_{\partial V} c  \mathbf{u} \cdot \hat{\mathbf{n}}  \mathrm{d}S + \text{sources}$
- Volume budget of an incompressible flow: $\oint_{\partial V} \mathbf{u} \cdot \hat{\mathbf{n}}  \mathrm{d}S = 0$

**Under the hood.** `xrops.budgets` holds `ControlVolumeIntegral`, `BoundaryFlux`, `BudgetResidual`, `HeatBudgetResidual`, `SaltBudgetResidual` and `VolumeBudgetResidual`.

**Read more.** [Process validation](../xarray/notebooks/validation_v4_process.ipynb) and [the budget examples](../xarray/design/examples/budgets.md).

**Where it breaks.** Take a flow with no divergence at all, so the net flux through any box is zero. On its own grid, with the velocities averaged onto the box walls, the box closes exactly. Regrid the same flow bilinearly to a grid 2.5 times coarser first, and three boxes leave residuals between 0.1% and 3.5% of the inflow, which a careless reading calls upwelling.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 12.1 | A control volume and the flux through its walls | Gulf Stream | control volumes, boundary fluxes, closure | new |
| 12.2 | Heat, salt and volume residuals | Gulf Stream | heat, salt and volume budgets, residuals | rework, [process validation](../xarray/notebooks/validation_v4_process.ipynb) |

(mta-part-7)=
## Part VII · The atmosphere

*What do the fields say about the air above you?*

**What it is.** Reanalyses give the air on pressure levels: temperature, humidity, wind and geopotential. This part turns those into the quantities people ask about, such as wind speed, the height of a pressure surface, stability, the boundary layer and columns of gas, then into weather: rivers of moisture, rain and heatwaves.

**The essence.** Most atmospheric answers are an integral over pressure.

**Objectives.** By the end of the part you can:

- compute wind, heights, stability and boundary-layer height;
- integrate columns of water vapour and methane;
- find atmospheric rivers, wet days and heatwaves.

(mta-ch13)=
### 13 · State and columns

**ELI5.** Weather maps give the wind as two numbers, how fast it blows east and how fast north, and the air as pressure levels rather than heights. To say how strong the wind is, how high the 500 hPa surface sits, or whether the air will rise, you have to combine those numbers. To say how much water or methane is in the air above you, you add up every layer from the ground to the top.

**What it is.** The first notebook turns wind components into speed and meteorological direction. The second turns pressure levels into heights with the hypsometric equation. The third computes potential and virtual temperature and the static stability. The fourth finds the boundary-layer height with the bulk Richardson number. The fifth integrates columns, precipitable water and the methane column XCH₄, with averaging kernels. The sixth reads WRF output: destaggered winds and heights above ground.

**The essence.** The thickness between two pressure levels is set by the mean virtual temperature between them.

**Objectives.** By the end of the chapter you can:

- compute wind speed and direction;
- compute heights and thicknesses from temperature and humidity;
- integrate a column and apply an averaging kernel.

**Symbols.** $\alpha$ is the wind direction in degrees, $R_d$ is the gas constant of dry air, 287 J kg⁻¹ K⁻¹, $T_v$ virtual temperature, $q$ specific humidity, $\theta$ potential temperature, $p_0$ = 1000 hPa and $\kappa = R_d / c_p \approx 0.286$.

**Key equations**

- Wind speed and direction: $|\mathbf{u}| = \sqrt{u^2 + v^2}$, and the direction it comes from, clockwise from north, is $\alpha = (270^\circ - \mathrm{atan2}(v, u)) \bmod 360^\circ$
- Hypsometric equation: $z_2 - z_1 = \frac{R_d}{g} \int_{p_2}^{p_1} T_v  \frac{\mathrm{d}p}{p}$, with $T_v \approx T (1 + 0.61 q)$
- Potential temperature: $\theta = T \left( \frac{p_0}{p} \right)^{\kappa}$
- Column of water vapour: $W = \frac{1}{g} \int_{p_\text{top}}^{p_s} q  \mathrm{d}p$

**Under the hood.** `xrops.atm` holds `WindSpeed`, `WindDirection`, `HypsometricHeight`, `PBLHeightBulkRichardson`, `ColumnIntegral`, `destagger`, `wrf_height_agl` and `wrf_wind`. `xrops.atm.gas.ch4` holds `DryAirColumn`, `MixingRatioToColumn` and `ApplyColumnAveragingKernel`. `geophysix.thermo` holds `potential_temperature`, `virtual_temperature` and `hypsometric_thickness`.

**Read more.** [Screen a TROPOMI granule](../xarray/recipes/tropomi_ch4_screen.md) and [the xarray lane](../xarray/index.md).

**Where it breaks.** Compute the thickness from 1000 to 500 hPa in a humid profile with temperature instead of virtual temperature. It comes out 5,746 m instead of 5,770 m, 25 m short, which is the size of a weather signal forecasters look for.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 13.1 ★ | Wind speed and direction from components | Valencia | u and v, speed, meteorological direction | new |
| 13.2 ★ | Pressure levels to heights: the hypsometric equation | Iberia | geopotential, thickness, virtual temperature | new |
| 13.3 | Potential and virtual temperature: is it stable? | Iberia | potential temperature, virtual temperature, static stability | new |
| 13.4 | Boundary-layer height: bulk Richardson | Iberia | bulk Richardson number, boundary-layer height | new |
| 13.5 ★ | Column integrals: precipitable water and XCH₄ | Permian basin | column integrals, dry-air columns, averaging kernels | new, from [screen a TROPOMI granule](../xarray/recipes/tropomi_ch4_screen.md) |
| 13.6 | WRF output: destagger, height above ground, winds | WRF valley run | staggered grids, heights above ground, winds | new |

(mta-ch14)=
### 14 · Weather from fields

**ELI5.** Some weather is a shape in the fields: a long narrow river of wet air flowing in from the ocean, a storm that drops a month of rain in a night, or a week that stays hotter than almost every other week at that time of year. To find them, you add the fields up the right way and compare them with what is normal. Sometimes the fields are too coarse for a valley, and you have to sharpen them with the terrain.

**What it is.** The first notebook computes integrated vapour transport and finds atmospheric rivers by threshold. The second computes rain accumulations, intensity and wet days. The third finds heatwaves with a seasonal percentile threshold and spells of consecutive days. The fourth downscales ERA5 into a valley with a lapse-rate correction for height, then with a learned model.

**The essence.** An event is a threshold that moves with the season, held for a number of days.

**Objectives.** By the end of the chapter you can:

- compute integrated vapour transport;
- count wet days and heavy-rain hours;
- find heatwave spells against a seasonal threshold;
- correct temperature for the height of a valley.

**Symbols.** $\mathrm{IVT}$ is the integrated vapour transport, $\tau(d)$ a threshold for day of year $d$, and $\Gamma$ the lapse rate, about 6.5 K km⁻¹.

**Key equations**

- Integrated vapour transport: $\mathrm{IVT} = \frac{1}{g} \left| \int_{p_\text{top}}^{p_s} q  \mathbf{u}  \mathrm{d}p \right|$
- Seasonal threshold: $\tau(d)$ is the 90th percentile of the values on day of year $d$ over the base years, smoothed across neighbouring days as in chapter 9
- A spell is a run of at least three consecutive days with $f > \tau(d)$
- Height correction: $T_\text{valley} = T_\text{cell} + \Gamma (z_\text{cell} - z_\text{valley})$

**Under the hood.** `xrops.atm.ColumnIntegral` computes IVT, `xrops.interpolate.ResampleTime` builds totals, `pyrox_xtreme.extraction.temporal_threshold`, grouped by day of year, gives the threshold, `pyrox_xtreme.extraction.decluster_runs` turns runs of exceedances into events, and `xrops.interpolate.Refine` and `Downscale` sharpen the field.

**Read more.** [The xarray lane](../xarray/index.md).

**Where it breaks.** An atmospheric river carries its moisture in a low-level jet below 2 km. On a fine vertical grid the IVT is 466 kg m⁻¹ s⁻¹. On five standard levels (1000, 850, 700, 500 and 300 hPa) it is 500, and on eight levels 491, so a threshold of 500 finds a river on one grid and not on the other.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 14.1 | Atmospheric rivers: integrated vapour transport | California coast | moisture flux, vertical integration, IVT thresholds | new |
| 14.2 | Rain: accumulations, intensity and wet days | Valencia | hourly and daily totals, intensity, wet-day counts | new |
| 14.3 ★ | Heatwaves: seasonal percentile thresholds and spells | Iberia | seasonal thresholds, spells, run lengths | new |
| 14.4 | Downscaling ERA5 into a valley with terrain | Alps | refinement, lapse-rate correction, learned downscaling | new |

(mta-part-8)=
## Part VIII · Land and ice

*What is happening on the ground and on the ice?*

**What it is.** The land has its own reanalysis, its own stations and its own satellites, and the ice has its own grids and its own ways to count. This part reads soil, snow and vegetation on land, then measures sea ice and the change of an ice sheet.

**The essence.** On land, height matters; on ice, the area of each cell matters.

**Objectives.** By the end of the part you can:

- read ERA5-Land and land stations, and correct for height;
- build NDVI and snow-cover cubes from scenes;
- compute sea-ice extent and area, and ice drift.

(mta-ch15)=
### 15 · Land

**ELI5.** The ground holds water in its soil and snow on its mountains, and its plants turn green and brown with the seasons. A weather station on a mountain sees a colder day than the big grid square around it, because the station is higher or lower than the square's average. And a dry spell only becomes a drought when it is drier than usual for that place and time of year.

**What it is.** The first notebook reads ERA5-Land: soil moisture in its layers, snow depth and skin temperature. The second reads the surface land stations and compares them with the grid, correcting for height. The third lifts a raster index onto a cube of scenes to build an NDVI climatology. The fourth computes snow cover from NDSI on each scene, skips the clouds and builds a monthly snow fraction. The fifth computes the drought indices SPI and SPEI from rain and evaporation.

**The essence.** Compare a station with its grid cell only after correcting for the difference in height.

**Objectives.** By the end of the chapter you can:

- read a land reanalysis and land stations;
- lift a `GeoArray` operator onto every time step of a cube;
- build a monthly snow fraction that ignores clouds.

**Symbols.** $\Gamma$ is the lapse rate, about 6.5 K km⁻¹, $z_s$ a station's height and $\bar{z}$ the mean height of its cell, $\rho_\text{NIR}$, $\rho_\text{red}$, $\rho_\text{green}$ and $\rho_\text{SWIR}$ reflectances, and $F$ a distribution function.

**Key equations**

- Height correction: $T_s = T_\text{cell} - \Gamma (z_s - \bar{z})$ is the cell's temperature moved to the station's height
- NDVI: $\frac{\rho_\text{NIR} - \rho_\text{red}}{\rho_\text{NIR} + \rho_\text{red}}$, and NDSI: $\frac{\rho_\text{green} - \rho_\text{SWIR}}{\rho_\text{green} + \rho_\text{SWIR}}$
- SPI: $\mathrm{SPI} = \Phi^{-1}(F(P_k))$, where $P_k$ is the rain summed over $k$ months, $F$ its fitted distribution and $\Phi$ the standard normal distribution function

**Under the hood.** `geoproducts.cds.load_cds` reads the `era5.land` preset, `geoproducts.cds.CDSInsituArchive` reads the `cds_insitu_land` stations, `xrops.Lift` runs `geoops.NDVI` and `geoops.NDSI` on every time step, and `xrops.anomaly` builds the climatology. The drought indices need code we don't have yet.

**Read more.** [Cross to xarray](../array/how-to/xarray.md) and [the xarray lane](../xarray/index.md).

**Where it breaks.** In the Alps, a station sits far from the mean height of a 9 km cell. With a lapse rate of 6.5 K km⁻¹, a station 300 m below the cell's mean height is 1.9 K warmer than the cell, one 800 m below is 5.2 K warmer, and one 1,500 m below is 9.8 K warmer, a bias larger than any trend you were looking for.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 15.1 ★ | ERA5-Land: soil moisture, snow depth, skin temperature | Iberia | land reanalysis, soil layers, snow, skin temperature | new |
| 15.2 | Land stations: the surface in-situ network | Alps | in-situ land stations, elevation, representativeness | new |
| 15.3 | Vegetation through time: an NDVI climatology on a cube | Iberia | lifted raster indices, a cube of NDVI, its climatology | new |
| 15.4 | Snow cover: from NDSI scenes to a monthly fraction | Alps | NDSI on each scene, cloud gaps, monthly snow fraction | new |
| 15.5 | Drought: SPI and SPEI from rain and evaporation | Iberia | standardised indices, accumulation windows, distributions | new ⚒ |

(mta-ch16)=
### 16 · Ice

**ELI5.** Every winter the sea around the North Pole freezes, and every summer much of it melts. To say how much ice there is, you count the squares of your map that are icy, but near the pole the squares are tiny, so counting them as if they were big makes the ice look enormous. And a square that is only partly icy can count fully or partly, which gives two different answers.

**What it is.** The first notebook reads sea-ice concentration from OSTIA and reprojects it onto a polar stereographic grid. The second computes sea-ice extent and area, with thresholds and cell areas. The third computes ice drift with optical flow between two days. The fourth computes the elevation change of an ice sheet from altimetry tracks and their crossovers.

**The essence.** Weight every cell by its area, and say whether you mean extent or area.

**Objectives.** By the end of the chapter you can:

- reproject a latitude–longitude field to a polar grid;
- compute extent and area and say why they differ;
- compute drift vectors from two days of concentration.

**Symbols.** $c_i$ is the ice concentration of cell $i$, between 0 and 1.

**Key equations**

- Sea-ice extent: $E = \sum_i A_i  \mathbf{1}[c_i \geq 0.15]$
- Sea-ice area: $S = \sum_i A_i  c_i$
- Optical flow: find the displacement $\mathbf{d}$ that makes $c(\mathbf{x} + \mathbf{d}, t_2) \approx c(\mathbf{x}, t_1)$, with a smooth $\mathbf{d}$

**Under the hood.** `geoproducts.cmems.load_cmems` reads OSTIA, whose `ICE_CONC` variable is sea-ice concentration on a 0.05° grid, `xrops.geom.ReprojectMatch` moves it to a polar grid, and `geoops.geom.OpticalFlowTVL1` takes each pair of days, turned into `GeoArray`s with `GeoArray.from_xarray`, and returns the drift in pixels. A reader for ice-sheet altimetry tracks is the code we don't have yet.

**Read more.** [The CMEMS SST products](../xarray/notebooks/cmems_sst_products.ipynb) and [Along-track SSH](../xarray/notebooks/ocean_alongtrack_ssh.ipynb), which uses the same kind of tracks.

**Where it breaks.** Count the ice north of 72° N on a 0.05° latitude–longitude grid with every cell the size of a cell at 60° N, and the area comes out 3.2 times too large. Count every cell at its size at the equator, and it is 6.4 times too large. In a marginal ice zone, where the concentration falls from 90% to nothing, the extent is 1.37 times the area, so the two numbers can never be compared.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 16.1 | Sea-ice concentration from OSTIA, onto a polar grid | Arctic | sea-ice concentration, polar stereographic reprojection | rework, [CMEMS SST products](../xarray/notebooks/cmems_sst_products.ipynb) |
| 16.2 | Sea-ice extent and area: thresholds and cell areas | Arctic | the 15% threshold, extent against area, cell areas | new |
| 16.3 | Sea-ice drift: optical flow between two days | Arctic | optical flow on a cube, drift vectors | new |
| 16.4 | Ice-sheet elevation change from altimetry tracks | Greenland | along-track elevations, crossovers, elevation change | new ⚒ |

(mta-part-9)=
## Part IX · Scales and modes

*Which sizes and which patterns hold the energy?*

**What it is.** A field mixes big slow things and small fast ones, and a few patterns that come back again and again. This part splits a field by scale, with spectra and wavelets, and by pattern, with EOFs and their relatives.

**The essence.** A spectrum says how much, a wavelet says how much and where, and an EOF says which pattern.

**Objectives.** By the end of the part you can:

- compute 1-D, isotropic and rotary spectra and their slopes;
- compute scalograms with their cone of influence and significance;
- compute EOFs and say which ones to trust.

(mta-ch17)=
### 17 · Spectra

**ELI5.** A song is made of low notes and high notes, and a spectrum tells you how loud each note is. A field of sea level is the same: big swirls and small swirls, and the spectrum says how much energy sits at each size. But if you cut the song off abruptly at the ends, you hear a click that has every note in it, and it drowns the quiet high notes.

**What it is.** The first notebook computes power spectra along a track, with windows, detrending and slopes. The second computes isotropic spectra of a 2-D field, by summing over rings of wavenumber. The third computes rotary spectra, which split clockwise from anticlockwise motion, and the coherence between two series. The fourth computes the spectral fluxes of energy and enstrophy, which say which way energy moves between scales.

**The essence.** Detrend and taper before you transform, or the edges write their own spectrum.

**Objectives.** By the end of the chapter you can:

- compute a spectrum and fit its slope;
- compute an isotropic spectrum of a map;
- split motion into clockwise and anticlockwise parts.

**Symbols.** $k$ is the wavenumber, $\hat{f}(k)$ the Fourier transform of $f$, $w$ a window such as Hann, and $E(k)$ the spectrum.

**Key equations**

- Periodogram: $E(k) = \frac{1}{N} \left| \sum_{n} w_n f_n e^{-2 \pi i k n / N} \right|^2$
- Spectral slope: $E(k) \propto k^{-\beta}$, fitted as a line in $\log E$ against $\log k$
- Isotropic spectrum: $E(\kappa) = \sum_{\kappa \leq |\mathbf{k}| < \kappa + \Delta \kappa} |\hat{f}(\mathbf{k})|^2$

**Under the hood.** `xrops.transforms` holds `PowerSpectrum`, `isotropic_power_spectrum`, `fit_spectral_slope`, `compensated_spectrum`, `RotarySpectrum`, `Coherence`, `CrossSpectrum`, `KESpectralFlux` and `EnstrophySpectralFlux`.

**Read more.** [The PSD validation plots](../xarray/notebooks/validation_v1_psd_plots.ipynb).

**Where it breaks.** Take a signal whose spectrum falls as $k^{-3}$, cut a piece of it, and fit the slope. Without detrending or a window, the fitted slope is −2.0, because the jump between the two ends leaks energy into every wavenumber. With a linear detrend and a Hann window, it is −3.06.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 17.1 ★ | Power spectra: windows, detrending, slopes | Gulf Stream | periodograms, windows, detrending, spectral slopes | rework, [along-track SSH](../xarray/notebooks/ocean_alongtrack_ssh.ipynb), [PSD plots](../xarray/notebooks/validation_v1_psd_plots.ipynb) |
| 17.2 | Isotropic spectra of a 2-D field | Gulf Stream | wavenumber rings, isotropy, compensated spectra | rework, [PSD plots](../xarray/notebooks/validation_v1_psd_plots.ipynb) |
| 17.3 | Rotary spectra and coherence | Gulf Stream | clockwise and anticlockwise energy, coherence | new |
| 17.4 | Spectral fluxes of energy and enstrophy | Gulf Stream | spectral transfer, cascades, fluxes | new |

(mta-ch18)=
### 18 · Wavelets and modes

**ELI5.** A spectrum tells you which notes were played in a song, but not when. A wavelet tells you both, like sheet music. And sometimes a field keeps making the same few shapes, like El Niño's warm tongue across the Pacific, and you want to find those shapes and how strong each one is.

**What it is.** The first notebook computes wavelet scalograms with their cone of influence and significance against red noise. The second band-passes a field by wavelength, to keep the mesoscale or the submesoscale. The third computes empirical orthogonal functions, the patterns that explain the most variance, and North's rule for which to trust. The fourth computes independent components and non-negative factors, which find patterns of another kind.

**The essence.** Two modes with almost the same variance cannot be told apart, and EOFs mix them.

**Objectives.** By the end of the chapter you can:

- compute and read a scalogram, with the region where the edges spoil it;
- band-pass by wavelength;
- compute EOFs and test whether two of them are separable.

**Symbols.** $\mathbf{X}$ is the anomaly matrix of shape $(T, M)$ for $T$ times and $M$ places, $\mathbf{e}_j$ the $j$-th EOF, $\lambda_j$ its eigenvalue and $\psi$ a wavelet.

**Key equations**

- EOFs: $\mathbf{X} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{E}^\top$, with the EOFs $\mathbf{e}_j$ as the columns of $\mathbf{E}$ and $\lambda_j = \sigma_j^2 / (T - 1)$
- North's rule: $\delta \lambda_j \approx \lambda_j \sqrt{2 / T}$, and two EOFs whose eigenvalues are closer than that are mixed
- Wavelet transform: $W(s, t) = \int f(t') \frac{1}{\sqrt{s}} \psi^\star\left(\frac{t' - t}{s}\right) \mathrm{d}t'$

**Under the hood.** `xrops.wavelets` holds `WaveletScalogram`, `WaveletPowerSpectrum`, `WaveletSignificance`, `build_coi_mask` and `BandpassWavelength`, and `xrops.transforms` holds `eof`, `eof_project`, `eof_reconstruct`, `ica` and `nmf`.

**Read more.** [The xarray lane](../xarray/index.md).

**Where it breaks.** Draw 50 samples of a field with two modes and compare the first EOF with the true first mode. When the second mode has half the variance of the first, the median correlation is 0.99 and the worst of 50 trials 0.86. When it has 90%, the median is 0.84 and the worst 0.04, and at 97% the median is 0.78: the first EOF is then a mixture, not a mode.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 18.1 ★ | Wavelets: scalogram, cone of influence | Mediterranean | continuous wavelets, scalograms, cone of influence, significance | new |
| 18.2 | Band-pass by wavelength | Gulf Stream | band-pass filters in wavelength, mesoscale and submesoscale | new |
| 18.3 ★ | EOFs: the modes of a field | Tropical Pacific | empirical orthogonal functions, explained variance, North's rule | new |
| 18.4 | ICA and NMF | Tropical Pacific | independent components, non-negative factors | new |

(mta-part-10)=
## Part X · Scale it up on cubes

*What changes when the cube does not fit in memory?*

**What it is.** A decade of daily global fields is far larger than a laptop's memory. This part cuts cubes into pieces along any dimension, runs them lazily with Dask, lifts raster operators onto every time step, and fits models on samples of a cube that apply anywhere.

**The essence.** Every piece needs the halo its operator reads, in space and in time.

**Objectives.** By the end of the part you can:

- patch a cube along space and time with halos;
- run a pipeline lazily on chunks;
- fit a model on a cube and apply it as an operator.

(mta-ch19)=
### 19 · Cubes in pieces

**ELI5.** A big jigsaw does not fit on a small table, so you work on one part at a time. But a piece at the edge of a part needs to see its neighbours to know where it goes. If you smooth a field piece by piece without showing each piece its neighbours, every seam comes out wrong.

**What it is.** The first notebook patches a cube along any dimensions, with halos and overlap-add, on any carrier. The second makes time windows and stencils, with lookbacks for models that use the past. The third chunks a cube with Dask and builds lazy graphs. The fourth lifts raster operators from the first series onto every time step of a cube.

**The essence.** The halo of a patch is the reach of the operator that runs on it.

**Objectives.** By the end of the chapter you can:

- patch a cube in space and time, with halos;
- make time windows and stencils;
- run a lazy pipeline and lift `GeoArray` operators onto it.

**Symbols.** $L$ is the length of a patch, $h$ its halo and $r$ the reach of the operator.

**Key equations**

- A patch is correct in its interior when $h \geq r$; a moving average of length 30 reaches 15 steps either way

**Under the hood.** `geopatcher.SpatialPatcher` over `geopatcher.fields.XarrayField` patches a cube, `geopatcher.TemporalPatcher` makes time windows, `xarray` with Dask chunks it, and `xrops.Lift` runs a `GeoArray` operator on each time step.

**Read more.** [N-D patching of xarray](../patcher/recipes/xarray-nd-patching.md), [temporal patching](../patcher/recipes/temporal-patching.md), [temporal stencils](../patcher/recipes/temporal-stencils.md) and [Dask](../xarray/dask.md).

**Where it breaks.** Compute a 30-day running mean of ten years of daily values on 90-day patches with no halo. At every seam the window runs out of days, and 31% of the days come out wrong by more than 1% of the spread.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 19.1 ★ | Patches of a cube: any dims, any carrier | Gulf Stream | N-D patches, halos, overlap-add on a cube | new, from [N-D patching of xarray](../patcher/recipes/xarray-nd-patching.md) |
| 19.2 | Temporal patches and stencils | Mediterranean | time windows, stencils, lookbacks | new, from [temporal patching](../patcher/recipes/temporal-patching.md), [temporal stencils](../patcher/recipes/temporal-stencils.md) |
| 19.3 | Chunked cubes with Dask | Mediterranean | chunks, lazy graphs, compute | new, from [Dask](../xarray/dask.md) |
| 19.4 | Raster operators lifted onto a cube | Iberia | Lift, raster operators per time step | new |

(mta-ch20)=
### 20 · Models on a cube

**ELI5.** You can teach a model to guess a field from other fields, using samples from a cube. But days next to each other are almost the same, so if you test on days that sit between your training days, the test is too easy and the model looks brilliant. Test on days it has never been near, and you see how good it really is.

**What it is.** The first notebook samples a cube, fits an estimator once and applies it on any cube. The second wraps a JAX or scikit-learn model as an operator in a pipeline. The third builds Fourier features of space and time, random Fourier features and positional encodings.

**The essence.** Split by blocks of time, not by random days, because neighbouring days share their answer.

**Objectives.** By the end of the chapter you can:

- fit an estimator on samples of a cube and apply it to another;
- wrap a model as an operator;
- build features of space and time.

**Symbols.** $\mathbf{x}$ is a position in space and time, $\mathbf{W}$ a matrix of random frequencies and $\phi$ a feature map.

**Key equations**

- Random Fourier features: $\phi(\mathbf{x}) = \sqrt{2 / D} \cos(\mathbf{W} \mathbf{x} + \mathbf{b})$, with $D$ features
- $R^2 = 1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2}$, which is negative when the model is worse than the mean

**Under the hood.** `xrops.learn.XarrayEstimator` fits on a cube, `xrops.inference` holds `ModelOp`, `JaxModelOp` and `SklearnModelOp`, and `xrops.transforms` holds `FourierFeatures`, `RandomFourierFeatures` and `PositionalEncoding`.

**Read more.** [A scikit-learn recipe on patches](../xarray/notebooks/sklearn_patchwise_recipe.ipynb) and [ModelOp](../xarray/notebooks/inference_modelop_demo.ipynb).

**Where it breaks.** Predict a slowly changing series (day-to-day correlation 0.95) from nothing but the date, with five nearest neighbours. On a random split of days, $R^2$ is 0.88, because every test day has training days on both sides. Hold out the last 30% instead, and $R^2$ is −4.5: the model knew nothing.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 20.1 ★ | An estimator on a cube: fit once, apply anywhere | Gulf Stream | samples from a cube, fit once, predict on any cube | rework, [scikit-learn on patches](../xarray/notebooks/sklearn_patchwise_recipe.ipynb) |
| 20.2 | A JAX or sklearn model as an operator | Gulf Stream | ModelOp, JaxModelOp, SklearnModelOp | rework, [ModelOp](../xarray/notebooks/inference_modelop_demo.ipynb) |
| 20.3 | Fourier features of space and time | Mediterranean | Fourier features, random Fourier features, positional encodings | new |

(mta-part-11)=
## Part XI · Is it right?

*How close is it, at which scales, and is one better than another?*

**What it is.** A field is only useful if you know how far to trust it. This part pairs fields with independent observations, scores them pointwise, by scale, as ensembles and as structures, tests whether one method really beats another, and draws the panels that show it.

**The essence.** Score at the scale the observation can see, and test differences before you claim them.

**Objectives.** By the end of the part you can:

- match fields with stations, tracks and model states;
- score bias, RMSE, correlation, resolved scale, CRPS and structure;
- test whether one method beats another, and show it in panels.

(mta-ch21)=
### 21 · Matchups

**ELI5.** To check a map, you need somebody who was there: a rain gauge, a buoy, a satellite track. But the gauge measured one garden for one hour, and the map gives the average of a big square for a whole day. Even a perfect map won't match the gauge, and you have to know how much mismatch is just the difference in size.

**What it is.** The first notebook matches a satellite or a reanalysis with stations in a window of space and time. The second matches model states, analyses and forecasts at each lead time with observations. The third aligns grids exactly, to the pixel, before comparing them cell by cell.

**The essence.** A point and a cell disagree even when the cell is perfect, because they measure different things.

**Objectives.** By the end of the chapter you can:

- collocate fields and observations in space and time;
- match forecasts by lead time;
- align two grids exactly.

**Symbols.** $\Delta x$ and $\Delta t$ are the windows of a matchup, and $\ell$ the correlation length of the field.

**Key equations**

- A matchup pairs $f(\mathbf{x}, t)$ with $y_k$ when $\lVert \mathbf{x} - \mathbf{x}_k \rVert \leq \Delta x$ and $|t - t_k| \leq \Delta t$
- The error of a perfect cell against a point grows as the cell becomes large next to $\ell$

**Under the hood.** `geocatalog.matchup` pairs fields with observations, and `xrops.interpolate.SampleAtPoints` and `AlongTrack` sample a field at stations and along tracks.

**Read more.** [Matchups](../catalog/how-to/matchup.md), [model states](../catalog/how-to/model-states.md) and [grid alignment](../catalog/how-to/grid-alignment.md).

**Where it breaks.** Take convective rain with a correlation length of 5 km and a perfect reanalysis cell of 28 km. The gauge at the centre of the cell and the cell itself have a correlation of only 0.67, and an RMSE of 0.70 of the gauge's spread, though the cell has no error at all.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 21.1 ★ | Satellite against station, in space and time | Valencia | space and time windows, collocation, representativeness | new, from [matchups](../catalog/how-to/matchup.md) |
| 21.2 | Model states against observations | Gulf Stream | analyses, forecasts, lead times, collocation | new, from [model states](../catalog/how-to/model-states.md) |
| 21.3 | Exact grid alignment | Gulf Stream | grid alignment, pixel precision, misalignment | new, from [grid alignment](../catalog/how-to/grid-alignment.md) |

(mta-ch22)=
### 22 · Scores

**ELI5.** One number can't say how good a map is. You want to know if it is too warm or too cold, how far off it is on average, whether it gets the big swirls but blurs the small ones, and whether its uncertainty is honest. And a sharp map that puts a swirl slightly in the wrong place can score worse than a blurry map that has no swirl at all, which is unfair.

**What it is.** The first notebook scores bias, RMSE and correlation by region, with area weights. The second computes the effective resolution: the scale below which the error has as much energy as the signal. The third scores ensembles with the CRPS, the rank histogram and the reliability curve. The fourth scores structure with SSIM and gradient differences, and explains the double penalty. The fifth tests whether one method is better than another, with the Diebold–Mariano test.

**The essence.** Pointwise scores punish a feature in the wrong place twice, so add scores of scale and structure.

**Objectives.** By the end of the chapter you can:

- score by region with area weights;
- compute the resolved scale of a field;
- score an ensemble and test a difference.

**Symbols.** $\hat{f}$ is the estimate and $f$ the reference, $E_\text{err}$ and $E_\text{ref}$ the spectra of the error and of the reference, $F$ a forecast distribution and $d_t$ a loss difference.

**Key equations**

- Area-weighted RMSE: $\mathrm{RMSE} = \sqrt{\frac{\sum_i w_i (\hat{f}_i - f_i)^2}{\sum_i w_i}}$
- PSD score: $1 - \frac{E_\text{err}(k)}{E_\text{ref}(k)}$, and the resolved scale is where it falls to 0.5
- CRPS: $\mathrm{CRPS}(F, y) = \int (F(z) - \mathbf{1}[z \geq y])^2  \mathrm{d}z$
- Diebold–Mariano: $\mathrm{DM} = \frac{\bar{d}}{\sqrt{\hat{\sigma}^2_{\bar{d}}}}$, with $d_t$ the difference of the two losses at time $t$ and $\hat{\sigma}^2_{\bar{d}}$ its variance corrected for autocorrelation

**Under the hood.** `xrops.metrics` holds `Bias`, `RMSE`, `Correlation`, `EvaluateByRegion`, `PSDScore`, `resolved_scale`, `CRPS`, `RankHistogram`, `ReliabilityCurve`, `SSIM`, `GradientDifference` and `DieboldMariano`.

**Read more.** [Validation by scale](../xarray/notebooks/validation_v1_scales.ipynb), [the PSD plots](../xarray/notebooks/validation_v1_psd_plots.ipynb) and [data representation](../xarray/notebooks/validation_v2_data_representation.ipynb).

**Where it breaks.** Forecast an eddy with a radius of 20 km, but put it in the wrong place. Displaced by 10 km, its RMSE is 0.062; by 20 km, 0.118; by 40 km, 0.199. A flat forecast with no eddy at all scores 0.177, so at twice its radius the right eddy in the wrong place scores worse than no eddy.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 22.1 ★ | Bias, RMSE and correlation by region | Gulf Stream | pointwise scores, regions, area weights | rework, [validation by scale](../xarray/notebooks/validation_v1_scales.ipynb) |
| 22.2 ★ | Effective resolution: the PSD score | Gulf Stream | PSD of the error, resolved scale | rework, [PSD plots](../xarray/notebooks/validation_v1_psd_plots.ipynb) |
| 22.3 | Probabilistic: CRPS, rank histogram, reliability | Gulf Stream | ensembles, CRPS, rank histograms, reliability | rework, [data representation](../xarray/notebooks/validation_v2_data_representation.ipynb) |
| 22.4 | Structure: SSIM and gradient differences | Gulf Stream | structural similarity, gradients, the double penalty | rework, [data representation](../xarray/notebooks/validation_v2_data_representation.ipynb) |
| 22.5 | Is one better? The Diebold–Mariano test | Gulf Stream | paired errors, autocorrelation, significance | new |

(mta-ch23)=
### 23 · Panels

**ELI5.** Scores are numbers, and people believe pictures. A map shows where the error is, a diagram of time against longitude shows how it moves, and a curve of skill against forecast days shows when the forecast stops being useful. Always draw the simplest forecast too, so everyone can see how much better yours is.

**What it is.** The first notebook draws maps, Hovmöller diagrams and time series of fields and their errors. The second draws skill by lead time and by scale, against baselines such as persistence and climatology.

**The essence.** A skill curve means nothing without its baseline.

**Objectives.** By the end of the chapter you can:

- draw map, Hovmöller and time-series panels;
- draw skill against lead time and scale, with baselines.

**Symbols.** $\tau$ is the lead time and $\rho(\tau)$ the correlation of a forecast with the truth at that lead.

**Key equations**

- Persistence of a series with lag-one correlation $\phi$: $\rho(\tau) = \phi^\tau$

**Under the hood.** `xrops.viz.validation` holds `SpatialMapPanel`, `HovmollerPanel`, `TimeSeriesErrorPanel`, `LeadTimeSkillPanel` and `ScaleSkillPanel`, and `xrops.metrics.SkillByLeadTime` computes the curves.

**Read more.** [The validation capstone](../xarray/notebooks/validation_v6_capstone.ipynb).

**Where it breaks.** Persistence, which forecasts that tomorrow is today, is a strong baseline for slow fields. For a daily series with a lag-one correlation of 0.95, it has a correlation of 0.95 at one day, 0.70 at a week, 0.49 at two weeks and 0.21 at a month. A forecast with a correlation of 0.7 at a week looks good on its own and adds nothing.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 23.1 | Maps, Hovmöller diagrams and time series | Gulf Stream | maps, Hovmöller diagrams, time series panels | rework, [validation capstone](../xarray/notebooks/validation_v6_capstone.ipynb) |
| 23.2 | Skill by lead time and by scale | Gulf Stream | lead-time skill, baselines, scale skill | rework, [validation by scale](../xarray/notebooks/validation_v1_scales.ipynb), [validation capstone](../xarray/notebooks/validation_v6_capstone.ipynb) |

(mta-part-12)=
## Part XII · Store it

*How do you hand the cube to the next person?*

**What it is.** A cube that took a week to compute should be read in seconds by somebody else. This part writes Zarr with chunks chosen for how it will be read, keeps versions with Icechunk, and writes NetCDF that other tools can open.

**The essence.** Choose the chunks for the reads you expect, because every read pulls whole chunks.

**Objectives.** By the end of the part you can:

- write Zarr with chunks chosen for time series or for maps;
- commit versions of a cube and go back to them;
- write CF-compliant NetCDF.

(mta-ch24)=
### 24 · Write it

**ELI5.** A cube on disk is cut into boxes, and to read anything you must open the whole box it is in. If the boxes are thin slices of one day each, a map is quick, but the history of one place has to open every box. If the boxes are tall columns, it is the other way round.

**What it is.** The first notebook writes Zarr with chunk shapes chosen for reading by time or by space, with compression and consolidated metadata. The second writes to Icechunk: commits, branches and snapshots, and transactions that write several groups at once. The third writes NetCDF that others can read, with CF attributes, encodings and compression.

**The essence.** A chunk shape is a bet on how the cube will be read.

**Objectives.** By the end of the chapter you can:

- choose chunks and compute what a read costs;
- commit a cube to Icechunk and read an older version;
- write a NetCDF file that passes a CF check.

**Symbols.** $(c_t, c_y, c_x)$ is the chunk shape of a $(T, N_y, N_x)$ cube, and $b$ the bytes per value.

**Key equations**

- Bytes read for one place's time series: $\lceil T / c_t \rceil  c_t c_y c_x  b$
- Bytes read for one map: $\lceil N_y / c_y \rceil \lceil N_x / c_x \rceil  c_t c_y c_x  b$

**Under the hood.** `xarray.Dataset.to_zarr` writes the chunks, `geocloud.icechunk.open_repo` and `open_dataset` open a repository and read a snapshot, `geocloud.hdf.read_netcdf` reads NetCDF back, and `geoproducts.apply_cf_attrs` and `validate_dataset` set and check the CF attributes. Writing several groups in one transaction needs code we don't have yet.

**Read more.** [Icechunk](../cloud/how-to/icechunk.md), [HDF and NetCDF](../cloud/how-to/hdf.md) and [Dask](../xarray/dask.md).

**Where it breaks.** Store ten years of daily global quarter-degree fields, a cube of 3650 × 720 × 1440 float32 values. With daily slices as chunks, one map reads 4 MB, but one place's time series reads 15.1 GB to get 14.6 kB. With columns of 3650 × 32 × 32, the series reads 15 MB and a map reads 15.5 GB. Chunks of 365 × 180 × 180 read 0.47 GB for the series and 1.5 GB for the map, a middle that serves both.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 24.1 ★ | Zarr: chunks for reading by time or by space | Mediterranean | chunk shapes, compression, consolidated metadata | new |
| 24.2 | Icechunk: versions and transactions | Mediterranean | commits, branches, snapshots, transactions | new, from [Icechunk](../cloud/how-to/icechunk.md) ⚒ |
| 24.3 | NetCDF that others can read | Mediterranean | CF attributes, encodings, compression | new, from [read HDF and NetCDF](../cloud/how-to/hdf.md) |

(mta-part-13)=
## Part XIII · Put it to work

*Can you answer a real question from start to finish?*

**What it is.** Each capstone answers one question with the whole series: read, align, compute, score and store. None of them adds a new operator; they show which ones a real question needs.

**The essence.** A real answer uses a dozen chapters and states how far to trust it.

**Objectives.** By the end of the part you can:

- build an analysis from a question to a stored, scored answer;
- say which chapters a new question needs.

(mta-ch25)=
### 25 · Capstones

**ELI5.** You have learned to read maps, line them up, find their seasons, take their slopes, check them and store them. Now you use all of it to answer real questions: where the Gulf Stream's eddies are, whether the Mediterranean had a heatwave, how much Arctic ice is left in September, how much rain fell on Valencia, and how much methane hangs over an oil field.

**What it is.** The first capstone finds Gulf Stream eddies from altimetry tracks and scores them. The second finds a marine heatwave in the Mediterranean against a climatology. The third follows the Arctic sea-ice minimum year by year. The fourth checks ERA5 rain over Valencia against the gauges. The fifth maps methane over a basin from TROPOMI.

**The essence.** The baseline you choose decides what you call extreme.

**Objectives.** By the end of the chapter you can:

- put a dozen operators together to answer one question;
- choose and defend a baseline.

**Symbols.** None beyond the earlier chapters.

**Key equations**

- A marine heatwave is at least five days with $f > \tau(d)$, where $\tau(d)$ is the 90th percentile for day $d$ over a base period

**Under the hood.** Each capstone is a `Sequential` of operators from the earlier chapters.

**Read more.** [The validation capstone](../xarray/notebooks/validation_v6_capstone.ipynb) and [the methane plume products](../xarray/recipes/methane_plume_products.md).

**Where it breaks.** Warm a sea by 0.3 °C per decade for 40 years and set the heatwave threshold at the 90th percentile. With a threshold from the first 30 years, 26% of the days of the last year are above it, more than twice the 10% you designed. With a threshold from the last 10 years, 11% are, so the same sea is in a heatwave for a quarter of the year or for a tenth of it, depending on the baseline.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 25.1 | Gulf Stream eddies from altimetry | Gulf Stream | tracks, gridding, geostrophy, Okubo–Weiss, scores | new |
| 25.2 | A marine heatwave in the Mediterranean | Mediterranean | climatology, thresholds, spells, baselines | new |
| 25.3 | The Arctic sea-ice minimum, year by year | Arctic | concentration, extent, area, trends | new |
| 25.4 | Valencia: ERA5 rain against the gauges | Valencia | matchups, accumulations, representativeness, scores | new |
| 25.5 | Methane over a basin from TROPOMI | Permian basin | screening, gridding, averaging kernels, enhancements | new |

(mta-left-out)=
## What this page leaves out

These subjects use fields and are taught elsewhere, on purpose.

- **Taught in the first geotoolz series, [From the archive to the map](archive-to-map.md):** finding scenes, reading products, calibration, georeferencing, cloud masks and spectral indices, on the `GeoArray` carrier.
- **Taught in the [simulation series](https://jejjohnson.github.io/sesmax/tutorials/):** making fields with ocean and atmosphere models.
- **Taught in the [data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/):** combining observations with a model.
- **Taught in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/):** gap filling and interpolation with an error bar.
- **Taught in the [methane series](https://jejjohnson.github.io/plumax/tutorials/):** plumes and emission rates from methane columns.
- **Not planned here:** the statistics of extremes beyond thresholds and spells, such as return levels, which belong to pyrox-xtreme and its series [Extremes and events](https://jejjohnson.github.io/pyrox/extremes-and-events), and trends with their significance.

(mta-build-list)=
## What has to be built first

Three notebooks carry a ⚒, and none of them is on the core path. Sea ice (16.1) needs no new code, because OSTIA carries the sea-ice concentration.

| For | What is missing | Issue |
| --- | --- | --- |
| 15.5 | SPI and SPEI: fit a distribution to accumulated rain, or rain minus evaporation, and map it to a standard normal | [geotoolz#934](https://github.com/jejjohnson/geotoolz/issues/934) |
| 16.4 | a reader for ice-sheet altimetry tracks, with crossovers | [geotoolz#935](https://github.com/jejjohnson/geotoolz/issues/935) |
| 24.2 | writing several groups of an Icechunk repository in one transaction | [geotoolz#665](https://github.com/jejjohnson/geotoolz/issues/665) |

(mta-written)=
## Where the written pages go

The how-to pages stay where they are, because they answer one question each. The series takes over the notebooks below, and links the how-tos from the notebooks that use them.

| Written page | Goes into |
| --- | --- |
| [Operators and pipelines](../xarray/notebooks/operators_pipeline_demo.ipynb) | 1.1 |
| [Ocean kinematics from GLORYS and DUACS](../xarray/notebooks/ocean_kinematics_glorys_duacs.ipynb) | 1.1, 11.1, 11.2, 11.3 |
| [Stratification from GLORYS](../xarray/notebooks/ocean_stratification_glorys.ipynb) | 6.3, 11.4 |
| [Along-track SSH](../xarray/notebooks/ocean_alongtrack_ssh.ipynb) | 3.2, 7.3, 17.1 |
| [The CMEMS SST products](../xarray/notebooks/cmems_sst_products.ipynb) | 2.1, 7.1, 16.1 |
| [The CMEMS SSH products](../xarray/notebooks/cmems_ssh_products.ipynb) | 3.2, 7.1 |
| [NaN-aware smoothing](../xarray/notebooks/nan_aware_smoothing.ipynb) | 8.3 |
| [The grad quickstart](../xarray/notebooks/xrgrad_quickstart.ipynb) | 10.1, 10.2 |
| [A scikit-learn recipe on patches](../xarray/notebooks/sklearn_patchwise_recipe.ipynb) | 20.1 |
| [ModelOp, JaxModelOp and SklearnModelOp](../xarray/notebooks/inference_modelop_demo.ipynb) | 20.2 |
| [Validation by scale](../xarray/notebooks/validation_v1_scales.ipynb) | 22.1, 23.2 |
| [The PSD plots](../xarray/notebooks/validation_v1_psd_plots.ipynb) | 17.1, 17.2, 22.2 |
| [Data representation](../xarray/notebooks/validation_v2_data_representation.ipynb) | 22.3, 22.4 |
| [Process validation](../xarray/notebooks/validation_v4_process.ipynb) | 12.2 |
| [The validation capstone](../xarray/notebooks/validation_v6_capstone.ipynb) | 23.1, 23.2 |
