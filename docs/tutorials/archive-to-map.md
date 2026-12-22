---
title: From the archive to the map
subtitle: "From a catalogue search to a calibrated map on a grid, with geotoolz: 100 notebooks in ten parts"
short_title: From the archive to the map
description: "The contents of the first geotoolz tutorial series: 100 notebooks in 22 chapters and ten parts, from raw archives to calibrated, gridded maps, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

Somewhere in an archive there is a picture of the place you care about, taken on the day you care about. It is cut into tiles that don't match your area, stored as counts that are not yet light, on a grid that is not yours, with clouds over half of it and a few stripes that the sensor added for free. This series goes from that archive to a map you can trust: find the scene, read only the bytes you need, turn counts into reflectance, put every pixel on one grid, decide which pixels to believe, and turn light into variables such as greenness, water, burn severity and minerals. Then it does the same for a thousand scenes, and hands the result on. Every step is an operator from [geotoolz](https://github.com/jejjohnson/geotoolz) that works on one carrier, the `GeoArray`: an array that knows where it is. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 40 notebooks with a ★ are the core path, which goes from one search to a map that somebody else can use, and can be read alone and in order. If you already have your scenes on disk, read [Part I](#atm-part-1) and then start at [Part IV](#atm-part-4). If your scenes are already calibrated and on one grid, start at [Part V](#atm-part-5).

**Where this series stops.** It ends where the carrier changes. Up to level L2 a scene is a raster with a transform and bands, and geotoolz works on it as a `GeoArray`. From level L3 a field is a cube with named dimensions, and the second series, [From the map to the answer](map-to-answer.md), works on it with xrtoolz and xarray. The last notebook of this series, [21.4](#atm-ch21), is also notebook 1.2 of the next.

**Who does what.** [geoarray](../array/index.md) holds the carrier, [geocatalog](../catalog/index.md) finds the scenes, [geocloud](../cloud/index.md) moves the bytes, [geoproducts](../products/index.md) knows each sensor, [geoops](../operators/index.md) holds the operators, and [geopatcher](../patcher/index.md) cuts big things into small ones. Every step is a `pipekit_ops.Operator`, so any two of them chain with `Sequential`. Each chapter has an *Under the hood* paragraph that names the operators it uses.

**What the letters mean.** [One table](#atm-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Status.** *New* means the notebook has not been written. *Rework* means that a notebook or a how-to in these docs already does part of it, and moves into the series. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#atm-build-list) says what is missing. Every number under *Where it breaks* was measured, on a small made-up version of the problem it names.

(atm-contents)=
## Contents

The name in brackets is the [system](#atm-systems) the notebook runs on.

```text
From the archive to the map (100)   ★ core path (40)   ⚒ needs new code (1)

I · The whole path (2)
└── 1 One scene, start to finish
    ├── ★ 1.1 Lake Tahoe: search, read, NDVI, tile, write a COG  [Lake Tahoe]
    └── ★ 1.2 The levels L0 to L2, and where this series stops  [Lake Tahoe]

II · A scene is an array on a grid (6)
├── 2 The carrier
│   ├── ★ 2.1 GeoArray: values, transform, CRS and band names  [Lake Tahoe]
│   ├── ★ 2.2 Pixel and world: windows, bounds, sel and isel  [Lake Tahoe]
│   ├──   2.3 Static or traced: a GeoArray under jit and vmap  [toy sensor]
│   └──   2.4 Crossings: NumPy, JAX and georeader  [toy sensor]
└── 3 Not every scene is a grid
    ├── ★ 3.1 Swaths: EMIT pixels in sensor geometry  [Cuprite]
    └──   3.2 Points: sample a scene at stations  [Valencia flood]

III · Find and fetch (15)
├── 4 Catalogues
│   ├── ★ 4.1 STAC search: collections, items and assets  [Lake Tahoe]
│   ├── ★ 4.2 GeoSlice: place, time, resolution and CRS  [Lake Tahoe]
│   ├──   4.3 Set algebra: union, intersection, coverage  [Caldor Fire]
│   ├──   4.4 Large archives: Parquet rows, H3 cells, schemas  [Caldor Fire]
│   └──   4.5 Provenance: where every pixel came from  [Lake Tahoe]
├── 5 Bytes from the cloud
│   ├── ★ 5.1 Cloud-optimised GeoTIFF: one window by byte range  [Lake Tahoe]
│   ├──   5.2 fsspec, credentials and one client pool  [Lake Tahoe]
│   ├──   5.3 HDF5 at a distance: chunks and caches  [GOES storm]
│   ├──   5.4 Staging, caches and moving files  [Lake Tahoe]
│   └──   5.5 Earth Engine as one more source  [Caldor Fire]
└── 6 Product readers
    ├── ★ 6.1 The reader contract: a product is a raster source  [toy sensor]
    ├── ★ 6.2 Sentinel-2 and Landsat on one grid  [Caldor Fire]
    ├──   6.3 EMIT: an imaging spectrometer, 285 bands  [Cuprite]
    ├──   6.4 GOES and Himawari: a full disc every ten minutes  [GOES storm]
    └──   6.5 Sentinel-1: radar amplitude in ground range (GRD)  [Valencia flood]

IV · From counts to a map (L0 to L1) (17)
├── 7 Radiometry
│   ├── ★ 7.1 Counts to radiance to reflectance  [Lake Tahoe]
│   ├── ★ 7.2 The Sun: zenith angle and Earth–Sun distance  [Lake Tahoe]
│   ├──   7.3 Thermal bands: brightness temperature  [GOES storm]
│   ├──   7.4 Response functions: one spectrum, many sensors  [Cuprite]
│   └──   7.5 Dark objects: the simplest atmospheric correction  [Lake Tahoe]
├── 8 Onto a grid
│   ├── ★ 8.1 CRS and reprojection: nearest, bilinear, cubic  [Lake Tahoe]
│   ├── ★ 8.2 Resampling: aliasing, averaging, conservative  [Caldor Fire]
│   ├──   8.3 Mosaics: seams, overlaps and priorities  [Caldor Fire]
│   ├──   8.4 Crop, pad, tile and rasterise polygons  [Lake Tahoe]
│   └──   8.5 Vectorise: from a mask to polygons  [Valencia flood]
├── 9 Sensor geometry
│   ├──   9.1 The antimeridian: scenes that cross 180°  [Hunga Tonga]
│   ├──   9.2 Bowtie: the overlapping scans of MODIS and VIIRS  [toy sensor]
│   ├──   9.3 Parallax: clouds seen from geostationary orbit  [Hunga Tonga]
│   └── ★ 9.4 SAR terrain correction: from radar geometry to a map  [Valencia flood]
└── 10 Line them up
    ├── ★ 10.1 Co-registration by phase correlation  [Caldor Fire]
    ├──   10.2 Optical flow: TV-L1 and iterative Lucas–Kanade  [Caldor Fire]
    └──   10.3 Stacks on one grid: matched dates and sensors  [Caldor Fire]

V · What to trust (12)
├── 11 Flags and clouds
│   ├── ★ 11.1 Bit fields: Landsat QA_PIXEL and MODIS state  [Caldor Fire]
│   ├── ★ 11.2 Scene classes: the Sentinel-2 SCL  [Lake Tahoe]
│   ├──   11.3 Cloud shadow, snow, water and saturation  [Lake Tahoe]
│   ├──   11.4 Learned cloud masks: s2cloudless, CloudSEN12  ⚒  [Lake Tahoe]
│   ├──   11.5 Land, ocean, country, altitude and slope masks  [Valencia flood]
│   └── ★ 11.6 Mask algebra: polarity, combine, open and close  [Lake Tahoe]
└── 12 Restore
    ├── ★ 12.1 Denoise: Gaussian, median, bilateral, NL-means  [Lake Tahoe]
    ├──   12.2 Noise across many bands: PCA and MNF  [Cuprite]
    ├──   12.3 Stripes: column destriping, moment matching  [Cuprite]
    ├── ★ 12.4 Speckle: Lee, refined Lee and Frost  [Valencia flood]
    ├──   12.5 Outliers: flag and replace  [Cuprite]
    └── ★ 12.6 Fill gaps: nearest, IDW, Laplacian, biharmonic  [Lake Tahoe]

VI · From light to variables (L1 to L2) (17)
├── 13 Spectral indices
│   ├── ★ 13.1 Normalised differences: NDVI, NDWI, MNDWI  [Lake Tahoe]
│   ├──   13.2 Soil and haze: SAVI, EVI, ARVI and kNDVI  [Caldor Fire]
│   ├── ★ 13.3 Burn severity: NBR and dNBR  [Caldor Fire]
│   ├──   13.4 Snow, cities, bare soil: NDSI, NDBI, BSI  [Lake Tahoe]
│   └──   13.5 Band math: write your own index  [Lake Tahoe]
├── 14 Spectra
│   ├──   14.1 Continuum removal: the depth of an absorption  [Cuprite]
│   ├──   14.2 Minerals: clay and iron oxide  [Cuprite]
│   ├──   14.3 Binning and smoothing hundreds of bands  [Cuprite]
│   └──   14.4 From a spectrometer to a multispectral sensor  [Cuprite]
└── 15 Shapes in the image
    ├── ★ 15.1 Edges: Canny, Harris and the structure tensor  [Lake Tahoe]
    ├──   15.2 Blobs and peaks: LoG, DoG, DoH  [Hunga Tonga]
    ├──   15.3 Lines and circles: the Hough transform  [Valencia flood]
    ├──   15.4 Texture: HOG and multiscale features  [Lake Tahoe]
    ├── ★ 15.5 Superpixels: SLIC, Felzenszwalb, Quickshift  [Caldor Fire]
    ├──   15.6 Regions: watershed, Chan–Vese, random walker  [Valencia flood]
    ├── ★ 15.7 Objects: labels, region properties, skeletons  [Valencia flood]
    └──   15.8 Score objects: mask IoU, matching, F1 and AP  [Valencia flood]

VII · Many dates (7)
├── 16 Composites
│   ├── ★ 16.1 Median and mean composites  [Lake Tahoe]
│   ├──   16.2 Max-NDVI and least-cloud composites  [Caldor Fire]
│   ├── ★ 16.3 Best available pixel: cloud, date, angle  [Caldor Fire]
│   └──   16.4 Blending matched scenes  [Caldor Fire]
└── 17 Change
    ├── ★ 17.1 One pixel through time: a stack and its gaps  [Caldor Fire]
    ├── ★ 17.2 Before and after: differences and ratios  [Caldor Fire]
    └──   17.3 Recovery: a burn scar over three years  [Caldor Fire]

VIII · Scale it up (16)
├── 18 Split, apply, combine
│   ├── ★ 18.1 Patches: geometry, sampler, window, aggregation  [Lake Tahoe]
│   ├── ★ 18.2 Overlap-add: Hann windows and invisible seams  [Lake Tahoe]
│   ├── ★ 18.3 Reach: when the patched result differs  [Lake Tahoe]
│   ├──   18.4 Global statistics, one patch at a time  [Lake Tahoe]
│   └──   18.5 Several sources at one anchor  [Caldor Fire]
├── 19 Long runs
│   ├──   19.1 Journal and resume  [Lake Tahoe]
│   ├──   19.2 Errors: skip, retry or stop  [Lake Tahoe]
│   ├──   19.3 Patch caches and asynchronous reads  [Lake Tahoe]
│   └──   19.4 Mixed CRS: one region, several UTM zones  [Caldor Fire]
└── 20 Learning on pixels
    ├── ★ 20.1 Per-pixel models: PCA, k-means, GMM  [Lake Tahoe]
    ├──   20.2 Odd pixels: isolation forest, one-class SVM, LOF  [Cuprite]
    ├──   20.3 Imputation: KNN and iterative imputers  [Lake Tahoe]
    ├── ★ 20.4 Normalisation that is fitted once  [Lake Tahoe]
    ├──   20.5 Augmentation: flips, haze, simulated clouds  [Lake Tahoe]
    ├── ★ 20.6 Patches for training, split by place  [Lake Tahoe]
    └──   20.7 A trained model as an operator  [Lake Tahoe]

IX · Write it and hand it on (4)
└── 21 Write it
    ├── ★ 21.1 A COG: tiling, overviews and compression  [Lake Tahoe]
    ├── ★ 21.2 A pipeline's hash: same settings, same result  [Lake Tahoe]
    ├──   21.3 Show it: colour maps, false colour, hillshade  [Caldor Fire]
    └── ★ 21.4 Hand over: from a GeoArray to an xarray field  [Lake Tahoe]

X · Put it to work (4)
└── 22 Capstones
    ├──   22.1 Caldor Fire: burn, severity and recovery  [Caldor Fire]
    ├──   22.2 Valencia flood: radar and optical together  [Valencia flood]
    ├──   22.3 Hunga Tonga from geostationary orbit  [Hunga Tonga]
    └──   22.4 Cuprite: minerals from an imaging spectrometer  [Cuprite]
```

(atm-systems)=
## The systems

Every example is a place you could go and look at. Each one is small enough to run in a notebook, on subsampled scenes or on made-up data with the same shape.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Lake Tahoe | a deep lake, forest, a town and snow, seen by Sentinel-2 | the running example, from search to COG |
| Caldor Fire | a forest in the Sierra Nevada that burned in 2021, seen by Sentinel-2 and Landsat | many dates, two sensors, change and recovery |
| Valencia flood | the October 2024 flood around Valencia, seen by Sentinel-1 radar and Sentinel-2 | radar, speckle, water and objects |
| Hunga Tonga | the January 2022 eruption in the South Pacific, seen from geostationary orbit by Himawari | a full disc, the antimeridian and parallax |
| Cuprite | bare minerals in the Nevada desert, seen by an imaging spectrometer | hundreds of bands, spectra and absorptions |
| GOES storm | a hurricane seen by the GOES-19 mesoscale sector | geostationary products, thermal bands and HDF |
| Toy sensor | four made-up bands on a grid and on a swath, from `geoproducts.toy_sensor` | things that you can't download in a notebook |

(atm-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector and a bold capital is a matrix. A scene is an array of shape $(D_b, N_y, N_x)$: $D_b$ bands, $N_y$ rows and $N_x$ columns. Each chapter defines what it adds before its equations.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $(i, j)$ | integers | a pixel: row $i$ and column $j$ |
| $(x, y)$ | numbers | a place in the CRS of the scene, usually in m |
| $\mathbf{A}$ | $3 \times 3$ | the affine transform from pixel to place |
| $\Delta x$, $\Delta y$ | numbers | the pixel size, in m |
| $b$ | an integer | a band, from 1 to $D_b$ |
| $\lambda$ | a number | a wavelength, in nm |
| $q$ | $(D_b, N_y, N_x)$ | digital numbers, the counts that the sensor stores |
| $L$ | $(D_b, N_y, N_x)$ | radiance, in W m⁻² sr⁻¹ µm⁻¹ |
| $\rho$ | $(D_b, N_y, N_x)$ | reflectance, the fraction of sunlight sent back, from 0 to 1 |
| $\theta_s$, $\theta_v$ | numbers | the solar and viewing zenith angles |
| $m$ | $(N_y, N_x)$ | a mask: 1 where the pixel is kept, 0 where it is not |
| $t$ | a number | the date of a scene |
| $T$ | an integer | the number of dates in a stack |
| $\sigma^0$ | $(N_y, N_x)$ | radar backscatter, as a fraction or in dB |

(atm-part-1)=
## Part I · The whole path

*How do you get from an archive to a map?*

**What it is.** One notebook goes all the way once: search a catalogue, read a window of a scene, mask the clouds, compute an index, cut the scene into tiles, and write a file somebody else can open. The other says what the levels L0 to L2 are, and where this series hands over to the next.

**The essence.** See the whole road once before you study the stones.

**Objectives.** By the end of the part you can:

- run a search-to-COG pipeline and name each operator in it;
- say what level a product is, and what happened to it on the way.

(atm-ch1)=
### 1 · One scene, start to finish

**ELI5.** You want to know how green the forest around Lake Tahoe was last July. Somewhere there is a photo from space that shows it, but it is one of millions, it is huge, and it is not even a photo yet: it is a grid of numbers that the camera wrote down. You have to find the right one, cut out your corner, throw away the cloudy bits, and turn the numbers into greenness. Then you save it so that a friend can open it.

**What it is.** The first notebook does the whole job in one sitting, with the simplest tool at every step. It searches a STAC catalogue for Sentinel-2 over the south shore, picks the clearest date, reads one window from a cloud-optimised GeoTIFF, masks the clouds with the scene classes, computes NDVI, cuts the result into tiles and writes it as a COG. Every step comes back later with a chapter of its own. The second notebook is about levels. L0 is what the satellite sent down, L1 is calibrated light on the sensor's grid or a map grid, and L2 is a variable retrieved from that light, such as surface reflectance or a mask. This series stops at L2, and the next series picks up the field at L3.

**The essence.** A satellite picture is a long chain of choices, and the file only remembers the last one.

**Objectives.** By the end of the chapter you can:

- build a search, read, mask, index and write pipeline with `Sequential`;
- name the level of a product and what was done to reach it;
- read the scale and offset of a product before you compute with it.

**Symbols.** $\rho_\text{red}$ and $\rho_\text{nir}$ are the red and near-infrared reflectances, and $q$ is the stored count.

**Key equations**

- Greenness: $\text{NDVI} = \frac{\rho_\text{nir} - \rho_\text{red}}{\rho_\text{nir} + \rho_\text{red}}$
- From count to reflectance in Sentinel-2 L2A since 2022: $\rho = (q - 1000) / 10000$

**Under the hood.** `geocatalog.sources.STACSource` searches and `GeoSlice` says what you want. `geoops.io.ReadWindow` reads the bytes, `geoops.qa.S2SCL` builds the mask, `geoops.indices.NDVI` computes the index, `geoops.geom.Tile` cuts it and `geoops.io.WriteCOG` writes it.

**Read more.** [The concepts of the operators](../operators/concepts.md) and [how the packages interlock](../geostack.md).

**Where it breaks.** Since 2022, Sentinel-2 L2A has stored reflectance with an offset of 1,000 added to every count. Forget to remove it, and a forest with an NDVI of 0.75 reads 0.50, sparse grass drops from 0.43 to 0.25, and dark water from 0.33 to 0.10. Nothing crashes, and every map is wrong.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 1.1 ★ | Lake Tahoe: search, read, NDVI, tile, write a COG | Lake Tahoe | search, read, mask, index, tile, write; one pipeline from end to end | rework, [operators on Lake Tahoe](../operators/notebooks/operators_lake_tahoe.ipynb), [geocloud tour](../cloud/notebooks/geocloud_tour.ipynb) |
| 1.2 ★ | The levels L0 to L2, and where this series stops | Lake Tahoe | counts, radiances, reflectances, retrieved variables; the hand-over at L3 | new |

(atm-part-2)=
## Part II · A scene is an array on a grid

*What does a pixel know about where it is?*

**What it is.** A raster is a block of numbers plus one small matrix that says where each number sits on the Earth. This part builds the `GeoArray` from those two things, then shows the scenes that don't fit on a grid at all: swaths, in which every pixel has its own position, and points.

**The essence.** The numbers are cheap; the six numbers of the transform are what make them a map.

**Objectives.** By the end of the part you can:

- go from a pixel to a place and back, and say which corner you mean;
- keep a scene's metadata intact through NumPy, JAX and georeader;
- tell a grid from a swath, and choose a carrier for each.

(atm-ch2)=
### 2 · The carrier

**ELI5.** A photo of a field is just colours until someone writes on the back where it was taken, which way is north, and how big each square of the photo is. Lose that note and the photo is still pretty, but you can't put it on a map. This chapter is about the note on the back, and about not losing it when you pass the photo around.

**What it is.** The first notebook builds a `GeoArray`: an array of shape bands by rows by columns, an affine transform, a coordinate reference system, band names and attributes. The second walks between pixels and places: a window in pixels, bounds in metres, `sel` by place and `isel` by index, and the half-pixel question of whether a coordinate means the corner of a pixel or its centre. The third puts a `GeoArray` under `jit` and `vmap`, where the values are traced and the metadata must stay static. The fourth crosses to NumPy, JAX and georeader and back, and checks what survives each crossing.

**The essence.** Metadata that travels with the array can't be forgotten.

**Objectives.** By the end of the chapter you can:

- build a `GeoArray` from an array and a transform;
- turn a pixel into a place and a place into a pixel, at the corner or at the centre;
- run a function over a stack of scenes under `jit` without retracing it for every scene.

**Symbols.** $x_0$ and $y_0$ are the coordinates of the upper-left corner of the scene, in m. The pixel height $\Delta y$ is negative when rows run southwards.

**Key equations**

- Pixel to place, at the corner: $\begin{pmatrix} x \\ y \end{pmatrix} = \begin{pmatrix} \Delta x & 0 \\ 0 & \Delta y \end{pmatrix} \begin{pmatrix} j \\ i \end{pmatrix} + \begin{pmatrix} x_0 \\ y_0 \end{pmatrix}$
- At the centre: replace $(j, i)$ by $(j + \frac{1}{2}, i + \frac{1}{2})$
- Place to pixel: $j = \lfloor (x - x_0) / \Delta x \rfloor$ and $i = \lfloor (y - y_0) / \Delta y \rfloor$

**Under the hood.** `geoarray.GeoArray` is the carrier, with `sel`, `isel`, `crop`, `pad`, `pixel_coords` and `to_pixel`. `geoarray.interop.georeader` crosses to georeader, and the [when-to-jit how-to](../array/how-to/when-to-jit.md) says which fields are static.

**Read more.** [The concepts of geoarray](../array/concepts.md).

**Where it breaks.** Mix up the corner and the centre of a pixel, and every place moves by half a pixel. For a lake on 10 m pixels, that flips 0.4% of all the pixels between water and land, but a quarter of the pixels on the shore. On 30 m pixels it flips 27% of the shore, so the error lives exactly where the interesting pixels are.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 2.1 ★ | GeoArray: values, transform, CRS and band names | Lake Tahoe | dims, affine transform, CRS, band labels, attributes | new |
| 2.2 ★ | Pixel and world: windows, bounds, sel and isel | Lake Tahoe | pixel corners and centres, half-pixel offsets, windows, bounds | new |
| 2.3 | Static or traced: a GeoArray under jit and vmap | toy sensor | static metadata, traced values, stacking scenes for vmap | new, from [when to jit](../array/how-to/when-to-jit.md) |
| 2.4 | Crossings: NumPy, JAX and georeader | toy sensor | from_georeader, to_georeader, NumPy and JAX backends | new |

(atm-ch3)=
### 3 · Not every scene is a grid

**ELI5.** Imagine painting a wall with a roller while you walk along it. The stripes you leave are not squares on a neat grid: they bend, they overlap, and they get wider where you lean. Many satellites paint the Earth the same way, so each of their pixels has its own place and its own size. Some data are not even stripes, just a few weather stations dotted on a map.

**What it is.** The first notebook reads an imaging spectrometer in its own geometry, as a `GeoSwath`: every pixel has its own latitude and longitude, and the grid comes later, if at all. It shows which reductions keep a swath a swath, and why the footprint of a pixel grows towards the edge of the scan. The second samples a scene at a set of stations, as `GeoPoints`, compares nearest and bilinear sampling, and goes back from points to a raster.

**The essence.** Gridding is a choice with a cost, so make it late and on purpose.

**Objectives.** By the end of the chapter you can:

- read a swath without gridding it;
- say how big a pixel is at the edge of a scan;
- sample a raster at points, and say how far the answer moves with the method.

**Symbols.** $h$ is the height of the satellite, in km, $R$ is the radius of the Earth, and $\theta$ is the scan angle. $\theta_v$ is the viewing zenith angle at the ground, which is larger than $\theta$ because the Earth curves away.

**Key equations**

- Viewing zenith at the ground: $\sin \theta_v = \frac{R + h}{R} \sin \theta$
- Growth of the pixel across the scan, roughly: $\frac{s(\theta)}{h \cos \theta_v}$, where $s(\theta)$ is the slant range
- Bilinear sampling: $f(x, y) = \sum_{k = 1}^{4} w_k f_k$, with weights $w_k$ from the distances to the four nearest centres

**Under the hood.** `geoarray.GeoSwath` and `GeoPoints` are the carriers, and `geoproducts.emit.read_l1b` reads EMIT in sensor geometry. `geoops.geom.coregister.RasterToPoints`, `PointsToRaster` and `SwathToGrid` cross between them.

**Read more.** [The concepts of geoarray](../array/concepts.md).

**Where it breaks.** From 705 km up, a scanner that looks 55° to the side sees the ground at 66°. There, a pixel that is 1 km wide below the satellite is 2.0 km along the track and 4.8 km across it, almost ten times the area. Grid the swath with one pixel size, and the edge of the scan looks as sharp as the middle when it is not.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 3.1 ★ | Swaths: EMIT pixels in sensor geometry | Cuprite | GeoSwath, per-pixel latitude and longitude, footprints, reductions | rework, [swaths](../array/notebooks/swath_averaging_kernels.ipynb) |
| 3.2 | Points: sample a scene at stations | Valencia flood | GeoPoints, nearest against bilinear, a raster to points and back | new |

(atm-part-3)=
## Part III · Find and fetch

*Where is the scene, and how do you read only what you need?*

**What it is.** Archives hold millions of scenes in objects of hundreds of megabytes. This part finds the few that matter, reads only the bytes that cover your area, and opens each sensor's own format the same way.

**The essence.** The fastest byte is the one you never read.

**Objectives.** By the end of the part you can:

- turn a place, a time and a resolution into a list of scenes;
- read a window of a remote file without downloading it;
- read Sentinel-2, Landsat, EMIT, GOES, Himawari and Sentinel-1 through one contract.

(atm-ch4)=
### 4 · Catalogues

**ELI5.** A library has millions of books, and you want the one with a photo of your street last summer. The card catalogue tells you which shelf, which book and which page, without you opening a single book. A satellite catalogue does the same: it lists every scene with where it is, when it was taken and how cloudy it was, so you ask the list first and fetch later.

**What it is.** The first notebook searches a STAC API for collections, items and assets, and turns the search into a catalogue. The second asks the catalogue with one object, a `GeoSlice`: a place, a time, a resolution and a CRS, and picks the clearest date that covers the whole area. The third does set algebra on footprints: which scenes cover the area together, where they overlap, and what is left uncovered. The fourth stores an archive of hundreds of thousands of rows in GeoParquet and queries it with DuckDB and spatial cells. The fifth goes backwards, from a pixel of the result to the file and the query it came from.

**The essence.** Ask the list, not the archive.

**Objectives.** By the end of the chapter you can:

- search a STAC API and keep the result as a catalogue;
- query by place, time and cloud, and choose a date;
- say which files a pixel of the result came from.

**Symbols.** $F_k$ is the footprint of scene $k$, a polygon, and $\Omega$ is the area you want. $c_k$ is the cloud cover of scene $k$ as the archive reports it, for the whole scene.

**Key equations**

- The scenes that touch the area: $\{ k : F_k \cap \Omega \neq \emptyset \}$
- Coverage of the area by a set $S$ of scenes: $\left| \Omega \cap \bigcup_{k \in S} F_k \right| / |\Omega|$

**Under the hood.** `geocatalog.sources.STACSource`, `CMRSource` and `GEESource` search, `GeoCatalog` and `GeoSlice` hold the result, and `geocatalog.union` and `intersect` combine footprints. `DuckDBGeoCatalog` and `to_geoparquet` hold large archives, and `QueryRecord` keeps the provenance.

**Read more.** [The concepts of geocatalog](../catalog/concepts.md) and [query, match-up and patch](../catalog/design/query-matchup.md).

**Where it breaks.** The cloud cover in a catalogue is one number for a scene of 110 by 110 km. In a scene with 5% cloud, cut into areas of 5 by 5 km, 90% of the areas are perfectly clear, but one in twenty is more than half cloud, and some are covered completely. Filter on the scene's number, and you will still open cloudy pictures of your street.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 4.1 ★ | STAC search: collections, items and assets | Lake Tahoe | STAC API, items, assets, cloud cover, a search as a catalog | rework, [end to end](../catalog/notebooks/end_to_end_lake_tahoe.ipynb); from [ingest from STAC](../catalog/how-to/stac-ingestion.md) |
| 4.2 ★ | GeoSlice: place, time, resolution and CRS | Lake Tahoe | one request object, query, the clearest date over an area | rework, [end to end](../catalog/notebooks/end_to_end_lake_tahoe.ipynb); from [catalog quickstart](../catalog/quickstart.md) |
| 4.3 | Set algebra: union, intersection, coverage | Caldor Fire | footprints, union, intersection, what covers the whole area | new |
| 4.4 | Large archives: Parquet rows, H3 cells, schemas | Caldor Fire | GeoParquet, DuckDB, spatial cells, schema versions | new, from [index large archives](../catalog/how-to/large-archives.md) |
| 4.5 | Provenance: where every pixel came from | Lake Tahoe | query records, bundles, from a pixel back to its file | new |

(atm-ch5)=
### 5 · Bytes from the cloud

**ELI5.** You want one recipe from a huge cookbook that sits in another city. You could have the whole book posted to you, or you could phone and ask for page 212. Files in the cloud can be read the second way, if they are laid out so that every page has a known address.

**What it is.** The first notebook reads one window of a cloud-optimised GeoTIFF with range requests: internal tiles, overviews, and only the bytes that cover the window. The second sets up object stores once: fsspec, registered credentials, signed URLs and one pool of clients that every reader shares. The third reads HDF5 and NetCDF over HTTP, chunk by chunk, with their scale factors and fill values. The fourth stages files locally, caches them under stable keys, and moves them between stores. The fifth treats Earth Engine as one more source behind the same `GeoSlice`.

**The essence.** A file in the cloud is fast when its layout matches the way you read it.

**Objectives.** By the end of the chapter you can:

- read a window of a COG without downloading the file;
- say how many bytes a read will cost before you make it;
- read packed HDF and NetCDF variables with the right scale and fill.

**Symbols.** $t$ is the side of an internal tile, in pixels, and $w$ is the side of the window you read. $p_\text{packed}$ is a value as stored, with its scale $a$ and offset $c$.

**Key equations**

- Tiles touched by a window at a random offset, per axis: on average $1 + (w - 1)/t$
- Bytes read against bytes needed: about $\left( \frac{t + w - 1}{w} \right)^2$
- Unpacking a variable: $p = a p_\text{packed} + c$, except where $p_\text{packed}$ equals the fill value

**Under the hood.** `geocloud.cog` reads windows with `read_from_window`, `read_from_bounds` and `AsyncCogReader`, `geocloud.files` moves files, and `geocloud.credentials.set_credentials` registers access once. `geocloud.hdf.read_hdf` and `read_netcdf` read packed variables, `geocatalog.staging.stage` and `geocloud.cache.localize` stage them, and `geoops.io.LoadFromEE` reads from Earth Engine.

**Read more.** [The concepts of geocloud](../cloud/concepts.md).

**Where it breaks.** A window of 512 by 512 pixels in a COG with 512-pixel tiles touches four tiles on average, so it reads four times what it needs. With 1,024-pixel tiles it reads almost nine times, and with 256-pixel tiles 2.2 times. A plain GeoTIFF stored in strips is worse: the same window in a 10,980-pixel-wide Sentinel-2 band reads every column of 512 rows, 21 times more than it needs.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 5.1 ★ | Cloud-optimised GeoTIFF: one window by byte range | Lake Tahoe | internal tiles, overviews, range requests, read only what you need | rework, [geocloud tour](../cloud/notebooks/geocloud_tour.ipynb); from [read COGs](../cloud/how-to/read-cogs.md) |
| 5.2 | fsspec, credentials and one client pool | Lake Tahoe | object stores, registered credentials, signed URLs, a shared pool | new, from [fsspec](../cloud/how-to/fsspec.md), [credentials](../cloud/how-to/credentials.md) |
| 5.3 | HDF5 at a distance: chunks and caches | GOES storm | HDF5 and NetCDF chunks, scale and offset, read a variable over HTTP | new, from [read HDF and NetCDF](../cloud/how-to/hdf.md), [HDF and NetCDF operators](../operators/io.md) |
| 5.4 | Staging, caches and moving files | Lake Tahoe | stage, localise, cache keys, copy and sync | new, from [stage remote files](../catalog/how-to/staging.md), [cache remote files](../cloud/how-to/cache.md), [move files](../cloud/how-to/move-files.md) |
| 5.5 | Earth Engine as one more source | Caldor Fire | a GEE source, the same GeoSlice, an export as a GeoArray | new |

(atm-ch6)=
### 6 · Product readers

**ELI5.** Every camera maker writes its photos a little differently: one puts the date in the name, one in a hidden note, one counts the colours backwards. A good translator reads each of them and hands you the same thing every time: a picture, where it is, and what each colour means. That translator is a product reader.

**What it is.** The first notebook states the contract: a product is a raster source that reads a window, calibrates on the way, and returns a `GeoArray` with its metadata. It uses the toy sensor, so that every part of the contract can be seen. The second puts Sentinel-2 at 10 and 20 m and Landsat at 30 m on one grid, across MGRS and WRS tiles. The third reads EMIT, an imaging spectrometer with 285 bands, its wavelengths, its bad bands and its angles. The fourth reads GOES and Himawari, which see a full disc every ten minutes on a fixed grid. The fifth reads Sentinel-1 GRD, radar amplitude in radar geometry with its columns already in ground range on the ellipsoid, and calibrates it to backscatter.

**The essence.** Learn each format once, inside a reader, and never again in a notebook.

**Objectives.** By the end of the chapter you can:

- read any of six sensors into the same carrier;
- put two sensors on one grid;
- write a reader for a new product.

**Symbols.** $\sigma^0$ is the radar backscatter, $q$ the stored amplitude, and $A$ the calibration constant from the product's tables.

**Key equations**

- Landsat Collection 2 surface reflectance: $\rho = 2.75 \times 10^{-5} q - 0.2$
- Sentinel-1 backscatter: $\sigma^0 = q^2 / A^2$, and in decibels $10 \log_{10} \sigma^0$

**Under the hood.** `geoproducts.ProductReader` is the contract, and `geoproducts.toy_sensor.Reader` is the smallest example. `geoproducts.emit.read_l1b`, `geoproducts.goes.Reader`, `geoproducts.himawari.Reader` and `geoproducts.sentinel1.read_grd` read real sensors, and `geoops.io.ReadReprojectLike` puts two of them on one grid.

**Read more.** [The concepts of geoproducts](../products/concepts.md) and [add a product reader](../products/product-readers.md).

**Where it breaks.** Sentinel-2 tiles are 109.8 km wide but sit 100 km apart, so neighbours overlap. 17% of every tile is also in another tile. Add up a statistic over a block of three by three tiles, one tile at a time, and the area you have counted is 13% larger than the area you have.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 6.1 ★ | The reader contract: a product is a raster source | toy sensor | ProductReader, read a window, calibration on read, metadata | new, from [add a product reader](../products/product-readers.md) |
| 6.2 ★ | Sentinel-2 and Landsat on one grid | Caldor Fire | 10, 20 and 30 m, MGRS and WRS tiles, read and reproject like | new |
| 6.3 | EMIT: an imaging spectrometer, 285 bands | Cuprite | L1B radiance, wavelengths, bad bands, observation angles | new, from [EMIT L1B](../products/emit.md) |
| 6.4 | GOES and Himawari: a full disc every ten minutes | GOES storm | fixed grid, L1b and L2, recipes, segments | rework, [GOES mesoscale](../products/notebooks/goes_mesoscale.ipynb), [Himawari over Japan](../products/notebooks/himawari_japan.ipynb) |
| 6.5 | Sentinel-1: radar amplitude in ground range (GRD) | Valencia flood | GRD, calibration to sigma nought, polarisations, radar geometry | new, from [Sentinel-1 GRD](../products/sentinel1.md) |

(atm-part-4)=
## Part IV · From counts to a map (L0 to L1)

*What did the sensor really see, and where?*

**What it is.** A sensor counts photons on its own grid, at its own angle, through the atmosphere. This part turns counts into radiance and reflectance, moves every pixel onto a map grid, corrects the geometry that the orbit and the terrain add, and lines up scenes taken on different days.

| Step | What it fixes | What it can't fix |
| --- | --- | --- |
| Radiometry | counts that are not yet light | the atmosphere, beyond the simplest case |
| Reprojection | a grid that is not yours | detail smaller than the new pixel |
| Sensor geometry | pixels in the wrong place because of the view | places the sensor never saw |
| Co-registration | dates that don't line up | changes in the ground itself |

**The essence.** A pixel is a measurement of a place, so get the measurement and the place right before anything else.

**Objectives.** By the end of the part you can:

- turn counts into top-of-atmosphere reflectance;
- reproject a scene without inventing or losing detail;
- correct the antimeridian, the bowtie, parallax and terrain;
- line up two dates to a fraction of a pixel.

(atm-ch7)=
### 7 · Radiometry

**ELI5.** A camera in a dark room and the same camera on a sunny beach will write very different numbers for the same white wall. To know that the wall is white, you need to know how much light fell on it and how the camera turns light into numbers. Radiometry does exactly that: it removes the camera and the Sun, and leaves the wall.

**What it is.** The first notebook turns counts into radiance with a gain and an offset, and radiance into top-of-atmosphere reflectance. The second adds the Sun: its zenith angle, worked out from the time and the place, and the distance between the Earth and the Sun, which changes through the year. The third inverts Planck's law to turn thermal radiance into a brightness temperature, and reads the cold tops of storm clouds. The fourth convolves one spectrum with the response functions of several sensors, so that "the red band" means something exact. The fifth subtracts the darkest pixel as the simplest atmospheric correction, and says what that cannot fix.

**The essence.** Reflectance is the light that comes back divided by the light that came in.

**Objectives.** By the end of the chapter you can:

- turn counts into radiance, reflectance and brightness temperature;
- work out the solar zenith angle and the Earth–Sun distance for any scene;
- simulate one sensor's band from another sensor's spectrum.

**Symbols.** $g_b$ and $o_b$ are the gain and offset of band $b$, $E_b$ is the solar irradiance in that band, in W m⁻² µm⁻¹, and $d$ is the Earth–Sun distance, in astronomical units. $S_b(\lambda)$ is the spectral response of band $b$, $T_B$ is the brightness temperature, in K, and $c_1$ and $c_2$ are the radiation constants.

**Key equations**

- Count to radiance: $L_b = g_b q_b + o_b$
- Radiance to reflectance: $\rho_b = \frac{\pi L_b d^2}{E_b \cos \theta_s}$
- Brightness temperature: $T_B = \frac{c_2}{\lambda \ln \left( 1 + \frac{c_1}{\lambda^5 L} \right)}$
- One band from a spectrum: $L_b = \frac{\int S_b(\lambda) L(\lambda) \mathrm{d}\lambda}{\int S_b(\lambda) \mathrm{d}\lambda}$
- Dark-object subtraction: $\rho_b \leftarrow \rho_b - \min_{i, j} \rho_b(i, j)$

**Under the hood.** `geoops.radiometry` holds `DNToRadiance`, `RadianceToReflectance`, `DNToReflectance`, `ComputeSZA`, `EarthSunDistanceCorrection`, `BTFromRadiance`, `ApplySRF` and `DOS1`.

**Read more.** [The concepts of the operators](../operators/concepts.md).

**Where it breaks.** Forget the cosine of the solar zenith angle, and reflectance comes out 13% too low at 30°, half the truth at 60°, and a third of it at 70°, which is a winter morning at high latitude. Forget the Earth–Sun distance, and a January scene and a July scene of the same field differ by 7% for no reason on the ground.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 7.1 ★ | Counts to radiance to reflectance | Lake Tahoe | gain and offset, radiance, top-of-atmosphere reflectance | new |
| 7.2 ★ | The Sun: zenith angle and Earth–Sun distance | Lake Tahoe | solar zenith, cosine law, Earth–Sun distance through the year | new |
| 7.3 | Thermal bands: brightness temperature | GOES storm | Planck's law inverted, brightness temperature, cloud tops | new |
| 7.4 | Response functions: one spectrum, many sensors | Cuprite | spectral response, band-equivalent reflectance, sensor to sensor | new |
| 7.5 | Dark objects: the simplest atmospheric correction | Lake Tahoe | path radiance, dark-object subtraction, what it cannot fix | new |

(atm-ch8)=
### 8 · Onto a grid

**ELI5.** You have a jigsaw drawn on a curved surface, and you need to copy it onto squared paper with bigger squares. Each big square has to get one colour, and you have to decide which: the colour at its middle, or a mix of everything inside it. If you only look at the middle, you can be fooled by a tiny dot that happens to sit there.

**What it is.** The first notebook reprojects a scene from one CRS to another with nearest, bilinear and cubic kernels, and says why classes must use nearest. The second downsamples, and shows aliasing: a pattern finer than the new pixel that comes back as a pattern that isn't there. It compares block averages and area-weighted means. The third mosaics overlapping scenes with priority rules and feathered seams. The fourth crops to bounds, pads, cuts tiles, and burns polygons onto a grid. The fifth goes the other way, from a mask to polygons, and measures their areas in a CRS that keeps areas.

**The essence.** Each new pixel should average what it covers, unless it holds a class.

**Objectives.** By the end of the chapter you can:

- reproject a scene and choose the kernel for each band;
- downsample without aliasing;
- mosaic scenes and turn masks into polygons and back.

**Symbols.** $k$ is the downsampling factor, $f$ is the fine field, $F$ is the coarse field, and $P_I$ is the set of fine pixels inside coarse pixel $I$.

**Key equations**

- Nearest: $F_I = f(\text{centre of } I)$
- Block average: $F_I = \frac{1}{k^2} \sum_{(i, j) \in P_I} f_{ij}$
- Area-weighted, for grids that don't nest: $F_I = \frac{\sum_{j} a_{Ij} f_j}{\sum_{j} a_{Ij}}$, where $a_{Ij}$ is the area that fine pixel $j$ shares with coarse pixel $I$
- White noise of standard deviation $\sigma$ after a block average: $\sigma / k$

**Under the hood.** `geoops.geom` holds `Reproject`, `ReprojectLike`, `Resample`, `ResampleLike`, `Resize`, `Mosaic`, `CropTo`, `CropToBounds`, `PadTo`, `Tile`, `Rasterize`, `RasterizeLike` and `Vectorize`.

**Read more.** [Tile, operate, stitch](../operators/patch_ops.md).

**Where it breaks.** Take a 10 m scene with noise and bring it to 60 m. Nearest keeps all the noise, and the block average divides it by six: the nearest scene is six times noisier for no gain. Worse, a field ploughed in rows 50 m apart, sampled by nearest at 60 m, comes back as stripes 300 m apart that are not on the ground.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 8.1 ★ | CRS and reprojection: nearest, bilinear, cubic | Lake Tahoe | projections, UTM, reprojection, kernels, categorical data | new |
| 8.2 ★ | Resampling: aliasing, averaging, conservative | Caldor Fire | downsampling, aliasing, block averages, area-weighted means | new |
| 8.3 | Mosaics: seams, overlaps and priorities | Caldor Fire | overlaps, priority rules, feathering, seams | new |
| 8.4 | Crop, pad, tile and rasterise polygons | Lake Tahoe | crop to bounds, pad, tiles, polygons burned onto a grid | new, from [tile, operate, stitch](../operators/patch_ops.md) |
| 8.5 | Vectorise: from a mask to polygons | Valencia flood | polygons from a mask, simplification, areas in the right CRS | new |

(atm-ch9)=
### 9 · Sensor geometry

**ELI5.** Look at a tall tree from straight below and its top is right above its root. Walk away and look again, and the top seems to lean away from you, over someone else's garden. Satellites look at the Earth from the side much of the time, so tall things, steep hills and the edges of their view all land in the wrong place unless you put them back.

**What it is.** The first notebook takes a scene that crosses 180° of longitude, near Tonga, and splits its footprint so that it doesn't wrap around the world. The second corrects the bowtie of scanning radiometers, whose scans overlap more and more towards the edge. The third corrects the parallax of clouds seen from geostationary orbit, which appear displaced away from the satellite by an amount that grows with their height. The fourth takes Sentinel-1 GRD, whose columns are in ground range on the ellipsoid and ignore the hills, onto a map grid with a digital elevation model, and maps where the terrain squeezes, folds or hides the ground.

**The essence.** Where a pixel lands depends on the height of what it saw and the angle it was seen from.

**Objectives.** By the end of the chapter you can:

- handle scenes that cross the antimeridian;
- remove the duplicate rows of a bowtie;
- move clouds back over the ground they really cover;
- terrain-correct a radar scene and mark layover and shadow.

**Symbols.** $z$ is the height of a cloud top, in km, $\theta_i$ is the radar's incidence angle, and $\alpha$ is the slope of the ground towards the radar.

**Key equations**

- Parallax, on flat ground: the cloud appears $z \tan \theta_v$ away from where it is
- Ground squeezed by a slope that faces the radar: $\frac{\sin (\theta_i - \alpha)}{\sin \theta_i}$, with layover when $\alpha > \theta_i$
- Radar shadow, on a slope facing away: when $\alpha > 90° - \theta_i$

**Under the hood.** `geoops.geom` holds `AntimeridianSplit`, `BowtieCorrection`, `GeostationaryParallaxCorrect` and `TerrainCorrect`. `geoproducts.goes.presets.PARALLAX` and `geoproducts.himawari.presets.PARALLAX` hold each sensor's parallax settings.

**Read more.** [SAR terrain correction](../operators/how-to/sar-terrain-correction.md).

**Where it breaks.** Seen by Himawari from 140.7° E, a cloud top 15 km up over Tonga, at a viewing angle of 55°, appears 21 km from where it is. A cloud 10 km up at 50° N and 30° east of the satellite appears 21 km away too. On the radar side, a slope of 30° facing a radar that looks at 39° squeezes the ground to a quarter of its width, and a slope steeper than 39° lays the hilltop over its own foot.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 9.1 | The antimeridian: scenes that cross 180° | Hunga Tonga | longitudes that wrap, split footprints, a scene across 180° | new |
| 9.2 | Bowtie: the overlapping scans of MODIS and VIIRS | toy sensor | scan geometry, growing pixels, duplicate rows, bowtie correction | new |
| 9.3 | Parallax: clouds seen from geostationary orbit | Hunga Tonga | viewing angle, cloud-top height, shifted clouds | rework, [GOES mesoscale](../products/notebooks/goes_mesoscale.ipynb) |
| 9.4 ★ | SAR terrain correction: from radar geometry to a map | Valencia flood | range-Doppler, DEM, foreshortening, layover, shadow | new, from [SAR terrain correction](../operators/how-to/sar-terrain-correction.md) |

(atm-ch10)=
### 10 · Line them up

**ELI5.** Take two photos of the same table from almost the same spot, and lay one over the other. If the second one is a tiny bit off, every edge looks doubled, and it seems as if every cup has moved. Before you look for what changed, you have to slide the photos until they match.

**What it is.** The first notebook finds a global shift between two scenes by phase correlation, to a fraction of a pixel. The second finds shifts that change across the scene, with TV-L1 and iterative Lucas–Kanade optical flow, and warps one scene onto the other. The third builds a stack of many dates and sensors on one grid, with matched patches.

**The essence.** Every change you measure includes every shift you didn't remove.

**Objectives.** By the end of the chapter you can:

- measure and remove a shift between two scenes;
- measure a shift that varies across a scene;
- build a stack of dates on one grid.

**Symbols.** $\hat{f}$ and $\hat{g}$ are the Fourier transforms of two scenes, $(\delta x, \delta y)$ is the shift between them, and $\mathbf{u}(x, y)$ is a field of shifts.

**Key equations**

- Cross-power spectrum: $R = \frac{\hat{f} \overline{\hat{g}}}{|\hat{f} \overline{\hat{g}}|}$, whose inverse transform peaks at $(\delta x, \delta y)$
- Optical flow: minimise $\int |g(\mathbf{x} + \mathbf{u}) - f(\mathbf{x})| + \lambda |\nabla \mathbf{u}| \mathrm{d}\mathbf{x}$

**Under the hood.** `geoops.geom.PhaseAlign`, `OpticalFlowTVL1` and `OpticalFlowILK`, and `geoops.compositing.StackMatched` for the stack.

**Read more.** [The concepts of the operators](../operators/concepts.md).

**Where it breaks.** Shift a textured scene by half a pixel and subtract it from itself. When the texture is two pixels across, the false change is 17% of the scene's own variation, and at one pixel across it is 34%. A shift of a fifth of a pixel still leaves 7% and 14%, enough to paint false change over every field edge.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 10.1 ★ | Co-registration by phase correlation | Caldor Fire | cross-power spectrum, sub-pixel peaks, global shifts | new |
| 10.2 | Optical flow: TV-L1 and iterative Lucas–Kanade | Caldor Fire | local shifts, regularised flow, warping | new |
| 10.3 | Stacks on one grid: matched dates and sensors | Caldor Fire | matched patches, stacks, one grid for many dates | new |

(atm-part-5)=
## Part V · What to trust

*Which pixels should you believe?*

**What it is.** Not every pixel is ground: some are cloud, shadow, snow or saturated, and some carry noise, stripes or speckle. This part decodes the flags that products ship, makes masks of your own and combines them, and repairs the pixels that are worth repairing.

**The essence.** A mask is a decision, so write down which value means keep.

**Objectives.** By the end of the part you can:

- decode quality bits and scene classes into masks;
- combine, grow and clean masks;
- denoise, destripe, despeckle and fill gaps, and say what each method costs.

(atm-ch11)=
### 11 · Flags and clouds

**ELI5.** A teacher marks your homework with little codes: a tick, a question mark, a red circle. Before you can tell which answers were wrong, you need to know what each mark means, and some marks are squeezed together into one tiny box. Satellite products come with the same kind of marks for each pixel: cloudy, shadow, snow, water, too bright.

**What it is.** The first notebook decodes bit fields: Landsat's QA_PIXEL and the MODIS state flags, where each bit or pair of bits means something else. The second reads Sentinel-2's scene classification, the SCL, and groups its classes into cloud, invalid, land and water. The third masks cloud shadow, snow, water and saturated pixels. The fourth uses learned cloud masks, which give a probability for every pixel instead of a class. The fifth builds masks from outside the scene: land and ocean, countries, altitude and slope from a DEM. The sixth is mask algebra: which value means bad, how to combine masks, and how to grow, shrink, open and close them.

**The essence.** The flags in a product are somebody else's decision, so read them before you trust them.

**Objectives.** By the end of the chapter you can:

- decode any bit field into masks;
- build a cloud, shadow and snow mask for Sentinel-2 and Landsat;
- combine masks without inverting one by mistake, and clean them with morphology.

**Symbols.** $Q$ is a quality word, an integer, $k$ is a bit position, and $n$ is the width of a field in bits. $h_c$ is the height of a cloud, in km.

**Key equations**

- One field from a quality word: $\left\lfloor Q / 2^k \right\rfloor \bmod 2^n$
- Combining keep-masks: $m = m_1 m_2$; combining bad-masks: $b = \max(b_1, b_2)$
- Where the shadow falls: $h_c \tan \theta_s$ away from the cloud, opposite the Sun

**Under the hood.** `geoops.qa` holds `DecodeBitmask`, `LandsatQA_PIXEL`, `MODISStateQA`, `S2SCL`, `S2QA60`, `MaskClouds`, `MaskCloudShadow`, `MaskSnow`, `MaskWater` and `MaskSaturated`. `geoops.mask` holds `LandMask`, `OceanMask`, `CountryMask`, `AltitudeMask`, `SlopeMask`, `CombineMasks`, `InvertMask`, `DilateMask`, `ErodeMask`, `OpenMask` and `CloseMask`. `S2Cloudless`, `CloudSEN12` and `OmniCloudMask` have names but no model behind them yet.

**Read more.** [The concepts of the operators](../operators/concepts.md).

**Where it breaks.** Shadows are not next to their clouds. A cloud 1 km up with the Sun at 30° from the zenith throws its shadow 0.6 km away, and one 2 km up at 50° throws it 2.4 km away. In a low winter Sun of 70°, a cloud 3 km up throws it 8 km away, so growing the cloud mask by a few pixels never reaches it.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 11.1 ★ | Bit fields: Landsat QA_PIXEL and MODIS state | Caldor Fire | bits, confidence pairs, decoding, cloud and shadow flags | new |
| 11.2 ★ | Scene classes: the Sentinel-2 SCL | Lake Tahoe | scene classification, cloud classes, invalid classes | rework, [operators on Lake Tahoe](../operators/notebooks/operators_lake_tahoe.ipynb) |
| 11.3 | Cloud shadow, snow, water and saturation | Lake Tahoe | shadow geometry, snow, water, saturated pixels | new |
| 11.4 | Learned cloud masks: s2cloudless, CloudSEN12 | Lake Tahoe | a trained model as a mask, its probability, its threshold | new ⚒ |
| 11.5 | Land, ocean, country, altitude and slope masks | Valencia flood | vector masks, DEM masks, slope from a DEM | new |
| 11.6 ★ | Mask algebra: polarity, combine, open and close | Lake Tahoe | which value means bad, combine, dilate, erode, open, close | new |

(atm-ch12)=
### 12 · Restore

**ELI5.** An old photo has dust on it, scratches across it, and a corner torn off. You can blur the dust away, but blur too much and the faces go too. You can paint the torn corner by guessing from the edges, and the bigger the hole, the worse the guess.

**What it is.** The first notebook denoises with Gaussian, median, bilateral and non-local-means filters, and shows what each one keeps and what it smooths away. The second removes noise across hundreds of bands with principal components and minimum noise fractions. The third removes the stripes that a row of detectors leaves, by column statistics and moment matching. The fourth removes radar speckle with the Lee, refined Lee and Frost filters, which adapt to the local statistics. The fifth flags outliers and replaces them. The sixth fills gaps with nearest, inverse-distance, Laplacian and biharmonic fills.

**The essence.** Every filter trades noise for detail, so choose the trade before you choose the filter.

**Objectives.** By the end of the chapter you can:

- choose a denoiser for a sensor and a target;
- remove stripes and speckle;
- fill gaps and say how far you can trust the fill.

**Symbols.** $I$ is the observed intensity, $\bar{I}$ and $\mathrm{var}(I)$ are its local mean and variance, $C_u$ is the noise's coefficient of variation, and $\Omega$ is the gap.

**Key equations**

- Speckle, multiplicative: $I = \sigma^0 n$, with $\mathbb{E}[n] = 1$ and $C_u = 1/\sqrt{L}$ for $L$ looks
- Lee filter: $\hat{\sigma}^0 = \bar{I} + w (I - \bar{I})$, with $w = 1 - \frac{C_u^2}{\mathrm{var}(I) / \bar{I}^2}$, clipped to $[0, 1]$
- Laplacian fill: $\nabla^2 f = 0$ inside $\Omega$, with $f$ fixed on its edge
- Biharmonic fill: $\nabla^4 f = 0$ inside $\Omega$

**Under the hood.** `geoops.restore` holds `GaussianDenoise`, `MedianDenoise`, `BilateralDenoise`, `NLMeans`, `DenoisePCA`, `MNF`, `DestripeColumn`, `MomentMatching`, `DespeckleLee`, `DespeckleRefinedLee`, `DespeckleFrost`, `OutlierMask`, `ReplaceOutliers`, `GapFillNearest`, `GapFillIDW`, `GapFillLaplacian` and `GapFillInpaintBiharmonic`.

**Read more.** [The concepts of the operators](../operators/concepts.md).

**Where it breaks.** Fill a round hole in a smooth field whose features are about 10 pixels across. A hole of radius 3 pixels comes back with an error of 1% of the field's spread, and one of radius 10 with 8%. At radius 20 the error is 32%, and at radius 40 it is 66%: the fill is a smooth guess, and it can't invent the features that were inside the hole.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 12.1 ★ | Denoise: Gaussian, median, bilateral, NL-means | Lake Tahoe | smoothing kernels, edges, patches, what each one keeps | new |
| 12.2 | Noise across many bands: PCA and MNF | Cuprite | principal components, noise-whitened components, reconstruction | new |
| 12.3 | Stripes: column destriping, moment matching | Cuprite | detector stripes, column statistics, matched moments | new |
| 12.4 ★ | Speckle: Lee, refined Lee and Frost | Valencia flood | multiplicative noise, looks, local statistics, adaptive filters | new |
| 12.5 | Outliers: flag and replace | Cuprite | robust statistics, outlier masks, replacement | new |
| 12.6 ★ | Fill gaps: nearest, IDW, Laplacian, biharmonic | Lake Tahoe | nearest, inverse distance, harmonic and biharmonic fills | new |

(atm-part-6)=
## Part VI · From light to variables (L1 to L2)

*What is on the ground?*

**What it is.** Reflectance in a few bands is not yet an answer. This part turns it into variables: indices for green, water, burns, snow and soil, the depth of a mineral's absorption in a spectrum, and the shapes in an image, from edges to objects.

| From | To | With |
| --- | --- | --- |
| a few bands | greenness, water, burn severity | indices |
| hundreds of bands | minerals | spectra and continuum removal |
| one band or an index | edges, regions and objects | image analysis |

**The essence.** A variable is a question asked of the light, so ask it in the bands that can answer it.

**Objectives.** By the end of the part you can:

- compute and choose spectral indices, and say where each one saturates;
- map minerals from the depth of an absorption;
- find edges, regions and objects, and score them against a reference.

(atm-ch13)=
### 13 · Spectral indices

**ELI5.** Healthy leaves are dark in red light and very bright in light just beyond red, which our eyes can't see. So if you compare those two colours, you can tell a forest from a car park without seeing a single tree. Water, burnt ground, snow and bare soil each have their own pair of colours that gives them away.

**What it is.** The first notebook builds normalised differences: NDVI for vegetation, NDWI and MNDWI for water. The second corrects for soil and haze with SAVI, EVI and ARVI, and shows where NDVI stops growing with the leaves, and how kNDVI and EVI push that limit back. The third measures burn severity with the normalised burn ratio before and after a fire. The fourth maps snow, cities and bare soil with NDSI, NDBI and BSI. The fifth writes a new index from a band expression.

**The essence.** An index is a contrast between two bands that a material makes and its neighbours don't.

**Objectives.** By the end of the chapter you can:

- compute any normalised difference on a named-band carrier;
- choose an index that doesn't saturate for your target;
- map burn severity from two dates.

**Symbols.** $\rho_\text{blue}$, $\rho_\text{green}$, $\rho_\text{red}$, $\rho_\text{nir}$ and $\rho_\text{swir}$ are the reflectances in those bands, $\ell$ is the soil factor of SAVI, and $\text{LAI}$ is the leaf area index, the area of leaves over each square metre of ground.

**Key equations**

- Normalised difference: $\text{ND}(a, b) = \frac{\rho_a - \rho_b}{\rho_a + \rho_b}$
- Soil-adjusted: $\text{SAVI} = (1 + \ell) \frac{\rho_\text{nir} - \rho_\text{red}}{\rho_\text{nir} + \rho_\text{red} + \ell}$
- Enhanced: $\text{EVI} = 2.5 \frac{\rho_\text{nir} - \rho_\text{red}}{\rho_\text{nir} + 6 \rho_\text{red} - 7.5 \rho_\text{blue} + 1}$
- Burn ratio and its change: $\text{NBR} = \text{ND}(\text{nir}, \text{swir})$ and $\text{dNBR} = \text{NBR}_\text{before} - \text{NBR}_\text{after}$
- Water and snow: $\text{MNDWI} = \text{ND}(\text{green}, \text{swir})$ and $\text{NDSI} = \text{ND}(\text{green}, \text{swir})$, read with different thresholds and different masks

**Under the hood.** `geoops.indices` holds `NDVI`, `NDWI`, `MNDWI`, `SAVI`, `EVI`, `EVI2`, `ARVI`, `kNDVI`, `NBR`, `NBR2`, `dNBR`, `NDSI`, `NDBI`, `BSI`, `NormalizedDifference` and `AppendIndex`. `geoops.spectral.BandMath` evaluates a band expression.

**Read more.** [Operators on Sentinel-2 over Lake Tahoe](../operators/notebooks/operators_lake_tahoe.ipynb).

**Where it breaks.** In a simple canopy model, NDVI climbs from 0.44 to 0.70 as the leaf area goes from 0.5 to 2. From 3 to 6 it moves only from 0.78 to 0.85, so a forest that doubles its leaves barely changes colour. EVI moves from 0.56 to 0.67 over the same range, half as much again, which is why dense forests need it.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 13.1 ★ | Normalised differences: NDVI, NDWI, MNDWI | Lake Tahoe | band ratios, normalised differences, vegetation and water | rework, [operators on Lake Tahoe](../operators/notebooks/operators_lake_tahoe.ipynb) |
| 13.2 | Soil and haze: SAVI, EVI, ARVI and kNDVI | Caldor Fire | soil lines, aerosol resistance, saturation, kernels | new |
| 13.3 ★ | Burn severity: NBR and dNBR | Caldor Fire | SWIR and NIR, before and after, severity classes | new |
| 13.4 | Snow, cities, bare soil: NDSI, NDBI, BSI | Lake Tahoe | snow, built-up and bare-soil indices | new |
| 13.5 | Band math: write your own index | Lake Tahoe | band expressions, BandMath, AppendIndex | new |

(atm-ch14)=
### 14 · Spectra

**ELI5.** Every mineral drinks a little bit of one particular colour of light, like a fingerprint. A camera with three colours can't see those fingerprints, but a camera with hundreds of colours can. You find the mineral by looking for the dip in its spectrum, and by measuring how deep the dip is.

**What it is.** The first notebook removes the continuum, the smooth hull over a spectrum, so that each absorption becomes a dip whose depth and centre you can measure. The second maps clay and iron oxide over a desert. The third bins and smooths hundreds of bands, and trades noise against spectral detail. The fourth simulates a multispectral sensor from the spectrometer, and shows which absorptions it loses.

**The essence.** A mineral is a dip, and a dip is only as deep as your bands are narrow.

**Objectives.** By the end of the chapter you can:

- remove the continuum and measure the depth of an absorption;
- map a mineral from its absorption;
- say whether a band of a given width can see a given absorption.

**Symbols.** $c(\lambda)$ is the continuum, $D$ is the depth of an absorption, $\lambda_0$ is its centre, and $w$ is the width of a band at half its height, in nm.

**Key equations**

- Continuum-removed spectrum: $\rho_c(\lambda) = \rho(\lambda) / c(\lambda)$
- Depth: $D = 1 - \rho_c(\lambda_0)$
- A Gaussian band of width $w$ sees a Gaussian absorption of width $w_a$ and depth $D$ with a depth close to $D w_a / \sqrt{w_a^2 + w^2}$

**Under the hood.** `geoops.spectral` holds `ContinuumRemoval`, `SpectralBinning`, `SpectralSmoothing`, `SelectBands` and `BandRatio`, and `geoops.indices` holds `ClayMinerals` and `IronOxide`. `geoops.radiometry.ApplySRF` simulates the multispectral bands.

**Read more.** [EMIT L1B](../products/emit.md).

**Where it breaks.** Take an absorption 20 nm wide that removes 10% of the light at 2,200 nm. A spectrometer with bands 7.4 nm wide sees a depth of 9.4%, and one with bands 30 nm wide sees 5.5%. A multispectral band 180 nm wide sees 1.1%, which is smaller than the noise, so the mineral is gone.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 14.1 | Continuum removal: the depth of an absorption | Cuprite | convex hull, band depth, absorption centre | new |
| 14.2 | Minerals: clay and iron oxide | Cuprite | clay and iron indices, mineral maps | new |
| 14.3 | Binning and smoothing hundreds of bands | Cuprite | spectral binning, Savitzky–Golay smoothing, noise against resolution | new |
| 14.4 | From a spectrometer to a multispectral sensor | Cuprite | response functions, band simulation, lost absorptions | new |

(atm-ch15)=
### 15 · Shapes in the image

**ELI5.** Before you can count the fields in a picture, you have to find where one field ends and the next begins. Your eyes do this without thinking: they see edges, corners, blobs and lines, and group the pixels that belong together. A computer has to be taught each of those steps, and it is easily fooled by a speck of dust.

**What it is.** The first notebook finds edges with Canny, corners with Harris, and orientation with the structure tensor. The second finds blobs and peaks in scale space, with Laplacian of Gaussian, difference of Gaussians and determinant of Hessian. The third finds lines and circles with the Hough transform. The fourth computes texture with oriented gradients and multiscale features. The fifth groups pixels into superpixels with SLIC, Felzenszwalb and Quickshift. The sixth grows regions with watershed, Chan–Vese level sets and the random walker. The seventh labels objects and measures them: area, length, orientation and skeleton. The eighth scores objects against a reference by mask IoU and matching, with F1 and average precision.

**The essence.** An object is a region whose inside is alike and whose edge is sharp, at the right scale.

**Objectives.** By the end of the chapter you can:

- find edges, blobs and lines at a chosen scale;
- segment a scene into regions and objects;
- measure objects and score them against a reference.

**Symbols.** $G_\sigma$ is a Gaussian of width $\sigma$, $\mathbf{J}$ is the structure tensor, $S$ and $R$ are a predicted and a reference object, and $\text{TP}$, $\text{FP}$ and $\text{FN}$ count true positives, false positives and false negatives.

**Key equations**

- Structure tensor: $\mathbf{J} = G_\sigma * (\nabla f \nabla f^\top)$
- Scale-normalised blob detector: $\sigma^2 \nabla^2 (G_\sigma * f)$
- Mask IoU: $\frac{|S \cap R|}{|S \cup R|}$
- F1: $\frac{2 \text{TP}}{2 \text{TP} + \text{FP} + \text{FN}}$

**Under the hood.** `geoops.feature` holds `Canny`, `CornerHarris`, `StructureTensor`, `BlobLoG`, `BlobDOG`, `BlobDoH`, `PeakLocalMax`, `HoughLines`, `HoughCircles`, `HOG` and `MultiscaleBasicFeatures`. `geoops.segment` holds `SLIC`, `Felzenszwalb`, `Quickshift`, `Watershed`, `ChanVese`, `RandomWalker` and `Threshold`, and `geoops.measure` holds `LabelConnectedComponents`, `RegionProps` and `SkeletonLength`.

**Read more.** [The concepts of the operators](../operators/concepts.md).

**Where it breaks.** Draw eight fields with a little noise, and run a watershed on the raw gradient. It finds 16,851 regions, because every speck of noise is a basin. Smooth the image first and start the watershed only from the deep minima, and it finds 8.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 15.1 ★ | Edges: Canny, Harris and the structure tensor | Lake Tahoe | gradients, edges, corners, structure tensor | new |
| 15.2 | Blobs and peaks: LoG, DoG, DoH | Hunga Tonga | scale space, blob detectors, local maxima | new |
| 15.3 | Lines and circles: the Hough transform | Valencia flood | Hough space, lines, circles, voting | new |
| 15.4 | Texture: HOG and multiscale features | Lake Tahoe | oriented gradients, multiscale features, texture | new |
| 15.5 ★ | Superpixels: SLIC, Felzenszwalb, Quickshift | Caldor Fire | superpixels, compactness, graph merges | new |
| 15.6 | Regions: watershed, Chan–Vese, random walker | Valencia flood | markers, watershed, level sets, random walks | new |
| 15.7 ★ | Objects: labels, region properties, skeletons | Valencia flood | connected components, region properties, skeleton length | new |
| 15.8 | Score objects: mask IoU, matching, F1 and AP | Valencia flood | intersection over union, matching, precision and recall | new |

(atm-part-7)=
## Part VII · Many dates

*What does a place look like when you combine many days, and what changed?*

**What it is.** One scene is one moment, with its clouds and its light. This part combines many dates into one cloud-free picture, and then compares dates to find what changed on the ground.

**The essence.** Many looks give you one clear picture or one change, but never both from the same pixels.

**Objectives.** By the end of the part you can:

- build median, max-NDVI and best-available-pixel composites;
- follow a pixel through time;
- separate a real change from the seasons.

(atm-ch16)=
### 16 · Composites

**ELI5.** You want a photo of a busy square with nobody in it. Take a photo every minute for an hour, and for each spot keep the colour it had most often: the people move, the square doesn't. Clouds move the same way, so many satellite pictures can make one clear picture.

**What it is.** The first notebook builds median and mean composites, with and without cloud masks, and asks how many dates you need. The second keeps the date with the highest NDVI or the least cloud for each pixel, and shows what those rules prefer. The third scores every pixel of every date by its distance to a cloud, its day of the year and its viewing angle, and keeps the best one. The fourth blends matched scenes with weights.

**The essence.** A composite is a rule for choosing a date, and the rule leaves its fingerprint on the picture.

**Objectives.** By the end of the chapter you can:

- build median, max-NDVI and best-available-pixel composites;
- say how many dates a composite needs for a given cloudiness;
- read the date map of a composite.

**Symbols.** $\rho_t$ is the reflectance on date $t$, $m_t$ its mask, $s_t$ its score, and $p$ the chance that a date is cloudy at a pixel.

**Key equations**

- Masked median: $\hat{\rho} = \mathrm{median}\{ \rho_t : m_t = 1 \}$
- Best available pixel: $\hat{\rho} = \rho_{t^\star}$, with $t^\star = \arg\max_t s_t$ and $s_t$ a weighted sum of scores for cloud distance, day of the year and angle
- The chance that most of $T$ dates are cloudy: $\sum_{k > T/2} \binom{T}{k} p^k (1 - p)^{T - k}$

**Under the hood.** `geoops.compositing` holds `MedianComposite`, `CloudFreeComposite`, `MaxNDVIComposite`, `MinCloudComposite`, `BAPComposite`, `BlendMatched` and `StackMatched`, with the scores `cloud_distance_score`, `doy_score` and `view_angle_score`.

**Read more.** [The concepts of the operators](../operators/concepts.md).

**Where it breaks.** A median without a cloud mask is cloudy wherever most dates are cloudy. With ten dates and a 60% chance of cloud on each, that happens at 63% of the pixels. Twenty dates make it worse, 76%, because more cloudy dates only make the cloudy majority more certain.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 16.1 ★ | Median and mean composites | Lake Tahoe | per-pixel statistics over time, cloud masks, how many dates | new |
| 16.2 | Max-NDVI and least-cloud composites | Caldor Fire | argmax composites, take by index, what they prefer | new |
| 16.3 ★ | Best available pixel: cloud, date, angle | Caldor Fire | scores for cloud distance, day of year and view angle | new |
| 16.4 | Blending matched scenes | Caldor Fire | matched stacks, weighted blends | new |

(atm-ch17)=
### 17 · Change

**ELI5.** Compare a photo of a garden in April with one in May, and everything looks different: the trees have leaves now. Nothing happened to the garden; it is just spring. To see that somebody cut down a tree, you have to compare like with like, or know how the garden changes on its own.

**What it is.** The first notebook follows one pixel through a stack of dates, with its gaps and its seasons. The second compares a before and an after scene by difference and ratio, and uses a log-ratio for radar, where the noise multiplies. The third follows a burn scar for three years, and separates the recovery from the seasons.

**The essence.** A change is a difference that the seasons can't explain.

**Objectives.** By the end of the chapter you can:

- extract and plot a pixel's time series with its gaps;
- map change between two dates, for optical and for radar;
- separate recovery from the seasonal cycle.

**Symbols.** $\Delta \rho = \rho_\text{after} - \rho_\text{before}$, and $r = \sigma^0_\text{after} / \sigma^0_\text{before}$.

**Key equations**

- Optical change: $\Delta \rho$, or the change in an index
- Radar change: $10 \log_{10} r$, which turns multiplicative speckle into additive noise
- Seasonal model: $\rho(t) = a + b \cos \frac{2 \pi t}{365} + c \sin \frac{2 \pi t}{365}$, with change measured against it

**Under the hood.** `geocatalog.load.load_raster_timeseries` builds the stack, `geoops.indices.dNBR` measures the burn, and `geoops.compositing.StackMatched` keeps the dates on one grid.

**Read more.** [The concepts of the operators](../operators/concepts.md).

**Where it breaks.** Give a pixel a smooth seasonal NDVI cycle between 0.20 and 0.70. Two dates 30 days apart in spring differ by 0.13 from the season alone. That is as large as a burn that the usual dNBR classes call low severity, which starts at 0.10. Compare dates in the same season, or model the season first.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 17.1 ★ | One pixel through time: a stack and its gaps | Caldor Fire | time series of a pixel, gaps, seasons | new |
| 17.2 ★ | Before and after: differences and ratios | Caldor Fire | differences, ratios, log-ratios for radar, thresholds | new |
| 17.3 | Recovery: a burn scar over three years | Caldor Fire | recovery curves, the season against the change | new |

(atm-part-8)=
## Part VIII · Scale it up

*What changes when the scene is a continent, or a thousand of them?*

**What it is.** A notebook holds one scene in memory, and a real job doesn't fit. This part cuts big scenes into patches and puts them back without seams, keeps a run of a thousand scenes alive through failures, and learns models from pixels without fooling itself.

| Problem | Tool | The trap |
| --- | --- | --- |
| a scene bigger than memory | patches and overlap-add | seams, and operators that see past the patch |
| a thousand scenes | journals, caches, error policies | work done twice, or lost |
| a model from pixels | pixels as samples, splits by place | neighbours in both training and test |

**The essence.** Cutting is easy; putting it back the same as if you had never cut is the work.

**Objectives.** By the end of the part you can:

- run any operator over a scene of any size, and prove the result is the same;
- run a long job that resumes where it stopped;
- train and test a pixel model honestly.

(atm-ch18)=
### 18 · Split, apply, combine

**ELI5.** You have to paint a huge wall, but your ladder only reaches a small square at a time. You paint square by square, and where two squares meet you get a line unless you overlap them and blend. Some brushes also splash a little past the edge of the square, so you need to paint a bit beyond it.

**What it is.** The first notebook names the four parts of a patcher: the geometry of a patch, the sampler that places them, the window that weighs them, and the aggregation that puts them back. The second puts patches back with overlap-add and Hann windows, so that seams vanish. The third is about reach: an operator that looks at its neighbours gives a different answer near the edge of a patch, unless the patch carries a halo. The fourth computes global statistics, such as means, quantiles and histograms, one patch at a time. The fifth reads several sources at one anchor, so that a patch of Sentinel-2 and a patch of Landsat cover the same ground.

**The essence.** A patched result is right only if every patch sees everything that its operator reaches.

**Objectives.** By the end of the chapter you can:

- patch, run and stitch any operator;
- choose a halo from an operator's reach;
- compute exact statistics over a scene that never fits in memory.

**Symbols.** $P$ is the side of a patch, $r$ is the reach of an operator, in pixels, $w_k$ is the window of patch $k$, and $y_k$ is its output.

**Key equations**

- Overlap-add: $y = \frac{\sum_k w_k y_k}{\sum_k w_k}$
- Hann window: $w(n) = \sin^2 \left( \frac{\pi n}{P} \right)$
- The halo needed: at least $r$, and about $3 \sigma$ for a Gaussian of width $\sigma$

**Under the hood.** `geopatcher.SpatialPatcher` with `spatial.geometry.Rectangular`, `spatial.sampler.RegularStride`, `spatial.window.Hann` and `spatial.aggregation.OverlapAdd`. `geopatcher.integrations.pipekit.ApplyToChips` and `MergePatches` run a pipeline over chips, `PatchReachWarning` warns about reach, and `geopatcher.matched.MatchedSpatialPatcher` reads several sources at one anchor.

**Read more.** [The concepts of geopatcher](../patcher/concepts.md) and [its behaviour](../patcher/patching.md).

**Where it breaks.** Blur a scene with a Gaussian of width 3 pixels, patch by patch, with no halo. Near the seams the result is wrong by up to 2.8 times the spread of the output, and 18% of the pixels are off by more than 1%. A halo of 3 pixels still leaves 11% off, and only a halo of 9 pixels, three widths, makes the patched result match.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 18.1 ★ | Patches: geometry, sampler, window, aggregation | Lake Tahoe | patch geometry, samplers, windows, aggregation | rework, [patching Lake Tahoe](../patcher/notebooks/patcher_lake_tahoe.ipynb); from [patcher quickstart](../patcher/quickstart.md) |
| 18.2 ★ | Overlap-add: Hann windows and invisible seams | Lake Tahoe | overlap, windows, overlap-add, seams | rework, [patching Lake Tahoe](../patcher/notebooks/patcher_lake_tahoe.ipynb); from [stream to disk](../patcher/recipes/streaming-overlap-add.md) |
| 18.3 ★ | Reach: when the patched result differs | Lake Tahoe | an operator's reach, halos, PatchReachWarning | new |
| 18.4 | Global statistics, one patch at a time | Lake Tahoe | streaming means, quantiles and histograms | new, from [global statistics](../patcher/recipes/global-statistics.md) |
| 18.5 | Several sources at one anchor | Caldor Fire | matched fields, one anchor, many sources | new |

(atm-ch19)=
### 19 · Long runs

**ELI5.** You are copying out a book by hand, and the phone keeps ringing. If you don't mark where you stopped, you either copy pages twice or skip some. A long computer job is the same: it gets interrupted, so it has to keep a diary of what it has done.

**What it is.** The first notebook keeps a journal of finished patches and resumes a run where it stopped. The second chooses, for each kind of error, whether to skip the patch, retry it or stop the run, and keeps a record of every failure. The third caches patch reads and prefetches the next patches while the current one is computed. The fourth covers one region with several UTM zones, and decides which grid the result lives on.

**The essence.** A long run is a list of small runs plus a record of which ones are done.

**Objectives.** By the end of the chapter you can:

- resume an interrupted run without redoing or skipping work;
- set an error policy, and read the record of what failed;
- run a region that crosses UTM zones on one grid.

**Symbols.** $k$ is the scale factor of a projection, the ratio of a distance on the map to the same distance on the ground, and $k_0 = 0.9996$ is its value on the central meridian of a UTM zone.

**Key equations**

- Scale of UTM, roughly: $k \approx k_0 \left( 1 + \frac{1}{2} (\Delta \lambda \cos \varphi)^2 \right)$, where $\Delta \lambda$ is the distance in longitude from the central meridian, in radians, and $\varphi$ is the latitude
- Areas scale with $k^2$

**Under the hood.** `geopatcher.observe.PatchJournal` and `OnErrorPolicy`, `geopatcher.run.ErrorPolicy`, `PatchCache` and `prefetch_iterable`, `geopatcher.AsyncSpatialPatcher`, and `geopatcher.fields.ReprojectingRasterField` for regions across zones.

**Read more.** [Journal and resume](../patcher/recipes/journal-and-resume.md) and [patch across CRSs](../patcher/recipes/mixed-crs.md).

**Where it breaks.** At 40° N, inside its own zone, UTM is never more than 0.04% off. Keep using the same zone 6° past its central meridian, the middle of the next zone, and distances are 0.28% too long and areas 0.57% too large. At 9°, the far edge of the next zone, they are 0.7% and 1.4%, and at 12° they are 1.3% and 2.5%: the error grows with the square of the distance from the meridian.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 19.1 | Journal and resume | Lake Tahoe | journals, resume, idempotent writes | new, from [journal and resume](../patcher/recipes/journal-and-resume.md) |
| 19.2 | Errors: skip, retry or stop | Lake Tahoe | error policies, retries, error records | new, from [handle read failures](../patcher/recipes/on-error-policies.md) |
| 19.3 | Patch caches and asynchronous reads | Lake Tahoe | caches, prefetching, asynchronous fields | new, from [cache patch reads](../patcher/recipes/patch-cache.md), [async and prefetch](../patcher/patching/async-prefetch.md) |
| 19.4 | Mixed CRS: one region, several UTM zones | Caldor Fire | zones, scale factors, reprojecting fields | new, from [patch across CRSs](../patcher/recipes/mixed-crs.md) |

(atm-ch20)=
### 20 · Learning on pixels

**ELI5.** You want to teach a friend to tell wheat from barley in photos. If you show them a field, then test them on the field right next to it, they will look clever, because neighbours look alike. The fair test uses fields from another valley.

**What it is.** The first notebook treats pixels as samples and fits PCA, k-means and Gaussian mixtures once, then applies them to a whole scene. The second detects anomalous pixels with an isolation forest, a one-class SVM and the local outlier factor. The third fills missing bands with nearest-neighbour and iterative imputers. The fourth fits normalisation statistics on training data once, and applies the same numbers at inference. The fifth augments training data with flips, haze and simulated clouds. The sixth cuts patches for training, balances them by label, and splits them by place. The seventh wraps a trained model as an operator, so it runs inside any pipeline.

**The essence.** Neighbouring pixels are not independent samples, so split by place, not by pixel.

**Objectives.** By the end of the chapter you can:

- fit a per-pixel model once and apply it anywhere;
- normalise and augment without leaking test data into training;
- split data by place and report an honest score.

**Symbols.** $\mathbf{x}_{ij}$ is the vector of bands at pixel $(i, j)$, $\boldsymbol{\mu}$ and $\boldsymbol{\sigma}$ are the per-band mean and spread from the training data, and $B$ is a spatial block.

**Key equations**

- Normalisation, fitted once: $\tilde{\mathbf{x}} = (\mathbf{x} - \boldsymbol{\mu}) / \boldsymbol{\sigma}$, with $\boldsymbol{\mu}$ and $\boldsymbol{\sigma}$ from training blocks only
- A split by place: every pixel of block $B$ is either in training or in test

**Under the hood.** `geoops.learn` holds `PixelwisePCA`, `PixelwiseKMeans`, `PixelwiseGMM`, `PixelwiseIsolationForest`, `PixelwiseOneClassSVM`, `PixelwiseLocalOutlierFactor`, `PixelwiseKNNImputer`, `PixelwiseIterativeImputer`, `ModelOp` and `SklearnOp`. `geoops.normalize.StandardScaler` and `PerBandStats` fit once, `geoops.augment` holds `RandomFlip`, `AtmosphericHaze` and `SimulatedClouds`, and `geoops.patch_ops` holds `BalancedSampler` and `StratifiedSample`.

**Read more.** [Normalise for training and inference](../operators/normalization.md) and [tile, operate, stitch](../operators/patch_ops.md).

**Where it breaks.** Give a random forest four smooth features that have nothing to do with the label, which is itself smooth. With a random split by pixel it scores 89% on the test pixels. With a split by blocks of 50 pixels it scores 59%, below the 62% you get by always guessing the commoner class: the first score was the neighbours talking.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 20.1 ★ | Per-pixel models: PCA, k-means, GMM | Lake Tahoe | pixels as samples, fit once, apply to a scene | new |
| 20.2 | Odd pixels: isolation forest, one-class SVM, LOF | Cuprite | anomaly detection, scores, thresholds | new |
| 20.3 | Imputation: KNN and iterative imputers | Lake Tahoe | missing bands, neighbours, iterative imputation | new |
| 20.4 ★ | Normalisation that is fitted once | Lake Tahoe | statistics from training data, apply at inference | new, from [normalise](../operators/normalization.md) |
| 20.5 | Augmentation: flips, haze, simulated clouds | Lake Tahoe | geometric and radiometric augmentation, clouds | new |
| 20.6 ★ | Patches for training, split by place | Lake Tahoe | chips, balanced sampling, spatial blocks | new, from [tile, operate, stitch](../operators/patch_ops.md) |
| 20.7 | A trained model as an operator | Lake Tahoe | ModelOp, SklearnOp, a model inside a pipeline | new, from [define an operator](../operators/how-to/define-an-operator.md) |

(atm-part-9)=
## Part IX · Write it and hand it on

*Can somebody else open it, trust it and redo it?*

**What it is.** A result is only useful when another person, or another program, can read it. This part writes cloud-optimised GeoTIFFs, records exactly how a result was made, draws it, and hands it over to xarray, where the second series begins.

**The essence.** Write for the reader who wasn't there.

**Objectives.** By the end of the part you can:

- write a valid COG with the right overviews;
- give a pipeline a hash that changes when, and only when, its settings change;
- hand a `GeoArray` to xarray without losing its place.

(atm-ch21)=
### 21 · Write it

**ELI5.** You have baked a cake, and now you have to write the recipe so that a friend can bake the same cake. You need the ingredients, the amounts and the order, and you need to box the cake so it arrives in one piece. A map needs the same care: a good box, and a recipe that says exactly how it was made.

**What it is.** The first notebook writes a COG with internal tiles, overviews and compression, and validates it. It shows why overviews of classes must be built by majority or nearest, and overviews of quantities by averaging. The second gives a pipeline a hash from its configuration, so that the same settings give the same name and the same result. The third draws the result: stretches, colour maps, false colour, and hillshade for terrain. The fourth hands a `GeoArray` over to xarray as a `DataArray` or a `Dataset`, says what crosses and what doesn't, and is the first notebook of the next series.

**The essence.** A file is finished when somebody else can open it, read how it was made, and get the same thing again.

**Objectives.** By the end of the chapter you can:

- write and validate a COG for quantities and for classes;
- hash a pipeline and record its provenance;
- hand a scene over to xarray.

**Symbols.** $h$ is the hash of a pipeline, and $c$ is its configuration, the settings of every operator in order.

**Key equations**

- Same settings, same name: $h = H(c)$, where $H$ is a hash of the configuration written in a fixed order
- An overview of a quantity: the block average; of a class: the most common class in the block

**Under the hood.** `geoops.io.WriteCOG` and `geocloud.cog.write_cog` write COGs, `pipekit_ops.pipeline_hash` hashes a pipeline, and `geoops.viz` holds `ApplyColormap`, `FalseColor`, `TrueColor`, `Hillshade` and `StretchToUint8`. `geoarray.interop.xarray.to_xarray` and `to_dataset` hand the scene over.

**Read more.** [Write COGs](../cloud/how-to/write-cogs.md) and [cross to xarray](../array/how-to/xarray.md).

**Where it breaks.** Build the overviews of a land-cover map with classes 1, 2 and 5 by averaging. At half resolution 6% of the overview pixels hold a value that isn't a class, and at an eighth 43% do. Round them back, and at an eighth 64% of them land on one of the three classes, but not always one that was there: with water as 1, forest as 2 and town as 5, a block that is three parts water and one part town comes out as forest.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 21.1 ★ | A COG: tiling, overviews and compression | Lake Tahoe | internal tiles, overview resampling, compression, validation | rework, [geocloud tour](../cloud/notebooks/geocloud_tour.ipynb); from [write COGs](../cloud/how-to/write-cogs.md) |
| 21.2 ★ | A pipeline's hash: same settings, same result | Lake Tahoe | configs, pipeline_hash, provenance | new |
| 21.3 | Show it: colour maps, false colour, hillshade | Caldor Fire | stretches, colour maps, false colour, hillshade | rework, [GOES mesoscale](../products/notebooks/goes_mesoscale.ipynb), [Himawari over Japan](../products/notebooks/himawari_japan.ipynb) |
| 21.4 ★ | Hand over: from a GeoArray to an xarray field | Lake Tahoe | to_xarray, to_dataset, what crosses and what doesn't | new, from [cross to xarray](../array/how-to/xarray.md) |

(atm-part-10)=
## Part X · Put it to work

*Would you put your name on the map?*

**What it is.** Four problems that need everything: a fire, a flood, an eruption and a desert of minerals. Each one starts with a search and ends with a map and a paragraph that says how far to trust it.

**The essence.** A map you can't explain is a picture.

**Objectives.** By the end of the part you can:

- run the whole path from archive to map on a real event;
- say which step limits the map;
- write down what the map can and can't be used for.

(atm-ch22)=
### 22 · Capstones

**ELI5.** You have learned to read a map, use a compass and pack a bag. Now you are dropped in a forest and have to get home.

**What it is.** The first capstone maps the Caldor Fire: composites before and after, burn severity, the burned area as objects, and three years of recovery. The second maps the Valencia flood with radar and checks it with optical: terrain correction, speckle, water by threshold, objects, and the clouds that hid the optical scene on the worst day. The third follows the Hunga Tonga eruption from geostationary orbit: a full disc every ten minutes, brightness temperatures, parallax, and a scene across the antimeridian. The fourth maps minerals at Cuprite from an imaging spectrometer: radiance, reflectance, continuum removal and band depths.

**The essence.** The weakest step sets the quality of the map, and it is rarely the one you polished.

**Objectives.** By the end of the chapter you can:

- run search, read, calibrate, grid, mask, compute and write on a real event;
- find the step that limits the result;
- write a short note on what the map can be trusted for.

**Symbols.** None beyond those of the earlier chapters.

**Key equations**

- None new: each capstone uses the equations of the chapters it draws on.

**Under the hood.** All of the above.

**Read more.** [How the packages interlock](../geostack.md).

**Where it breaks.** Map the flood with one radar threshold at −15 dB, with water at −20 dB and wet land at −8 dB. On single-look data, 18% of the dry land is called water and 4% of the water is called land, because speckle spreads every pixel over a factor of ten. Average four looks, or filter the speckle first, and both errors fall below 1%.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 22.1 | Caldor Fire: burn, severity and recovery | Caldor Fire | search, composites, dNBR, objects, recovery | new |
| 22.2 | Valencia flood: radar and optical together | Valencia flood | terrain correction, speckle, water maps, objects, optical check | new |
| 22.3 | Hunga Tonga from geostationary orbit | Hunga Tonga | full disc, brightness temperature, parallax, antimeridian | new |
| 22.4 | Cuprite: minerals from an imaging spectrometer | Cuprite | radiance, reflectance, continuum removal, mineral maps | new |

(atm-left-out)=
## What this page leaves out

These subjects touch satellite data and are taught elsewhere, on purpose.

- **Taught in the second geotoolz series, [From the map to the answer](map-to-answer.md):** fields on L3 grids and above, with xarray: regridding, climatologies, physics from a field, spectra, scores and Zarr.
- **Taught in the [methane series](https://jejjohnson.github.io/plumax/tutorials/):** matched filters, plume masks and emission rates from imaging spectrometers.
- **Taught in the [data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/):** combining observations with a model.
- **Taught in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/):** priors on fields, and gap filling with an error bar.
- **Not planned:** radar interferometry and polarimetry, lidar, drones and aerial photography, and the full radiative transfer behind atmospheric correction.

(atm-build-list)=
## What has to be built first

One notebook carries a ⚒, and it is not on the core path.

| For | What is missing | Issue |
| --- | --- | --- |
| 11.4 | a trained model behind `S2Cloudless`, `CloudSEN12` and `OmniCloudMask`, which today raise `ImportError` on call | [geotoolz#932](https://github.com/jejjohnson/geotoolz/issues/932) |

(atm-written)=
## Where the written pages go

The how-to pages stay where they are, because they answer one question each. The series takes over the notebooks below, and links the how-tos from the notebooks that use them.

| Written page | Goes into |
| --- | --- |
| [Operators on Sentinel-2 over Lake Tahoe](../operators/notebooks/operators_lake_tahoe.ipynb) | 1.1, 11.2, 13.1 |
| [End to end over Lake Tahoe](../catalog/notebooks/end_to_end_lake_tahoe.ipynb) | 4.1, 4.2 |
| [Patching Sentinel-2 over Lake Tahoe](../patcher/notebooks/patcher_lake_tahoe.ipynb) | 18.1, 18.2 |
| [A tour of geocloud](../cloud/notebooks/geocloud_tour.ipynb) | 1.1, 5.1, 21.1 |
| [GOES-19 mesoscale](../products/notebooks/goes_mesoscale.ipynb) | 6.4, 9.3, 21.3 |
| [Himawari over Japan](../products/notebooks/himawari_japan.ipynb) | 6.4, 21.3 |
| [Swaths and averaging kernels](../array/notebooks/swath_averaging_kernels.ipynb) | 3.1 |
