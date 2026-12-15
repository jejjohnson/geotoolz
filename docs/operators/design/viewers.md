# Design: putting GeoStack carriers on a map, in lonboard and JupyterGIS

**Status:** Accepted, 15 Dec 2026, with the owner's decisions in §10.1
**Author:** jejjohnson, with Claude
**Affects:** `geoops.viz` (new functions, two new extras), `geocloud.cog.CogSource` (read only); outside geotoolz, GeoStack's `viz` pixi environment (removed) and geoapps' `lab` dependency group (new)
**Pins:** geotoolz `main` at `4a0928c`; lonboard 0.17.0, jupytergis 0.18.9 (and jupyter-tiler 0.10.0, read for the rejected option of D5), rioxarray 0.23.0, leafmap 0.64.8, read in a scratch environment on 15 Dec 2026

## 0. Summary

GeoStack keeps a pixi environment, `viz`, of about thirty packages for looking at data in a notebook. Half of it is the data-access layer that geotoolz already declares as extras (obstore, icechunk, zarr, async-geotiff, pystac-client, duckdb, xvec). The other half is viewers (lonboard, JupyterGIS, leafmap, localtileserver, hvplot, …) that no geotoolz code imports, so nothing tests that they still work with the carriers. This page proposes three things:

- **A small viewer bridge in `geoops.viz`**: functions that turn a `GeoArray`, a COG, `GeoPoints` or a footprint into a lonboard layer and put them on a map with no basemap unless asked (D8), and one that adds a COG to a JupyterGIS document by URL, coloured as geotoolz colours it (D5). The colours come from the colour functions `geoops.viz` already has; the viewers only place pixels (D1 to D5).
- **Two extras that list only what that bridge imports**: `geotoolz-ops[lonboard]` and `geotoolz-ops[jupytergis]` (D6).
- **The environment moves to the app that uses it.** GeoStack's `viz` environment is removed, and geoapps gets a `lab` dependency group built from geotoolz extras plus the viewers that stay outside geotoolz (D7).

The running example throughout is the methane chain's output over one EMIT scene (`plumax.pipelines.EmitPlumes`): the enhancement α in mol m⁻² on a 60 m UTM grid, the plume outlines, the watch areas from geoapps, and a Sentinel-2 true-colour COG underneath for context.

## 1. Motivation

### 1.1 What `viz` holds today

GeoStack's `pixi.toml` (`[feature.viz.dependencies]`) groups its packages as storage, arrays, GDAL, COGs, vectors and viewers. Against the extras geotoolz already declares:

| In `viz` | Already a geotoolz extra | Imported by geotoolz code |
|---|---|---|
| obstore, rasterio | `geotoolz-cloud` (base) | yes |
| icechunk, zarr, xarray | `geotoolz-cloud[icechunk]` | yes |
| async-geotiff | `geotoolz-cloud[cog]` | yes |
| pystac-client | `geotoolz-catalog[stac]` | yes |
| duckdb | `geotoolz-catalog[duckdb]` | yes |
| xvec | `geotoolz-ops[vector-cube]` | yes |
| matplotlib | `geotoolz-ops[viz]` | yes (`ApplyColormap`) |
| lonboard, jupytergis | no | no |
| leafmap, anymap-ts, localtileserver, hvplot, datashader, geoviews, sidecar | no | no |
| titiler-xarray, pmtiles, morecantile | no | no |
| odc-stac, rioxarray, virtualizarr, lazycogs, topozarr, xdggs, geoarrow-pyarrow | no | no |
| adlfs, azure-identity | no (geotoolz uses obstore and `geocloud.credentials`) | no |

The rows marked "already" are pinned twice: once by the extra and once by hand in `viz`, which is how two pins drift apart. The rows marked "no" are tested by nothing: when a viewer changes what it accepts, nobody finds out until a notebook breaks.

### 1.2 What the viewers already accept

Read at the pins:

- **lonboard** has `BitmapLayer(image=<str URL>, bounds=[w, s, e, n])` for one image in lon/lat bounds, and `RasterLayer.from_geotiff(geotiff, render_tile=...)` for a tiled GeoTIFF read through async-geotiff, where `render_tile` turns each tile into an `EncodedImage` (a PNG). It reads vectors as GeoArrow tables or GeoDataFrames (`ScatterplotLayer`, `PolygonLayer`, `viz`).
- **JupyterGIS** documents (`GISDocument`) take files by URL (`add_geotiff_layer`, `add_geoparquet_layer`, `add_geojson_layer`, `add_geoZarr_layer`) and, with `jupytergis[tiler]`, an xarray `DataArray` served through a local TiTiler (`add_data_array_layer(da, colormap_name=..., colormap_range=...)`). The tiler reads the CRS and transform through rioxarray.
- **leafmap** wraps several of these backends (ipyleaflet, folium, MapLibre) behind one API.

### 1.3 What the carriers already give

- `GeoArray.to_xarray()` writes CF `spatial_ref` and `GeoTransform`, and rioxarray reads them back: on a 10 m UTM 29N test array, `da.rio.crs` is `EPSG:32629` and `da.rio.transform()` is the array's transform. So a `GeoArray` already reaches JupyterGIS's in-kernel tiler in one call.
- Its `fill_value` lands in `encoding["_FillValue"]`, so rioxarray reports `rio.encoded_nodata = -9999` and `rio.nodata = nan`, while the in-memory values still hold −9999. A tiler reading that `DataArray` colours the fill pixels as data. That gap, and the tiler's life ending with the kernel's, are why D5 sends JupyterGIS a COG instead.
- `geocloud.cog.CogSource` keeps the parsed `async_geotiff.GeoTIFF` as `level` (at `ifd_index = 0`), the same object lonboard's `RasterLayer.from_geotiff` takes, opened through geotoolz's own obstore pool and credentials.
- `geoops.viz` already owns colour: `rgba_from_scalar(arr, cmap, vmin=, vmax=, nan_color=)`, `rgba_from_categories`, `ensure_rgba` and `stretch_to_uint8` return `(4, H, W)` uint8 RGBA with non-finite pixels transparent.

So the viewers need three things from geotoolz: a picture in the right place (colour from `geoops.viz`, position from the grid), a COG handed over with geotoolz's credentials, and nodata that survives the trip. The last point is why a shared JupyterGIS document takes a COG rather than an in-memory `DataArray` (D5): a COG carries its nodata in its header, and outlives the kernel that wrote it.

## 2. User stories

On the running example:

- **The reviewer checking a plume.** "Show α over the Sentinel-2 true colour, with the plume outlines and the watch area, in the notebook where I ran the chain." One map, four layers, colours that match the figures `geoops.viz` makes elsewhere.
- **The analyst browsing a COG on Azure.** "Draw this 10 980 × 10 980 Sentinel-2 COG from `az://…` without loading it." The tiles stream at the zoom the map shows, with the credentials `geocloud.credentials` already holds.
- **The team sharing a map.** "Put α and the outlines into a `.jGIS` document my colleague opens in JupyterLab tomorrow." JupyterGIS's collaborative documents, with fill pixels transparent, still drawing after the kernel that made them has stopped.
- **The station plot.** "Show the 40 in-situ methane sensors as points coloured by their mean enhancement." A `GeoPoints` with one value per point.

## 3. Background: how a raster reaches a web map

A web map draws in Web Mercator (EPSG:3857). Write the carrier's grid as an affine map A from pixel (i, j) to coordinates in its CRS c, and π for the projection from c to EPSG:3857:

```math
(x, y) = \pi(A (j + \tfrac{1}{2}, i + \tfrac{1}{2}))
```

where (j + ½, i + ½) is the centre of pixel (i, j). Intuitively, every viewer either warps the image itself (a tiler resamples each 256 × 256 Web Mercator tile from the source) or is handed an image already in its projection and told where its corners go. The bitmap path below is the second kind: geotoolz reprojects to EPSG:3857 with `geoops.geom.Reproject`, so the image's rows and columns are straight lines on the map, and gives the corners in lon and lat. Whether deck.gl's `BitmapLayer` treats an image with lon/lat bounds as Web Mercator or as a linear lon/lat grid decides whether that reprojection is the right one; it is gate G1 (§8), not an assumption.

The cost differs by path. A bitmap is one PNG of H × W pixels sent once, so it suits a scene or a crop (a few million pixels); a tiled layer sends only the tiles in view, so its cost follows the screen, not the raster.

## 4. Boundaries

| Concern | Owner |
|---|---|
| Colour: colormaps, stretches, RGBA, nodata transparency | `geoops.viz` (exists) |
| Reprojection to EPSG:3857 | `geoops.geom.Reproject` (exists) |
| Opening a COG with credentials | `geocloud.cog.CogSource` (exists) |
| A carrier as a lonboard layer, a JupyterGIS layer | `geoops.viz` (this page) |
| Drawing, interaction, basemaps, tiles in the browser | lonboard, JupyterGIS |
| A tile server (TiTiler, localtileserver) | eoAPI / titiler in geoapps; never geotoolz |
| Writing the COG a shared document points at | `geocloud.cog.write_cog` (exists), called by the user or the app |
| Which viewers a team installs, and the JupyterLab server | the app's environment (geoapps `lab`, D7) |

Where does X go:

| Question | Yes → |
|---|---|
| Does it compute a colour, a stretch or a mask? | `geoops.viz` colour functions |
| Does it take a carrier and return a viewer's layer or document entry? | `geoops.viz` viewer bridge |
| Does it serve tiles over HTTP? | a tile server, outside geotoolz |
| Is it a widget, a basemap, a legend or a UI control? | the viewer |
| Is it a list of packages for analysts to install? | geoapps `lab` |

Not in scope: leafmap, folium, ipyleaflet, hvplot and the rest of §1.1's viewer rows. They stay installable in geoapps `lab`, and a bridge for any of them is a later page if someone needs it.

## 5. Decisions

**D1: the bridge lives in `geoops.viz`.** Options:

- (A) Methods on the carriers (`GeoArray.to_lonboard()`). Rejected: colouring computes values, which geoarray's membership test puts in geoops, and it would make the workspace's bottom package know about widgets.
- (B) Functions in `geoops.viz`, next to the colour functions they call. Chosen: the colour logic, the reprojection and the optional `[cloud]` link to geocloud are all already reachable from geoops.
- (C) A seventh package, `geotoolz-viewers`. Rejected for now: five functions do not need a distribution, and extras already keep the widgets out of a plain `pip install geotoolz-ops`. If the bridge grows past two viewers, this is revisited.

**D2: functions, not Operators.** A layer is a widget with a live comm to the browser: it does not pickle, has no `get_config` round trip that means anything, and is not a value the next operator transforms. So the bridge is plain functions that end a pipeline's use, called on its output, the way `matplotlib` is called on an array. `geoops.viz`'s existing Operators (`ApplyColormap`, `TrueColor`, …) stay as they are and can run before the bridge.

**D3: two viewers, lonboard and JupyterGIS.** lonboard is the in-notebook viewer: GPU rendering, millions of points, and a tiled COG layer that reads through async-geotiff. JupyterGIS is the shared one: a document several people edit, with the QGIS-like layer panel. leafmap is left out because it wraps other backends rather than adding one, and geoapps' web app already covers the MapLibre case.

**D4: the colour is computed in geotoolz, the viewer only places pixels.** Every raster layer is built from `rgba_from_scalar`, `rgba_from_categories` or `ensure_rgba`, so a colormap and a range mean the same thing in a lonboard map, a JupyterGIS layer and a matplotlib figure. The one exception is JupyterGIS (D5), which colours a GeoTIFF in the browser from its own symbology; the bridge builds that symbology from the same colormap and range, sampled as colour stops, and gate G2 (§8) checks that the colours match.

**D5: a JupyterGIS raster is a COG the browser reads by URL.** Options:

- (A) `add_data_array_layer(ga.to_xarray())`, as is. JupyterGIS starts a TiTiler inside the notebook kernel and the document stores that server's URL. It colours fill pixels as data (§1.3), and the layer stops drawing when the kernel stops, so a document shared with a colleague, or reopened after a restart, shows a broken layer.
- (B) (A), after replacing fill pixels by NaN and setting `rio.write_nodata(nan)`. It fixes the nodata but not the kernel's lifetime.
- (C) Write a COG (`geocloud.cog.write_cog`) to storage the browser can reach, and add it with `add_geotiff_layer(url, symbology=...)`. Chosen by the owner (§10.1): the document then outlives the session, the nodata travels in the COG's header, and in geoapps the COG is the evidence the chain already stores.

The COG holds the values, not colours, so a reader can still query a pixel's α; the bridge builds the layer's symbology from the colormap and range (D4). A pre-coloured RGBA COG is the fallback if G2 fails. The URL must be one the browser can fetch with range requests: a public URL, the app's tile or file server, or a signed URL (which expires, and with it the layer). The storage must allow the viewer's origin (CORS). The bridge takes a URL; writing and serving the COG are the caller's.

**D6: two extras, listing only what the bridge imports.** `geotoolz-ops[lonboard] = ["lonboard>=0.17,<0.18", "pillow>=10"]` (Pillow encodes the bitmap PNG) and `geotoolz-ops[jupytergis] = ["jupytergis>=0.18,<0.19", "matplotlib>=3.10.8"]` (matplotlib samples the colormap into stops). `cog_layer` also needs `[cloud]`, and says so in its `ImportError`. The umbrella `geotoolz` re-exports both extras. No other viewer becomes an extra until code imports it.

**D7: the environment moves to geoapps, and GeoStack's `viz` goes.** A list of packages for analysts is a property of the app analysts use, not of the libraries. geoapps gets a `lab` uv dependency group: JupyterLab, `geotoolz-ops[viz,lonboard,jupytergis,cloud,vector-cube]`, `geotoolz-cloud[cog,icechunk]`, `geotoolz-catalog[stac,duckdb]`, and the viewers of §1.1 that stay outside geotoolz (leafmap, hvplot, datashader, …) at the team's choice. Under uv, rasterio and pyogrio each bring their own GDAL rather than one shared `libgdal`; for viewing that is acceptable, and a clash is the trigger to give geoapps a pixi manifest for that group alone. GeoStack keeps its `jupyterlab` server and its library kernels, and its JupyterLab tutorial points at geoapps for viewing.

**D8: no basemap unless asked.** lonboard draws CARTO's Positron by default, fetched by the browser from CARTO's servers for whatever area is on screen, so a map zoomed on an unpublished plume tells a third party where it is. Options:

- (A) Keep lonboard's default. A familiar background on the first call, and a third-party request on every one.
- (B) `show(..., basemap=None)` by default, with `basemap="carto"` or any MapLibre style as an explicit choice. Chosen by the owner (§10.1): a library does not call an outside service it was not asked to, tests stay offline, and the context a reviewer needs is better given by the scene's own true colour underneath (§2) than by a street map. A team that wants a basemap sets it once, in geoapps `lab`.

The cost is a blank background when `show(alpha)` is called with nothing else; the docstring and the how-to show the true-colour-underneath pattern first. The layer functions are unaffected: they return layers, and a user who builds a `lonboard.Map` by hand gets lonboard's own default.

## 6. API proposal

All in `geoops.viz`, imported lazily through `geoops._src.optional`, so `import geoops.viz` imports no viewer.

### 6.1 A `GeoArray` as a lonboard bitmap (D1, D4)

```python
# Shapes: B bands; H × W grid; H_m × W_m on EPSG:3857
# proposed (D1)
def bitmap_layer(
    image: GeoArray["band y x"],
    *,
    cmap: str | Callable | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    max_pixels: int = 16_777_216,
    **layer_kwargs: Any,
) -> lonboard.BitmapLayer: ...
```

On the running example:

```python
# Shapes: H × W = 512 × 512 α pixels at 60 m, UTM 13N
# today (geoops.geom)
# α(x_m), resampled onto EPSG:3857 pixel centres
# (1, H, W) → (1, H_m, W_m)
web = Reproject(dst_crs="EPSG:3857")(alpha)
# today (geoops.viz)
# c = cmap((α − α_min) / (α_max − α_min)), non-finite α transparent
# (1, H_m, W_m) → (4, H_m, W_m) uint8
rgba = rgba_from_scalar(web.data, cmap=magma, vmin=0.0, vmax=0.5)
# proposed (D1)
# the two steps above, a PNG data URL, and bounds = π⁻¹ of the grid's corners
# (1, H, W) → BitmapLayer
layer = bitmap_layer(alpha, cmap="magma", vmin=0.0, vmax=0.5)
```

A single band is coloured with `rgba_from_scalar`; three or four bands go through `ensure_rgba`, so a `TrueColor` output is drawn as it is. More than `max_pixels` after reprojection raises, naming `cog_layer` (§6.2) for large rasters. A `GeoSwath` raises, naming `geoops.geom.Georeference` to grid it first.

### 6.2 A COG as a tiled lonboard layer (D1, D4)

```python
# Shapes: B bands; tiles of 256 × 256 (the COG's own)
# proposed (D1)
def cog_layer(
    source: CogSource,
    *,
    bands: Sequence[int | str] | None = None,
    cmap: str | Callable | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    **layer_kwargs: Any,
) -> lonboard.RasterLayer: ...
```

It calls `RasterLayer.from_geotiff(source.level, render_tile=...)`, with a `render_tile` that takes the tile's band-major array, picks `bands`, colours it with the D4 functions and encodes a PNG. Fixed `vmin` and `vmax` are required for a single band (a per-tile stretch would change colour from tile to tile); RGB uses `stretch_to_uint8` with fixed limits for the same reason.

```python
# today (geocloud.cog)
s2 = CogSource.open("az://scenes/S2B_13SGR_20260901_TCI.tif")
# proposed (D1)
background = cog_layer(s2, bands=[1, 2, 3])
```

### 6.3 Points and outlines (D1)

```python
# Shapes: N points
# proposed (D1)
def points_layer(
    points: GeoPoints,
    *,
    values: Float[Array, " obs"] | None = None,
    cmap: str | Callable | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    **layer_kwargs: Any,
) -> lonboard.ScatterplotLayer: ...


# Shapes: K polygons
# proposed (D1)
def footprints_layer(
    shapes: GeoDataFrame | Sequence[BaseGeometry],
    *,
    crs: Any = "EPSG:4326",
    **layer_kwargs: Any,
) -> lonboard.PolygonLayer: ...
```

`points_layer` reprojects `points.xy` to lon and lat and colours `values` with `rgba_from_scalar`; padding points (`valid = False`) are dropped. `footprints_layer` takes the plume outlines or watch areas (or `geoarray.footprint(g)` for a scene's outline), reprojects them to lon and lat and builds a `PolygonLayer` from a GeoDataFrame.

### 6.4 One call for the running example (D1)

```python
# proposed (D1)
def show(
    *items: GeoArray | CogSource | GeoPoints | BaseLayer,
    basemap: str | MaplibreBasemap | None = None,
    **map_kwargs: Any,
) -> lonboard.Map: ...


m = show(background, alpha_layer, footprints_layer(result.outlines))
```

`show` passes layers through and turns carriers into layers with the defaults above, in the order given (first at the bottom). It draws no basemap unless `basemap` names one: `"carto"` for lonboard's Positron, or a MapLibre style URL or `MaplibreBasemap` (D8).

### 6.5 A COG in a JupyterGIS document (D5)

```python
# proposed (D5)
def add_to_jupytergis(
    doc: GISDocument,
    url: str,
    *,
    name: str,
    cmap: str = "viridis",
    vmin: float,
    vmax: float,
    n_stops: int = 16,
    **layer_kwargs: Any,
) -> str: ...
```

```python
# Shapes: H × W = 512 × 512 α pixels at 60 m, UTM 13N
# today (geocloud.cog)
# α written as a single-band COG, fill value in its header
write_cog(alpha, "az://evidence/EMIT_20260901T170512/alpha.tif")
# user
# a URL the browser can range-read (public, the app's server, or signed)
url = evidence_url("EMIT_20260901T170512/alpha.tif")
# proposed (D5)
# stops cₖ = cmap(k / (n − 1)) at αₖ = α_min + k (α_max − α_min) / (n − 1), k = 0 … n − 1
layer_id = add_to_jupytergis(
    doc, url, name="α (mol m⁻²)", cmap="magma", vmin=0, vmax=0.5
)
```

`vmin` and `vmax` are required: the document is read by people who never saw the data's range, so the range is a choice, not a statistic. Vectors need no helper: `doc.add_geoparquet_layer(path)` and `doc.add_geojson_layer(data=...)` already take what geocatalog and shapely write.

## 7. What it builds on

| Name | Status | Used for |
|---|---|---|
| `geoops.viz.rgba_from_scalar`, `rgba_from_categories`, `ensure_rgba`, `stretch_to_uint8` | today (geoops) | every colour |
| `geoops.geom.Reproject` | today (geoops) | the bitmap's EPSG:3857 grid |
| `geoops.geom.Georeference` | today (geoops) | named in the `GeoSwath` error |
| `geocloud.cog.CogSource` (`level`) | today (geocloud) | the COG handed to lonboard |
| `geocloud.cog.write_cog` | today (geocloud) | the COG a shared document points at |
| `geoarray.footprint` | today (geoarray) | scene outlines |
| `geoops._src.optional` | today (geoops) | lazy imports with install hints |
| `lonboard.BitmapLayer`, `RasterLayer.from_geotiff`, `ScatterplotLayer`, `PolygonLayer`, `Map` | today (lonboard 0.17) | the lonboard half |
| `jupytergis.GISDocument.add_geotiff_layer` (with `symbology=`) | today (jupytergis 0.18) | the JupyterGIS half |

## 8. Testing, and the gates before it ships

The unit tests build layers without a browser: lonboard layers are traitlets objects, so a test can read `bounds`, decode the PNG behind `image` and compare its pixels with `rgba_from_scalar` on the reprojected array.

- `bitmap_layer`: bounds equal π⁻¹ of the EPSG:3857 grid's corners to 1e-9°; the PNG is H_m × W_m with α's colours and transparent fill pixels; a `GeoSwath` and an oversized raster raise.
- `cog_layer`: on a small COG written with `geocloud.cog.write_cog` into a `geocloud.store.mount` stand-in store, `render_tile` on each tile returns a PNG whose pixels match the colour functions with the fixed limits.
- `points_layer`, `footprints_layer`: positions in lon and lat, padding dropped, colours as above.
- `add_to_jupytergis`: the layer it adds to a `GISDocument` holds the URL and a symbology whose stops are the colormap sampled at `n_stops` values between `vmin` and `vmax`; no browser is started.
- `show`: with no `basemap` the map's basemap is `None`; with `basemap="carto"` it is lonboard's Positron.
- The extras: importing `geoops.viz` without lonboard or JupyterGIS works, and calling a bridge function raises naming the extra.

Two gates need a real browser, run once with Playwright on the page's running example before the functions ship:

- **G1, the bitmap's projection.** Draw a checkerboard `GeoArray` of known lon/lat squares with `bitmap_layer` and a `PolygonLayer` of the same squares; the edges must coincide at a mid-latitude (45° N) and a high one (70° N). If deck.gl places a lon/lat-bounded image linearly in lon/lat, §3's reprojection target becomes EPSG:4326.
- **G2, the JupyterGIS colours.** α written as a COG and added with `add_to_jupytergis`, and α through `bitmap_layer`, with the same colormap and range: the rendered colours agree to within one 8-bit step between stops, and fill pixels are transparent in both. If JupyterGIS's symbology cannot colour a GeoTIFF band from stops, `add_to_jupytergis` writes nothing new: the fallback is a pre-coloured RGBA COG from `rgba_from_scalar`, recorded as a new decision.

## 9. Plan

Each step is one PR, after this page is accepted:

1. `geoops.viz`: `bitmap_layer`, `footprints_layer`, `points_layer`, `show` and the `[lonboard]` extra, with their tests and G1.
2. `geoops.viz`: `cog_layer`, with the stand-in store test.
3. `geoops.viz`: `add_to_jupytergis` and the `[jupytergis]` extra, with G2.
4. geoapps: the `lab` dependency group of D7, and a how-to on opening the EMIT chain's output in it.
5. GeoStack: remove `viz` from `pixi.toml`, and point `docs/tutorials/jupyterlab.md`, the README, `AGENTS.md`, `getting_started.md` and the `add-notebook` skill at geoapps for viewing.

Steps 4 and 5 do not wait on 1 to 3: geoapps' `lab` can start from the viewers as they are and gain the bridge when it ships.

## 10. Open questions

- How large can a bitmap be before the notebook's comm chokes? `max_pixels` = 2²⁴ is a guess to be measured in G1.
- Does a `GeoArray` with a time dimension get a slider (lonboard has none built in), or is a time step chosen with `isel` first? The proposal says `isel` first.

### 10.1 Owner decisions, 15 Dec 2026

- **JupyterGIS rasters go through a COG by URL** (D5, option C), not JupyterGIS's in-kernel tiler: a shared document must keep drawing after the kernel that made it stops.
- **No basemap by default** (D8, option B): `show` draws none unless `basemap` names one.

## 11. References

- lonboard, [`RasterLayer`](https://developmentseed.org/lonboard/latest/api/layers/raster-layer/) and [`BitmapLayer`](https://developmentseed.org/lonboard/latest/api/layers/bitmap-layer/), read at 0.17.0.
- JupyterGIS, the [Python API](https://jupytergis.readthedocs.io/en/latest/user_guide/python_api.html), read at 0.18.9.
- deck.gl, [`BitmapLayer`](https://deck.gl/docs/api-reference/layers/bitmap-layer), for G1.
- async-geotiff, [`GeoTIFF`](https://developmentseed.org/async-geotiff/latest/), the object `CogSource.level` holds.
