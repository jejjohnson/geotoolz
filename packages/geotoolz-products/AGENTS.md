# geotoolz-products (`geoproducts`) — agent rules

Readers for Earth-observation products, each turning a mission's or
provider's files into the carrier its geometry needs. The root [`AGENTS.md`](../../AGENTS.md) applies too;
this file adds what is specific to the readers. geoops is never a
dependency, not even an extra: presets are plain data. georeader
is a base dependency used only internally, as an engine (map-coordinate
windows, reprojection, rasterize, `RasterioReader`): every public API takes
and returns `GeoArray` / `RasterSource`, never `GeoTensor` / `GeoData`.
Satpy is never a dependency — it may be read for reference, not imported.

## Which carrier

The geometry of what is read picks it (geostack `docs/design/products.md`,
PD-D2); the caller crosses lanes with geoarray's converters.

| What a read returns | Carrier | Base class |
|---|---|---|
| one acquisition on an affine grid | lazy `RasterSource`, read into `GeoArray` | `ProductReader` |
| one acquisition on 2-D latitude and longitude | `Scene` of a `GeoSwath` | none |
| a cube over time or levels; stations, profiles, along-track; an L2 file opened as it is | `xarray.Dataset` | `DataSource` |

## The reader contract

Every reader subclasses `ProductReader` (`_src/base.py`), which is a
`geoarray.RasterSource` (no georeader base class). Implement
`_read_window(window: PixelWindow) -> np.ndarray` (usually through
`_read_boundless`) and the metadata properties `_crs`, `_transform`,
`_shape`, `_dtype`, `_bands`, `_fill_value` (set explicitly), `_track`
(Track A: a clean affine grid; Track B: irregular geolocation). The base
class supplies the `RasterSource` surface — `grid`, `shape`, `dtype`,
`fill_value`, `attrs` (`band_names` + `_band_attrs()`),
`read_window(window, *, boundless=True)`, `load()` — plus `crs`,
`transform` (an `Affine`), `res`, `bounds`, `bands`, `dims`, `track` and
`read_from_bounds` / `read_from_center_coords` (georeader's window maths,
through `geoarray.interop.georeader.source_to_georeader`), all returning
`GeoArray`.

- Every reader declares a `ProductContract` (`_src/contracts.py`): as
  `contract` on the class, in the subpackage's `CONTRACTS` for a function, or
  through `level`, `stage` and `provider_level` of a `DatasetInfo`. The level
  is what the data holds, not the provider's label, which `provider_level`
  keeps. `tests/test_contracts.py` walks every reader, and each fixture's
  output is checked against its contract.
- `load` and `read_window` return a `GeoArray`, so a reader stays a
  `RasterSource`; `read_scene` wraps the read in a `Scene` from
  `_provenance()`.
- Call georeader only at the engine boundary:
  `from_georeader(read.read_from_bounds(source_to_georeader(src), ...))`.
- A georeader `GeoTensor` / `GeoData` passed in raises `TypeError` naming
  `from_georeader` / `source_from_georeader`: `_src/carrier.py`
  (`reject_georeader`, `require_source`).
- Lazy georeader readers a module opens (Carbon Mapper's `RasterioReader`)
  are handed out wrapped with `source_from_georeader`.

File formats (`geocloud.hdf`) and object storage come from geotoolz-cloud,
through each sensor's extra.

## A sensor subpackage

Copy the shape of `goes/` and `himawari/` (the most complete) or
`toy_sensor/` (the in-memory reference):

```
geoproducts/<sensor>/
├── __init__.py     # public surface + a docstring listing it
├── reader.py / l1b.py / l2.py   # Reader classes (ProductReader subclasses)
├── aws.py          # list / download from public buckets (via _src/s3.py)
├── constants.py    # BANDS table, flag codes, platform constants
├── data/           # packaged calibration tables (loaded via _src/constants.py)
├── recipes.py      # RGB recipes as data (_src/recipes.Recipe)
├── presets.py      # keyword arguments for geoops operators, as data
└── _src/           # format parsing private to this sensor
```

Heavy format dependencies sit behind a per-sensor extra (`[goes]` → h5py)
and are imported lazily.

## An archive provider

`cmems/`, `cds/`, `aemet/`, `gebco/` and `local/` subclass `DataSource`
(`_src/archive.py`): `list_datasets`, `describe`, `download` and `open`, which
returns an `xarray.Dataset`. The types of a request (`BBox`, `TimeRange`,
`Variable`, …) come from `geocontracts`; never define another. The facade is
`<provider>/__init__.py` and the code is in `<provider>/_src/`, with
`catalog.py` and `presets/` as data, `credentials.py` for the service's own
config file and `source.py` for the client.

- Every provider imports on a base install: xarray is imported under
  `TYPE_CHECKING` and through `require("xarray", ...)` in the function that
  needs it, and the client on first use.
- A new dataset gets a short name in `_src/catalog.py` (`CATALOG`).
- Downloads are kept with `_src/cache.py` (`GEOPRODUCTS_CACHE`).

## The shared reader toolkit — use it, extend it

Before writing any plumbing in a sensor package, use `geoproducts/_src/`;
if something is missing, add it there so the next reader gets it:

| Module | Use it for |
|---|---|
| `net.py` | HTTP API clients: retries, `Retry-After`, backoff, atomic writes of response chunks (`retrying`, `retry_after_seconds`, `stream_to_file`, `bearer_headers_for`); plain URL / object downloads go through `geocloud.files` |
| `s3.py` | public buckets without credentials (`list_objects`, `download_object`, `object_url`), unsigned through `geocloud.files` |
| `files.py` | atomic writes (`atomic_path`, `atomic_write_text`, `write_private_json`) |
| `credentials.py` | `~/.geoproducts/auth_<provider>.json` + env vars (`auth_path`, `read_json_config`, `jwt_expiry`); `find_credentials` is the one lookup (arguments, a path, environment, `.env`, config file) for a service with its own `key: value` file |
| `cache.py` | one file per archive request under `~/.cache/geoproducts` (`cache_path`) |
| `archive.py`, `catalog.py`, `request.py`, `station.py` | `DataSource`, the short names, and what an archive takes and describes |
| `query.py` | `boxes_of` and `single_box`: a `geocontracts.BBox` for an API that cannot cross the antimeridian |
| `hdf.py` | `PackedGridReader` (NetCDF-4 / HDF5 bands on one grid, local or remote); the CF decoders are `geocloud.hdf`'s, reached lazily as `hdf.attr(...)` so readers import on a base install |
| `geostationary.py` | the geostationary fixed grid (`FixedGrid`, `geos_crs`, `scan_angle_transform`, `on_earth`) |
| `stack.py` | several readers on one reference grid (`geoproducts.stack`) |
| `recipes.py` | `Recipe`, an RGB composite as data; `Recipe.kwargs` feeds `geoops.viz.RGBRecipe` |
| `constants.py` | lazy loaders for packaged CSV / JSON tables; `band_values` (one number per band from a `BANDS` table) |
| `extras.py` | `require` / `missing_extra` / `install_hint` for optional dependencies |
| `base.py` | `ProductReader`, `resolve_fill_value` |
| `contracts.py` | `ProductContract`; `imager_contract` for a geostationary imager's calibrations |
| `carrier.py` | `reject_georeader`, `require_source` (refuse georeader carriers at a public boundary) |

Object-store reads go through geotoolz-cloud (`geocloud.hdf.open_hdf5`,
`geocloud.files`, `geocloud.cog`), never a client of your own.

## Tests

- Run from this directory: `uv run pytest tests/goes -v`.
- Readers are tested on small synthetic files built in the tests, checked
  against an independent reference where one exists (rasterio / GDAL, or
  published values). georeader may be an oracle in tests (through
  `to_georeader` / `from_georeader`).
- Every reader is asserted to be a `geoarray.RasterSource`; inputs that
  accept a raster are tested to refuse a `GeoTensor`.
- `validation` marks the tests that need the network: those that download real
  public data run weekly, and those that also carry `live` call a real API that
  needs credentials and skip without them. `slow` is for long builds.
- Coverage gate: 80 %.
- Each reader gets a docs page under `docs/products/` with a typed,
  shape-annotated example.
