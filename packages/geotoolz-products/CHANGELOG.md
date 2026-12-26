# Changelog

## [0.9.1](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.9.0...geotoolz-products-v0.9.1) (2026-12-26)


### Bug Fixes

* **deps:** install a release from another project without overrides ([#1053](https://github.com/jejjohnson/geotoolz/issues/1053)) ([4c90993](https://github.com/jejjohnson/geotoolz/commit/4c90993c580fa8f8cfe4dbc75898fcc0ffcf766d))

## [0.9.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.8.0...geotoolz-products-v0.9.0) (2026-12-26)


### ⚠ BREAKING CHANGES

* **products:** emit.read_l1b and the second item of sentinel1.read_grd are now a geoarray.Scene. The GeoSwath they returned is scene.data, and EMIT's attrs["angles"] is scene.geometry, labelled sza, saa, vza and vaa.

### Features

* **products:** declare what every product holds, and read scenes as a Scene ([#1049](https://github.com/jejjohnson/geotoolz/issues/1049)) ([2a8ba52](https://github.com/jejjohnson/geotoolz/commit/2a8ba525dc35e2588a1e28b6fb4287135493c696))


### Bug Fixes

* **products:** state GLORYS temperature as potential temperature in Celsius ([#1051](https://github.com/jejjohnson/geotoolz/issues/1051)) ([265c39e](https://github.com/jejjohnson/geotoolz/commit/265c39ec1502ec804a6d087095cf4e92091e6075))
* **products:** use the names Copernicus Marine gives its datasets ([#1052](https://github.com/jejjohnson/geotoolz/issues/1052)) ([1696459](https://github.com/jejjohnson/geotoolz/commit/16964597d9ba343df35472f58b05fc9f07c9b931))

## [0.8.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.7.1...geotoolz-products-v0.8.0) (2026-12-25)


### ⚠ BREAKING CHANGES

* **products:** Carbon Mapper functions take `bbox=BBox` and `time=TimeRange` (also `published_at`, `created_at`, `modified_at`) in place of tuples and RFC 3339 strings; `goes.aws.list_files` and `himawari.aws.list_segments` / `list_l2` take `time=TimeRange` in place of `start` and `end`; `read_window` of the Carbon Mapper rasters takes `bbox`. An explicit credentials `path` is now read before the environment for CMEMS and AEMET, as it was for CDS.
* **products:** the distribution xrtoolz-products and the import xrproducts are gone, with no alias. A provider's names are in its subpackage (xrproducts.CDSSource is geoproducts.cds.CDSSource) and the shared ones in geoproducts; the extras keep their names on geotoolz-products. The cache moves from ~/.cache/xrproducts and XRPRODUCTS_CACHE to ~/.cache/geoproducts and GEOPRODUCTS_CACHE, so cached files are downloaded again once.
* **products:** the preset factories and `geotoolz-products[operators]` (and `geotoolz[operators]`) are gone. Build the operator from the data: `goes.TrueColor()` is `gz.viz.RGBRecipe(**goes.recipes.TRUE_COLOR.kwargs)`, `goes.NDVI()` is `gz.indices.NDVI(**goes.presets.NDVI)`, `SyntheticGreen()` and `HybridGreen()` are `gz.spectral.BandMath(**...presets.SYNTHETIC_GREEN)` and `HYBRID_GREEN`, `MaskClouds(conservative=True)` is `gz.qa.MaskClouds(**...presets.MASK_CLOUDS_CONSERVATIVE)`, and `ParallaxCorrect(...)` is `gz.geom.GeostationaryParallaxCorrect(**...presets.PARALLAX, ...)`.

### Features

* **products:** add geoproducts.emit.read_l1b, which reads an EMIT L1B radiance granule as a swath in sensor geometry ([#879](https://github.com/jejjohnson/geotoolz/issues/879)) ([189d239](https://github.com/jejjohnson/geotoolz/commit/189d239ed3e022c33ed740b0ab61eb77e9bc91a4)), refs [#874](https://github.com/jejjohnson/geotoolz/issues/874)
* **products:** add geoproducts.sentinel1, a Sentinel-1 GRD SAFE reader ([#869](https://github.com/jejjohnson/geotoolz/issues/869)) ([354fac5](https://github.com/jejjohnson/geotoolz/commit/354fac51f5f32eb874a286c264ba00bf58420feb))
* **products:** fold xrproducts into geoproducts ([#956](https://github.com/jejjohnson/geotoolz/issues/956)) ([ea7da29](https://github.com/jejjohnson/geotoolz/commit/ea7da29a4b26a96df90f87abdd5c23804af695fd))
* **products:** open the EMIT L2A mask and make orthorectify public ([#985](https://github.com/jejjohnson/geotoolz/issues/985)) ([93775f4](https://github.com/jejjohnson/geotoolz/commit/93775f4649ab30ab1bc99aa07317dd52a31e8f62)), refs [#818](https://github.com/jejjohnson/geotoolz/issues/818)
* **products:** read a box of GEBCO or ETOPO bathymetry ([#963](https://github.com/jejjohnson/geotoolz/issues/963)) ([2378b9b](https://github.com/jejjohnson/geotoolz/commit/2378b9b4d3b369f05d58b73fc5021f49efe774fa)), refs [#730](https://github.com/jejjohnson/geotoolz/issues/730) [#729](https://github.com/jejjohnson/geotoolz/issues/729)
* **products:** read ERA5 surface stresses and heat fluxes, monthly means included ([#962](https://github.com/jejjohnson/geotoolz/issues/962)) ([edbca2a](https://github.com/jejjohnson/geotoolz/commit/edbca2aa72ff6dcfd2215c341eae957f20766742)), refs [#731](https://github.com/jejjohnson/geotoolz/issues/731)
* **xrops:** build, check and read a basin bundle ([#965](https://github.com/jejjohnson/geotoolz/issues/965)) ([8ddb0f9](https://github.com/jejjohnson/geotoolz/commit/8ddb0f9918ce61ad4fe56f25c27c3dc2caa68621)), refs [#734](https://github.com/jejjohnson/geotoolz/issues/734)
* **xrops:** read GDP and Copernicus drifters as trajectory Datasets ([#997](https://github.com/jejjohnson/geotoolz/issues/997)) ([be77ec5](https://github.com/jejjohnson/geotoolz/commit/be77ec595122997dfadf92866f2135e49fe3a943)), refs [#701](https://github.com/jejjohnson/geotoolz/issues/701)


### Code Refactoring

* **products:** one bounding box, time window and credentials lookup in every reader ([#959](https://github.com/jejjohnson/geotoolz/issues/959)) ([fde61c0](https://github.com/jejjohnson/geotoolz/commit/fde61c09bc2f01ec416f703c8f78e8ec9d39fcbb)), refs [#955](https://github.com/jejjohnson/geotoolz/issues/955)
* **products:** sensor presets become plain data; drop the [operators] extra ([#952](https://github.com/jejjohnson/geotoolz/issues/952)) ([9766eaa](https://github.com/jejjohnson/geotoolz/commit/9766eaa8049b57c432bf1803991e698963b805eb))

## [0.7.1](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.7.0...geotoolz-products-v0.7.1) (2026-10-27)


### Features

* **products:** readers name their dims; a toy GeoSwath reader ([#573](https://github.com/jejjohnson/geotoolz/issues/573)) ([a87a7e6](https://github.com/jejjohnson/geotoolz/commit/a87a7e6987c903cd41f7baa958f32cc1cff6f625))

## [0.7.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.6.0...geotoolz-products-v0.7.0) (2026-10-24)


### ⚠ BREAKING CHANGES

* **array:** geotoolz-array 0.3.0 stores dims and coordinates. Building a GeoArray without dims=, per-band names in attrs, stack() and expand_dims() without a dim name, and GeoArray[np.ndarray] are deprecated and removed in 0.4.0.
* **array:** GeoArray's dims are stored. Construction without dims is deprecated and removed in 0.4.0; geoarray.stack without dim= is deprecated; geoarray.combine is pipekit_array.combine.

### Features

* **array:** store dims and coordinates on GeoArray and register its pipekit adapter ([#546](https://github.com/jejjohnson/geotoolz/issues/546)) ([8480596](https://github.com/jejjohnson/geotoolz/commit/84805969f6e633299ef0b447a10578f6af993628))


### Miscellaneous

* **array:** read 0.2 band_names into a SpectralAxis, toward geotoolz-array 0.3.0 ([#552](https://github.com/jejjohnson/geotoolz/issues/552)) ([7b1a091](https://github.com/jejjohnson/geotoolz/commit/7b1a0919c6c646cdd660cc8801316255382a5992))

## [0.6.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.5.0...geotoolz-products-v0.6.0) (2026-10-19)


### ⚠ BREAKING CHANGES

* **geotoolz:** geotoolz installs a stack whose public APIs take and return geoarray.GeoArray and geoarray.RasterSource; a georeader GeoTensor or reader is refused with a TypeError naming from_georeader / source_from_georeader.
* **products:** readers return geoarray.GeoArray and are geoarray.RasterSources, not georeader GeoData; read_from_window(Window) is read_window(PixelWindow); fill_value_default is fill_value; load(boundless=) is load(); CMSourceRaster.from_geodata is from_source.

### Features

* **geotoolz:** describe the stack on geoarray.GeoArray and require the GeoArray releases ([#507](https://github.com/jejjohnson/geotoolz/issues/507)) ([336156d](https://github.com/jejjohnson/geotoolz/commit/336156da80925020cfc2247692ba9674dc0b5cd7))
* **products:** readers are geoarray RasterSources that read GeoArray ([#504](https://github.com/jejjohnson/geotoolz/issues/504)) ([d600e4c](https://github.com/jejjohnson/geotoolz/commit/d600e4c2f831962604942691070979c5a0ea3ef3))

## [0.5.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.4.2...geotoolz-products-v0.5.0) (2026-10-17)


### ⚠ BREAKING CHANGES

* `import geotoolz` no longer provides the operators. Use `import geoops` (distribution `geotoolz-ops`). `pip install geotoolz` now installs the whole stack.

### Bug Fixes

* **build:** ship a LICENSE in each package so it builds ([#491](https://github.com/jejjohnson/geotoolz/issues/491)) ([48a705a](https://github.com/jejjohnson/geotoolz/commit/48a705a382a53ec0125c52817f3b4f29353de2aa))


### Code Refactoring

* rename the operator package to geotoolz-ops (import geoops) ([#489](https://github.com/jejjohnson/geotoolz/issues/489)) ([278b8af](https://github.com/jejjohnson/geotoolz/commit/278b8afbc675b9e082ac75488200a4729da38097))

## [0.4.2](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.4.1...geotoolz-products-v0.4.2) (2026-10-12)


### Bug Fixes

* **deps:** require geotoolz-cloud&gt;=0.4.1 wherever it is an extra ([#478](https://github.com/jejjohnson/geotoolz/issues/478)) ([3f958b2](https://github.com/jejjohnson/geotoolz/commit/3f958b20de390fc1161c8d5ff1a2c9c2998db25b)), closes [#474](https://github.com/jejjohnson/geotoolz/issues/474)

## [0.4.1](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.4.0...geotoolz-products-v0.4.1) (2026-10-12)


### Bug Fixes

* **cloud:** retry S3's spurious NoSuchBucket in every geocloud store call ([#471](https://github.com/jejjohnson/geotoolz/issues/471)) ([f1ffa76](https://github.com/jejjohnson/geotoolz/commit/f1ffa7697a0db7406d6b7f8f1cf2ded41328f7e3))
* **products:** place GOES L2 grids by their image bounds, not by x[0] / y[0] ([#470](https://github.com/jejjohnson/geotoolz/issues/470)) ([fe970a3](https://github.com/jejjohnson/geotoolz/commit/fe970a306436dad1c3c0f9c8d2e412f08ca36ae5))

## [0.4.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.3.0...geotoolz-products-v0.4.0) (2026-10-09)


### ⚠ BREAKING CHANGES

* **products:** geotoolz-products drops ProductReader.set_obstore_client, obstore_client and _read_bytes, and its [obstore] extra.
* **cloud:** geotoolz.io no longer exports select_indexes, read_indexes, fill_value_from_attrs or affine_from_geotransform (they are geocloud.hdf's, and raise ValueError rather than GeoToolzIOError). gz.io.WriteCOG takes write_cog's options (compress, level, predictor, blocksize, overviews, resampling, nodata, descriptions, tags, creation_options) instead of a rasterio profile, and needs the new geotoolz [cloud] extra; geotoolz's [hdf5] / [hdf4] / [netcdf] extras now install geotoolz-cloud with that backend. geoproducts' [goes] / [himawari] extras install geotoolz-cloud[hdf5] in place of h5py.

### Features

* **cloud:** geocloud.hdf — the stack's HDF5 / NetCDF / HDF4 readers; gz.io and the product readers build on it ([#458](https://github.com/jejjohnson/geotoolz/issues/458)) ([5396274](https://github.com/jejjohnson/geotoolz/commit/539627449a3901c3c17e9ace74ba1ea09d529359))


### Code Refactoring

* **products:** drop the dead ProductReader byte path; cloud writes and atomic downloads ([#459](https://github.com/jejjohnson/geotoolz/issues/459)) ([903ced0](https://github.com/jejjohnson/geotoolz/commit/903ced0adaa68078d3a207dfe9c8ba2d5086467f))

## [0.3.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.2.1...geotoolz-products-v0.3.0) (2026-10-08)


### ⚠ BREAKING CHANGES

* geocatalog.staging.stage() needs the [cloud] extra (geotoolz-cloud) for remote URIs instead of [fsspec]. goes.aws / himawari.aws need geotoolz-cloud (the [goes] / [himawari] / [obstore] extras) and raise obstore errors (FileNotFoundError for a missing key) instead of urllib.error.URLError.

### Features

* **cloud:** add geocloud.files — list, read, write, move and sign objects by uri ([#441](https://github.com/jejjohnson/geotoolz/issues/441)) ([a6a4371](https://github.com/jejjohnson/geotoolz/commit/a6a437110e30b6f5c66abcdaeffe6abbf4afd57f))


### Code Refactoring

* download through geocloud.files in catalog staging and the NOAA bucket helpers ([#443](https://github.com/jejjohnson/geotoolz/issues/443)) ([1450117](https://github.com/jejjohnson/geotoolz/commit/14501176866ff3003405cebffc45b99d7758f9a7))

## [0.2.1](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.2.0...geotoolz-products-v0.2.1) (2026-10-08)


### Features

* **agents:** agent rules, contracts, capability index, recipe skills and a downstream plugin ([#436](https://github.com/jejjohnson/geotoolz/issues/436)) ([b11e390](https://github.com/jejjohnson/geotoolz/commit/b11e390c24de0d0c29d1c3ee8c1f9bb6681bbc15))

## [0.2.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.1.1...geotoolz-products-v0.2.0) (2026-10-08)


### ⚠ BREAKING CHANGES

* **patcher:** no aliases are kept. The prefixed axis names (SpatialHann, TemporalMean, ...) and the root re-exports of axes, runners, hooks and caches are gone; geopatcher.time is geopatcher.temporal; geopatcher.objstore / geopatcher.cog become geocloud.store / geocloud.cog; geopatcher.runners / dask / jax / hooks fold into geopatcher.run and geopatcher.observe; ObstoreCogField becomes geopatcher.fields.CogField; the patcher extras obstore / obstore-cog are replaced by [cog]; and geotoolz-catalog[obstore] is removed (install geotoolz-cloud). Saved config envelopes that use the old class names must be regenerated.

### Code Refactoring

* **patcher:** organise geopatcher by task and split object storage into geotoolz-cloud ([#431](https://github.com/jejjohnson/geotoolz/issues/431)) ([a7a4d6e](https://github.com/jejjohnson/geotoolz/commit/a7a4d6e4fbec075260f8f4a9fd371a791ff13b30))

## [0.1.1](https://github.com/jejjohnson/geotoolz/compare/geotoolz-products-v0.1.0...geotoolz-products-v0.1.1) (2026-10-08)


### Features

* **products:** add the GOES-R ABI reader — L1b, L2 products, channel stacking and RGB recipes ([#426](https://github.com/jejjohnson/geotoolz/issues/426)) ([d54bbbf](https://github.com/jejjohnson/geotoolz/commit/d54bbbf616b74d0b26c26209c98e80cd4a022580))
* **products:** add the Himawari AHI reader — native HSD decoding, L2 cloud products, NOAA buckets and RGB recipes ([#430](https://github.com/jejjohnson/geotoolz/issues/430)) ([6153c98](https://github.com/jejjohnson/geotoolz/commit/6153c98f37d53b7e00b92f378bfa8d472ea327de))

## 0.1.0 (2026-10-08)


### ⚠ BREAKING CHANGES

* **products:** geotoolz no longer ships `geotoolz.readers`, the top-level `geotoolz.SensorReader` / `geotoolz.readers` names, or the `[obstore]` extra (it only served the readers). Install `geotoolz-products` and import from `geoproducts`; use `geotoolz-products[obstore]` for pooled cloud reads. No compatibility shims, per the repo's removal policy.

### Features

* **products:** add geotoolz-products (geoproducts) and move the readers out of geotoolz ([#420](https://github.com/jejjohnson/geotoolz/issues/420)) ([c5e1a10](https://github.com/jejjohnson/geotoolz/commit/c5e1a1017ac410dcd08dee3e699e3a3d198b9e52))
* **products:** add the Carbon Mapper reader as geoproducts.carbonmapper ([#421](https://github.com/jejjohnson/geotoolz/issues/421)) ([256d6bf](https://github.com/jejjohnson/geotoolz/commit/256d6bfb82c04f58185a70698b6bf4d80c9f467a))
