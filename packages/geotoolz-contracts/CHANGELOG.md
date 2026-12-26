# Changelog

## [0.2.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-contracts-v0.1.0...geotoolz-contracts-v0.2.0) (2026-12-26)


### ⚠ BREAKING CHANGES

* **products:** emit.read_l1b and the second item of sentinel1.read_grd are now a geoarray.Scene. The GeoSwath they returned is scene.data, and EMIT's attrs["angles"] is scene.geometry, labelled sza, saa, vza and vaa.

### Features

* **products:** declare what every product holds, and read scenes as a Scene ([#1049](https://github.com/jejjohnson/geotoolz/issues/1049)) ([2a8ba52](https://github.com/jejjohnson/geotoolz/commit/2a8ba525dc35e2588a1e28b6fb4287135493c696))


### Bug Fixes

* **products:** state GLORYS temperature as potential temperature in Celsius ([#1051](https://github.com/jejjohnson/geotoolz/issues/1051)) ([265c39e](https://github.com/jejjohnson/geotoolz/commit/265c39ec1502ec804a6d087095cf4e92091e6075))
* **products:** use the names Copernicus Marine gives its datasets ([#1052](https://github.com/jejjohnson/geotoolz/issues/1052)) ([1696459](https://github.com/jejjohnson/geotoolz/commit/16964597d9ba343df35472f58b05fc9f07c9b931))

## 0.1.0 (2026-12-25)


### ⚠ BREAKING CHANGES

* **products:** Carbon Mapper functions take `bbox=BBox` and `time=TimeRange` (also `published_at`, `created_at`, `modified_at`) in place of tuples and RFC 3339 strings; `goes.aws.list_files` and `himawari.aws.list_segments` / `list_l2` take `time=TimeRange` in place of `start` and `end`; `read_window` of the Carbon Mapper rasters takes `bbox`. An explicit credentials `path` is now read before the environment for CMEMS and AEMET, as it was for CDS.
* **contracts:** `xrproducts.types` is gone and `xrproducts` no longer re-exports its names: import them from `geocontracts` (`Request`, `Station` and `StationCollection` stay in `xrproducts`). The functions of `xrops.cf` are in `geocontracts.cf`; its operators stay. `xrops.ocn.validate_ssh` and `validate_velocity` are gone: use `ValidateSSH` and `ValidateVelocity`, which now write the registry's attributes, so the standard names become `sea_surface_height_above_geoid`, `eastward_sea_water_velocity` and `northward_sea_water_velocity`.

### Features

* **contracts:** add geotoolz-contracts, the types readers and operators share ([#953](https://github.com/jejjohnson/geotoolz/issues/953)) ([829e5ab](https://github.com/jejjohnson/geotoolz/commit/829e5ab28c6156093bb18ce6cc39ffaf4b20aa36))
* **products:** read a box of GEBCO or ETOPO bathymetry ([#963](https://github.com/jejjohnson/geotoolz/issues/963)) ([2378b9b](https://github.com/jejjohnson/geotoolz/commit/2378b9b4d3b369f05d58b73fc5021f49efe774fa)), refs [#730](https://github.com/jejjohnson/geotoolz/issues/730) [#729](https://github.com/jejjohnson/geotoolz/issues/729)
* **products:** read ERA5 surface stresses and heat fluxes, monthly means included ([#962](https://github.com/jejjohnson/geotoolz/issues/962)) ([edbca2a](https://github.com/jejjohnson/geotoolz/commit/edbca2aa72ff6dcfd2215c341eae957f20766742)), refs [#731](https://github.com/jejjohnson/geotoolz/issues/731)
* **xrops:** build, check and read a basin bundle ([#965](https://github.com/jejjohnson/geotoolz/issues/965)) ([8ddb0f9](https://github.com/jejjohnson/geotoolz/commit/8ddb0f9918ce61ad4fe56f25c27c3dc2caa68621)), refs [#734](https://github.com/jejjohnson/geotoolz/issues/734)


### Code Refactoring

* **products:** one bounding box, time window and credentials lookup in every reader ([#959](https://github.com/jejjohnson/geotoolz/issues/959)) ([fde61c0](https://github.com/jejjohnson/geotoolz/commit/fde61c09bc2f01ec416f703c8f78e8ec9d39fcbb)), refs [#955](https://github.com/jejjohnson/geotoolz/issues/955)

## Changelog
