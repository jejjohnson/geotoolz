# API reference

## `geocloud.store`

The process-wide client pool and test mounts.

::: geocloud.store.SUPPORTED_SCHEMES
::: geocloud.store.get_obstore
::: geocloud.store.object_key
::: geocloud.store.get_range_bytes
::: geocloud.store.local_path
::: geocloud.store.clear_obstore_pool
::: geocloud.store.set_obstore_pool_maxsize
::: geocloud.store.mount
::: geocloud.store.unmount

## `geocloud.files`

Whole-object verbs on the pool, cloud or local.

::: geocloud.files.ObjectInfo
::: geocloud.files.ls
::: geocloud.files.info
::: geocloud.files.exists
::: geocloud.files.read_bytes
::: geocloud.files.write_bytes
::: geocloud.files.open
::: geocloud.files.download
::: geocloud.files.upload
::: geocloud.files.copy
::: geocloud.files.sync
::: geocloud.files.rm
::: geocloud.files.sign

## `geocloud.hdf`

HDF5 / NetCDF / HDF4 from any location, and CF decoding.

::: geocloud.hdf.read_netcdf
::: geocloud.hdf.read_hdf
::: geocloud.hdf.open_hdf5
::: geocloud.hdf.PackedVariable
::: geocloud.hdf.attr
::: geocloud.hdf.scalar
::: geocloud.hdf.unpacked
::: geocloud.hdf.time_attr
::: geocloud.hdf.grid_variables
::: geocloud.hdf.fill_value_from_attrs
::: geocloud.hdf.affine_from_geotransform
::: geocloud.hdf.select_indexes
::: geocloud.hdf.read_indexes

## `geocloud.cache`

Complete local copies of remote objects.

::: geocloud.cache.localize
::: geocloud.cache.LocalCache
::: geocloud.cache.cache_key

## `geocloud.fs`

An fsspec filesystem on the pool (``[fsspec]`` extra).

::: geocloud.fs.filesystem
::: geocloud.fs.GeoCloudFileSystem

## `geocloud.icechunk`

Icechunk repositories by URI, with the registered credentials (``[icechunk]`` extra).

::: geocloud.icechunk.open_repo
::: geocloud.icechunk.virtual_container
::: geocloud.icechunk.merge_resolver
::: geocloud.icechunk.parse_uri
::: geocloud.icechunk.RepoRef
::: geocloud.icechunk.resolve
::: geocloud.icechunk.open_dataset

## `geocloud.credentials`

Credentials per store root, for the pool and GDAL.

::: geocloud.credentials.set_credentials
::: geocloud.credentials.remove_credentials
::: geocloud.credentials.credential_roots
::: geocloud.credentials.load_credentials
::: geocloud.credentials.credentials_path
::: geocloud.credentials.gdal_access
::: geocloud.credentials.GdalAccess
::: geocloud.credentials.redact

## `geocloud.cog`

COG reads (`[cog]` extra) and the validated COG writer.

::: geocloud.cog.CogSource
::: geocloud.cog.CogDomain
::: geocloud.cog.AsyncCogReader
::: geocloud.cog.read_from_window
::: geocloud.cog.read_from_bounds
::: geocloud.cog.read_from_polygon
::: geocloud.cog.read_from_center_coords
::: geocloud.cog.read_reproject
::: geocloud.cog.read_reproject_like
::: geocloud.cog.read_to_crs
::: geocloud.cog.read_from_tile
::: geocloud.cog.write_cog
