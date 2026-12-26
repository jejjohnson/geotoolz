# EMIT L1B

`geoproducts.emit.read_l1b` reads one EMIT L1B radiance granule into a `geoarray.Scene` in sensor geometry: rows along track, columns across, lat and lon per pixel, nothing resampled.
The methane matched filter runs on this swath, column by column along the detector, and only its outputs are orthorectified, so the reader carries EMIT's geometric lookup table (GLT) instead of applying it.
It needs the `[emit]` extra (geotoolz-cloud with h5py, xarray and dask), and reads the files through `geocloud.hdf`: a local path, or any URI geocloud reads, in byte ranges.

## What is read

`read_l1b(radiance, loc=None, obs=None, bands=None)` returns a `Scene`: the granule's name (`scene_id`), its start in UTC (`time`), `sensor="EMIT"`, and `data`, a `GeoSwath["band row col"]` with

- the radiance `(C, H, W)` as float32 in µW cm⁻² sr⁻¹ nm⁻¹ (converted when the file states other units, and refused when they are not known), with EMIT's −9999 kept as the carrier's `fill_value` (not NaN);
- a `SpectralAxis` with band names `B001`… (the band's position in the file), its centres and its FWHM in nm, which `attrs["wavelengths"]` and `attrs["fwhm"]` repeat;
- lat and lon per pixel, from the LOC file when `loc=` is given and from the RAD file's `location` group otherwise;
- `attrs["glt"]`, a `GeoArray` `(2, H_g, W_g)` int32 of `glt_x` then `glt_y` on the map grid they index (`attrs["glt_transform"]`, `attrs["glt_crs"]`), as stored: 1-based, with 0 for no pixel;
- `attrs["granule_id"]` (the file name's stem) and `attrs["acquired_at"]` (`time_coverage_start` as a UTC `datetime`);

With `obs=`, the scene's `geometry` is a `GeoSwath` `(4, H, W)` in degrees on the same lat and lon, labelled `sza`, `saa`, `vza` and `vaa` (read from the OBS bands whose labels start "To-sun zenith", "To-sun azimuth", "To-sensor zenith" and "To-sensor azimuth").

The GLT maps a map cell (i, j) to the swath pixel (r, s) = (glt_y(i, j) − 1, glt_x(i, j) − 1).

## Bands and laziness

`bands=` takes band positions (a slice or a list of ints) or a `(low, high)` tuple, a wavelength window in nm with both ends included.
A `GeoSwath` holds NumPy or JAX data, so the lazy form of a granule is `open_l1b`, which returns the same content as an xarray `Dataset` of dask arrays; each block is read through `geocloud.hdf.open_hdf5` when it is computed.
Both select the bands before anything is read, so a CH₄ window of 2,100 to 2,450 nm reads about 50 of the 285 bands of a granule (about 1.8 GB of float32 radiance in full).

```python
from geoarray import GeoArray, Scene

from geoproducts import emit

scene: Scene = emit.read_l1b(
    "EMIT_L1B_RAD_001_20261014T171512_2428711_004.nc",
    loc="EMIT_L1B_LOC_001_20261014T171512_2428711_004.nc",
    bands=(2100.0, 2450.0),
)                                                  # scene.data: (C, H, W) float32, C ≈ 50
assert emit.CONTRACTS["read_l1b"].check(scene).errors() == []
glt: GeoArray = scene.data.attrs["glt"]            # (2, H_g, W_g) int32, 1-based
centres: tuple[float, ...] = scene.data.coords[0].wavelength_nm  # (C,) nm

lazy = emit.open_l1b(
    "EMIT_L1B_RAD_001_20261014T171512_2428711_004.nc", bands=(2100.0, 2450.0)
)                                                  # Dataset, dask-backed
first_rows = lazy["radiance"].isel(row=slice(0, 64)).load()  # (C, 64, W)
```

## Not done here

Orthorectification is left to the caller, who applies the GLT carried here to the swath or to an output computed on it.
`attrs["fwhm"]` is not one of geoarray's per-band attrs keys, so a later band selection on the swath slices the `SpectralAxis` but leaves `attrs["fwhm"]` whole; read the FWHM from `scene.data.coords[0].fwhm_nm` after selecting bands.
