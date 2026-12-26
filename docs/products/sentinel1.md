# Sentinel-1 GRD

`geoproducts.sentinel1.read_grd` reads one polarisation of a Sentinel-1 Ground Range Detected (GRD) product, a `.SAFE` folder, into arrays, so that radiomax's SAR geometry and calibration run on it without parsing any XML.
It needs no extra: the XML is read with the standard library and the measurement GeoTIFF with rasterio, which georeader already brings.

## What is read

`read_grd(safe_path, pol="VV")` returns three things.

- An `S1Annotation`, from the product annotation: the orbit state vectors (time, ECEF position and velocity), the zero-Doppler time of the first and last lines and the line interval, the slant-range time of the first column and the range sampling interval, the ground-range pixel spacing, the slant-to-ground polynomial sets (azimuth time, r₀ and coefficients), and the geolocation grid's tie points (line, column, lat, lon, height, incidence angle, azimuth time and slant-range time). Every time is in float64 seconds from one `reference_time`, the UTC midnight before the first line, so differences keep sub-microsecond precision.
- A `geoarray.Scene`: which product and polarisation (`scene_id`), the UTC time of its first line (`time`) and the `sensor`. Its `data` is a `GeoSwath` of the digital numbers on `row col`, with lat and lon per pixel interpolated bilinearly from the tie points. Those positions are on the ellipsoid at the tie points' heights, not on the terrain. Zero DN is nodata.
- An `S1Calibration`: the σ⁰, β⁰ and γ⁰ tables and the thermal noise, each interpolated bilinearly from the product's sparse vectors to every pixel as float32. The noise is the range noise times the azimuth noise where the product has both (IPF 2.9 and later), and the range noise alone otherwise.

The files are found by the polarisation in their names, so ESA's long names and the short names some archives use (`iw-vv.xml`) both work.
Each per-pixel table is float32, so it takes H·W·4 bytes: 2.3 GB for a 22,541 by 25,900 IW scene. The interpolation runs a block of lines at a time into that output, and building one table peaked 0.16 GB above its output when measured on a 4,000 by 25,900 image. Lat and lon are float64, as `GeoSwath` stores them, so the outputs of a full scene (the DN, four tables, lat and lon) add up to about 20 GB.

## What is left to radiomax

Calibration is radiomax's: x = (DN / A)², with A the table for β⁰, σ⁰ or γ⁰.
Thermal-noise removal (η = N / A² in the same units), geocoding a DEM into radar geometry and terrain flattening are radiomax's too, and use the annotation's arrays.

```python
import numpy as np
import radiomax as rmx
from geoarray import GeoSwath

from geoproducts import sentinel1

annotation, scene, cal = sentinel1.read_grd("S1A_IW_GRDH_1SDV.SAFE", pol="VV")
swath: GeoSwath = scene.data                               # (N_l, N_j) uint16 DN, lat / lon per pixel
beta0 = rmx.sar.dn_to_backscatter(swath.data, cal.beta0)    # (N_l, N_j) float β⁰
t_last = annotation.first_line_time + annotation.azimuth_interval * (swath.shape[0] - 1)
positions: np.ndarray = annotation.orbit_position           # (vector, 3) ECEF, m
```
