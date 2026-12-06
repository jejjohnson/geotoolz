# SAR terrain correction

Turn a Sentinel-1 GRD scene and a DEM into terrain-flattened γ⁰, the local incidence angle and a layover and shadow mask on the DEM's grid, with one operator, `gz.geom.TerrainCorrect`.
The design behind it is the SAR geocoding page in geostack (`docs/design/sar_geocoding.md`, §8 to §10).

## What it does

A GRD image lives in radar geometry: lines along the track, columns in ground range on the ellipsoid.
Mountains move in that geometry (a 47 m height error alone moves a pixel by several columns), and a slope facing the radar is brighter than flat ground for the same surface, because it shows the radar more area.
`TerrainCorrect` fixes both, one DEM cell at a time:

1. The DEM's heights become ellipsoidal (`ToEllipsoidal`), and each cell's centre an Earth-fixed position P.
2. radiomax solves the zero-Doppler condition for each P and gives its radar line and column; `coordinate_plan` turns those into the plan H that reads the radar image at every DEM cell.
3. Each DEM cell is a facet (its corners are the means of the cells that share them). radiomax gives its area a and local incidence θ_loc, so the area it shows the radar is a cos θ_loc, and none in shadow.
4. The adjoint Hᵀ spreads those areas over the radar pixels, giving A_γ, the area each radar pixel actually sees. γ⁰_T = H(β⁰ A_β / A_γ), with A_β the radar pixel's own area; on flat ground it is β⁰ tan θ.
5. Shadow and layover come from profiles along each radar line: the swath's ground positions, the DEM's height there, and each sample's slant range and look angle. The flagged samples mark the radar pixels they are imaged into, and the DEM cells read those through H.

The output's bands are `gamma0` (or `sigma0` with `flatten=False`), `local_incidence` in degrees and `layover_shadow_mask` (0 clear, 1 shadow, 2 layover, 3 both, as OPERA's RTC mask), with NaN as the fill.

## Correct a scene

```python
import geoproducts
from geoarray import GeoArray
from geoarray.coords import Vertical

import geoops as gz

# the scene: geometry records, DN in radar geometry, calibration tables
annotation, swath, calibration = geoproducts.sentinel1.read_grd(
    "S1A_IW_GRDH_1SDV_20240601T053522_20240601T053547_054123_069456_ABCD.SAFE", pol="VV"
)                                                              # swath: (N_ℓ, N_j) uint16 DN

# a Copernicus DEM tile over the area, heights above EGM2008, with a margin
dem: GeoArray = gz.io.ReadBounds(
    src="Copernicus_DSM_COG_10_N46_00_E010_00_DEM.tif",
    bounds=(10.0, 46.0, 11.0, 47.0),
    crs="EPSG:4326",
)()                                                            # (1, 3600, 3600) float32 H, m
egm2008 = Vertical(kind="height", units="m", positive="up", datum="EGM2008")
dem = dem.with_attrs(vertical=egm2008)

correct = gz.geom.TerrainCorrect(dem=dem, annotation=annotation, calibration=calibration)
out: GeoArray = correct(swath)                                 # (3, 3600, 3600) float64
gamma0 = out.data[0]                                           # (3600, 3600) γ⁰_T
mask = out.data[2]                                             # (3600, 3600) 0 to 3
```

`ToEllipsoidal` runs inside, so PROJ needs the EGM2008 grid (see [Geometry](https://jejjohnson.github.io/geotoolz/reference/operators/api/geom/)); a DEM already labelled `datum="WGS84"` is used as it is.

## Choose the DEM

- **Finer than the radar grid.** A radar pixel that no DEM cell falls into has no area A_γ, and γ⁰_T is NaN around it. On a synthetic flat scene with 30 m radar pixels, a DEM of about 11 m gave γ⁰_T within 4.9 % of β⁰ tan θ away from its edges, and one of about 5.6 m within 1.4 %; upsample a coarse DEM first (`gz.geom.Resample`).
- **With a margin.** Radar pixels at the edge of the DEM's footprint collect area only from inside it, so γ⁰_T is too high in the outermost cells, and a shadow cast by terrain off the DEM, nearer the sensor, is not seen. Read the DEM a little larger than the area wanted and crop the output.
- **One tile at a time for a full scene.** Only the radar window the DEM covers is read, but every array over the DEM cells is float64 and held at once. Correct a scene DEM tile by DEM tile, each with its margin, and mosaic the cropped tiles (`gz.geom.Mosaic`).

## What it leaves out

- Thermal-noise removal: subtract the noise before calibration if the scene needs it.
- Sentinel-1's sub-pixel corrections (bistatic delay, the Doppler shift of the range, solid Earth tides) and precise orbit files: the annotation's state vectors are used.
- Speckle filtering and multilooking: run them on the output (`gz.restore`, `gz.geom.Resize`).
