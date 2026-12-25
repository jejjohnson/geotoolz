# Geometry

Grid, projection and tiling operators, plus swath / sensor-geometry
corrections and image registration. Coregistration operators for
multi-source matchups live in the `geom.coregister` subnamespace
([below](#coregistration)).

- **Projection / resampling:** `Reproject`, `ReprojectLike`, `Resample`, `ResampleLike`, `Resize`
- **Shape:** `CropTo`, `CropToBounds`, `PadTo`
- **Tiling:** `Tile`, `SlidingWindow`, `Stitch`, `Mosaic`
- **Vector ↔ raster:** `Rasterize`, `RasterizeLike`, `Vectorize`
- **Vertical datum:** `ToEllipsoidal`: heights above a geoid to heights above the WGS84 ellipsoid
- **SAR terrain correction:** `TerrainCorrect`: a Sentinel-1 GRD scene in radar geometry to terrain-flattened γ⁰, the local incidence angle and a layover and shadow mask on a DEM's grid
- **Swath / sensor geometry:** `Georeference` (GLT), `SegmentStitch`, `BowtieCorrection`,
  `AntimeridianSplit`, `GeostationaryParallaxCorrect`
- **Sampling at points:** `interp_at` (function, under `jit` / `grad`), `InterpAt` (operator): H(x), a grid read at `GeoPoints`; `coordinate_plan`: H at fractional (row, col) the caller gives, with its adjoint
- **Registration:** `PhaseAlign` (phase cross-correlation), `OpticalFlowILK`, `OpticalFlowTVL1`
- **Diagnostic calculus:** `Gradient1D` / `2D` / `3D`, `Divergence1D` / `2D` / `3D`, `Curl2D` / `3D`, `Laplacian1D` / `2D` / `3D` (operators, on [gridax](https://github.com/jejjohnson/gridax)'s stencils)

## Projection operator choices

- `Reproject` changes CRS and optionally resolution, or warps onto a `target` grid. `engine="gdal"` (the default) runs georeader on NumPy; `engine="interp"` warps onto `target` on SciPy for a NumPy raster, and through a functax plan (the `[interp]` extra) for a JAX one, also under `jit`, with `nearest`, `bilinear`, `cubic` or `cubic_spline`.
- `ReprojectLike` matches another `GeoArray`'s CRS, transform, and shape.
- `ResampleLike` is the same grid-matching surface for resolution/alignment work where the CRS is already compatible.
- `CropToBounds` delegates to `georeader.read.read_from_bounds(..., boundless=False)`: the pixel window is rounded outward, so every pixel the bounds touch (even partially) is kept, and the result is clipped to the carrier.

## Vertical datum

`ToEllipsoidal` turns a DEM's orthometric heights H, above a geoid, into heights h above the WGS84 ellipsoid: h = H + N_g(λ, φ), with N_g the geoid undulation at each pixel centre, read through pyproj from PROJ's geoid grid.
The Copernicus DEM gives heights above EGM2008 (EPSG:3855), and SAR geometry needs them above the ellipsoid: N_g reaches tens of metres, and 47 m of height error moves a Sentinel-1 GRD pixel by about 74 m on the ground at 33° incidence.
The carrier names its geoid in `attrs["vertical"]`, a `geoarray.coords.Vertical` with `kind="height"` and a `datum` (`"EGM2008"` or `"EGM96"`); a DEM without one is refused, and the output's datum is `"WGS84"`.
PROJ must have the grid (`us_nga_egm08_25.tif` for EGM2008): install it with `projsync`, or turn on PROJ's network access with `PROJ_NETWORK=ON`. Without it PROJ would return the heights unchanged, so the operator raises.

```python
import numpy as np
from geoarray import GeoArray
from geoarray.coords import Vertical

import geoops as gz

# a Copernicus DEM tile: heights above EGM2008, 1 arc-second cells
egm2008 = Vertical(kind="height", units="m", positive="up", datum="EGM2008")
transform = (1 / 3600, 0.0, 12.0, 0.0, -1 / 3600, 55.0)
dem = GeoArray(
    np.full((3600, 3600), 25.0, dtype=np.float32),            # (3600, 3600) H, m
    transform, "EPSG:4326", dims="y x", attrs={"vertical": egm2008},
)
ellipsoidal = gz.geom.ToEllipsoidal()(dem)                    # (3600, 3600) h = H + N_g
assert ellipsoidal.attrs["vertical"].datum == "WGS84"
```

## Diagnostic calculus

The operators read the geometry from the carrier: they map pixel derivatives to the CRS's axes through the transform, and on a geographic CRS they use the CRS ellipsoid's radii, so horizontal results are per CRS unit (per metre on a geographic CRS).
Their stencils are gridax's `gridax.analysis.difference` and `adaptive_difference`.
For the same maths on bare NumPy or JAX arrays, inside a jitted cost for example, call gridax itself: those two functions along one axis (`step=`, or `coords=` for uneven levels), or `gridax.gradient`, `divergence`, `curl` and `laplacian` on a collocated grid such as `gridax.CartesianAGrid2D`.

Each name carries its dimension:

- the 2-D operators (`Gradient2D`, `Divergence2D`, `Curl2D`, `Laplacian2D`) work over `y x`;
- the 3-D ones (`Gradient3D`, `Divergence3D`, `Curl3D`, `Laplacian3D`) add the `level` dim, spaced by its `VerticalAxis` (depths, heights or pressures, unevenly spaced or not); `Gradient3D` and `Curl3D` return a `component` dim holding `(z, y, x)`;
- the 1-D ones (`Gradient1D`, `Divergence1D`, `Laplacian1D`) work along one dim named by `along`: `"x"` or `"y"` (on an axis-aligned grid), `"level"`, or `"time"` (per second, from the `TimeAxis`).

A curl needs two dimensions, so there is no `Curl1D`.

The calculus operators expect collocated fields, all on one grid of cell centres.
Ocean and atmosphere models often write staggered (Arakawa C-grid) output, with `u` on x-faces and `v` on y-faces.
Collocate such output in the model library before calling an operator here, for example with `gridax.interpolate`, or use gridax's own C-grid operators when you need model-grade differences.
xrtoolz follows the same rule (its decision D14).

Pick `nan_policy="adaptive"` when the field has a mask that matters, such as a coastline: each derivative then uses the widest stencil that fits on valid data, so the cells next to land keep a value and only the masked cells are `NaN`.
The default, `"propagate"`, uses the plain stencil, and a masked cell costs a halo of about `accuracy` cells.

```python
import gridax
import numpy as np
from geoarray import GeoArray
from gridax.analysis import difference

import geoops as gz

rows, cols = np.mgrid[0:7, 0:9] + 0.5
x, y = 10.0 * cols, -10.0 * rows                      # (7, 9) metres
transform = (10.0, 0.0, 0.0, 0.0, -10.0, 0.0)
u = GeoArray(-y, transform, "EPSG:32613", dims=("y", "x"))  # (7, 9) float64
v = GeoArray(x, transform, "EPSG:32613", dims=("y", "x"))   # (7, 9) float64
land = np.zeros((7, 9), dtype=bool)                   # (7, 9) bool, True drops
land[:, 4] = True

zeta = gz.Curl2D(nan_policy="adaptive")(u, v, land)     # (7, 9), 2.0 off the wall
div = gz.Divergence2D()(u, v)                           # (7, 9), 0.0 everywhere

# the same maths on bare arrays
grid = gridax.CartesianAGrid2D.from_affine(transform, shape=(7, 9))
same = gridax.curl(-y, x, grid)                       # (7, 9) ndarray, 2.0 everywhere
depth = np.array([0.0, 5.0, 15.0, 30.0])              # (4,) uneven levels, m
dtdz = difference(depth**2, coords=depth)             # (4,) per metre
```

## Sampling at points

`interp_at` reads a grid at the positions of a `geoarray.GeoPoints`: the
observation operator H(x) of data assimilation. Bilinear weights blend the
four pixels around each point (`InterpAt` declares it spatial, reach 1);
`"nearest"` reads one. A point off the grid or on nodata is NaN and
invalid, and a padded point gives 0, so a masked cost and its gradient do
not depend on the padding. It runs on NumPy and under `jax.jit` /
`jax.grad`; `InterpAt` is the same function as an operator, with the
points as its second input. It moved here from geoarray (GA-B6), which
keeps `geoarray.to_pixel` for the coordinate maths.
`InterpAt.plan(grid, points)` returns H as a functax plan, built once per grid and points: `plan.adjoint(r)` and `plan.operator().transpose()` send point residuals back onto the grid as Hᵀ r.
The plan is `functax.interp.Linear` or `Nearest` on the grid's `AffineGrid`, with `extent="cells"` and `boundary="edge"`, so H has a tested adjoint. The plan and JAX inputs need the `[interp]` extra. A NumPy grid at NumPy points is read with the same stencil in NumPy, without JAX.

## Geocoding with given coordinates

`coordinate_plan(source_shape, row, col)` builds the same kind of functax plan from fractional (row, col) positions on a source grid that the caller computes, for example the radar line and column of every DEM cell in SAR geocoding.
Pixel (i, j) has its centre at (i, j), so an integer position reads that pixel exactly, and a position is on the grid when it lies in [−½, H − ½] × [−½, W − ½].
`plan(y)` is H y on the flattened image, `(..., H·W) → (..., N)`, and `plan.adjoint(z)` is Hᵀ z, `(..., N) → (..., H·W)`: it spreads each point's value into the pixels it reads with the same weights, which is how terrain flattening sums the DEM facets' areas into radar pixels.
A point off the grid reads NaN forward and adds nothing to the adjoint.
On a JAX raster, `Reproject(engine="interp")` builds its plan with this function, from the target pixel centres mapped through the source transform.

```python
import numpy as np

import geoops as gz

image = np.arange(6.0).reshape(2, 3)                          # (2, 3) float64
row, col = np.array([0.0, 0.5]), np.array([1.0, 1.5])          # (2,) fractional pixels
plan = gz.geom.coordinate_plan(image.shape, row, col, scheme="linear")
values = plan(image.ravel())                                   # (2,) [1.0, 3.0]
spread = plan.adjoint(np.ones(2)).reshape(image.shape)         # (2, 3) Hᵀ 1
```

## SAR terrain correction

`TerrainCorrect(dem=..., annotation=..., calibration=...)` takes a Sentinel-1 GRD `GeoSwath` of digital numbers in radar geometry and returns a `GeoArray` on the DEM's grid with three bands: γ⁰_T, terrain-flattened by Small's area projection, the local incidence angle θ_loc in degrees, and the layover and shadow bitmask in ISCE3's convention (1 shadow, 2 layover, 3 both).
It composes `ToEllipsoidal`, geophysix's `geodetic_to_ecef`, radiomax's SAR geometry and `coordinate_plan`: the plan H reads the radar image at each DEM cell's line and column, its adjoint Hᵀ spreads each facet's area a cos θ_loc over the radar pixels to give A_γ, normalised by the facets' footprints spread the same way so the aliasing of the spreading cancels, and γ⁰_T = H(β⁰ A_β / A_γ), which is β⁰ tan θ on flat ground.
`flatten=False` returns σ⁰ geocoded instead, and `masks=False` drops the bitmask band.
Each DEM cell is split into facets no coarser than the radar grid (`upsample`), and the DEM needs a margin around the area wanted; the [recipe](../how-to/sar-terrain-correction.md) has the steps and the limits.

::: geoops.geom

## Coregistration

`geom.coregister` aligns one source onto another's support — the
coregistration callables for `geopatcher.matched.MatchedField`:
`RasterToRasterLike`, `RasterToPoints` / `PointsToRaster` (`[vector-cube]`
extra), `RasterToPointCloud` / `PointCloudToRaster`, `VectorToRasterAgg`, and
`SwathToGrid(target=grid)`, which grids a `GeoSwath` onto a `geoarray.Grid`
(pass `raster.grid` to match a raster). The IDW paths run on functax plans
(`[interp]` extra); `RasterToPointCloud(method="nearest")` finds its pixels by
index arithmetic and needs no extra.

::: geoops.geom.coregister
