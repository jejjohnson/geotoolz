# The basin bundle

A regional ocean model needs three things before it can run: the depth of its sea floor, which cells are ocean, and the wind and heat that force it. The basin bundle is one Zarr store with all three, on the model's own grid. `xrops.ocn.build_basin_bundle` writes it, and [sesmax-ocean](https://github.com/jejjohnson/sesmax) is its first reader.

```text
 GEBCO, 460 m ──▶ mean depth of each cell ──▶ clean coast ──┬──▶ bathymetry, mask
                                                            │
 ERA5, 0.25° ───▶ fill land from the sea ──▶ interpolate ───┴──▶ tau_x, tau_y, heat
                                              0 on land
```

## Layout, version 1

Every variable is on `(y, x)`, south to north and west to east, without ghost cells and without staggering: a value belongs to the middle of its cell.

| Variable | Type | Units | Meaning |
|---|---|---|---|
| `bathymetry` | float32 | m | depth, positive down; above 0 in the ocean and 0 on land |
| `mask` | int8 | 1 | 1 in the ocean, 0 on land |
| `tau_x`, `tau_y` | float32 | Pa | wind stress on the ocean, eastward and northward; 0 on land |
| `heat` | float32 | W m⁻² | net heat flux, positive into the ocean; 0 on land |

| Coordinate | On | Units | When |
|---|---|---|---|
| `lon`, `lat` | `(y, x)` | degrees | always |
| `x`, `y` | their own dimension | m from the south-west corner | `geometry_kind` is `real_basin` |

| Attribute | Meaning |
|---|---|
| `basin_layout_version` | the version of this layout |
| `basin_name` | `"gulf_stream"`, … |
| `geometry_kind` | `"real_basin"`: cells uniform in metres on a Mercator map. `"spherical_cap"`: cells uniform in degrees on a band of the globe |
| `lon_bounds`, `lat_bounds` | outer edges of the grid, degrees |
| `Lx_m`, `Ly_m`, `ref_lat_deg`, `projection` | sides of the domain and latitude of true scale (`real_basin` only) |
| `f0`, `beta` | Coriolis parameter and its gradient at `ref_lat_deg` (`real_basin` only) |
| `source`, `history`, `elevation_sha256` | which release and which forcing, the options used, and the checksum of the elevations |

`validate_basin_bundle` checks all of it and lists everything that is wrong. `open_basin_bundle` reads a store and checks it.

**Versions.** The first number changes when a reader of the old layout would misread the new one. A reader accepts every bundle with its own first number. Adding a variable or an attribute changes the second.

## Decisions

- **One name for the version.** The placeholder bundles of sesmax-ocean already write `basin_layout_version`, so this layout uses it too, rather than a second name for the same thing.
- **Depth is the mean over a cell, with land as 0.** That keeps the volume of water, the quantity a barotropic model integrates. A cell half on land is then half as deep as the sea beside it.
- **A cell is ocean if at least half of it is water** (`min_wet_fraction`). On the 1/3° grid of the Mediterranean that closes the Bosphorus, as it should.
- **Only the largest water body stays** (`largest_only`). A box round the Mediterranean also holds the Bay of Biscay and the Black Sea, which no current connects to it.
- **Forcing over land is not used.** ERA5's stress is several times larger over land than over the sea beside it. The annual mean at Kerguelen is 1.8 Pa on the island and 0.2 Pa around it. Cells with more than a tenth of land take the value of the nearest sea cell before the interpolation.
- **ERA5's own land fraction decides which cells those are**, when the forcing has `lsm`. ERA5's coast is coarser than GEBCO's, and with GEBCO's coast instead, the stress near Kerguelen stayed above 1 Pa.
- **No rotation of the stress.** Both grids have cells along longitudes and latitudes, so eastward is along `x`.

## Known limits

- On a `real_basin` a metre of the grid is `cos φ / cos φ₀` metres on the ground. It is 1 only at `ref_lat_deg`.
- The coast is cleaned without wrapping in longitude, so on a band round the globe a sea that is only connected across the seam is not recognised.
- The bundle holds one time mean. A seasonal cycle would be a new layout version.
