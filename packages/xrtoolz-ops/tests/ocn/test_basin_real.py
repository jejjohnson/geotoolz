"""The four basins of sesmax-ocean, from GEBCO and one hour of ERA5."""

from __future__ import annotations

import pytest
import xarray as xr
from geocontracts import BBox

from xrops.ocn import BuildBasinBundle, net_heat_flux


pytestmark = pytest.mark.validation

pytest.importorskip("skimage", reason="mask morphology needs the [image] extra")
pytest.importorskip("aiohttp", reason="ERA5 is read over HTTPS")
gebco = pytest.importorskip("geoproducts.gebco")

ARCO = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
    "full_37-1h-0p25deg-chunk-1.zarr-v3"
)
NAMES = {
    "mean_eastward_turbulent_surface_stress": "tau_x",
    "mean_northward_turbulent_surface_stress": "tau_y",
    "mean_surface_net_long_wave_radiation_flux": "msnlwrf",
    "mean_surface_net_short_wave_radiation_flux": "msnswrf",
    "mean_surface_latent_heat_flux": "mslhf",
    "mean_surface_sensible_heat_flux": "msshf",
    "land_sea_mask": "lsm",
}


@pytest.fixture(scope="module")
def era5() -> xr.Dataset:
    hour = xr.open_zarr(ARCO, chunks=None)[list(NAMES)].sel(time="2022-01-01T12:00")
    return net_heat_flux(hour.load().rename(NAMES))


# ``wet``: the fraction of cells that were ocean on 22 December 2026, when the maps
# were checked by eye. It guards against a sea or a continent that goes missing.
@pytest.mark.parametrize(
    ("name", "lon", "lat", "nx", "ny", "ref_lat", "wet"),
    [
        ("gulf_stream", (-82.0, -40.0), (25.0, 45.0), 256, 128, 35.0, 0.86),
        ("med_sea", (-6.0, 36.5), (30.0, 46.0), 128, 64, 38.0, 0.38),
        ("north_atlantic", (-80.0, 0.0), (10.0, 70.0), 256, 256, 40.0, 0.76),
        ("southern_ocean", (0.0, 360.0), (-70.0, -30.0), 360, 90, None, 0.93),
    ],
)
def test_basin(era5, tmp_path, monkeypatch, name, lon, lat, nx, ny, ref_lat, wet):
    monkeypatch.setenv("GEOPRODUCTS_CACHE", str(tmp_path))
    # every eighth cell: 2 arc-minutes
    sea_floor = gebco.GEBCOSource().open(bbox=BBox(*lon, *lat), stride=8)
    build = BuildBasinBundle(
        name, lon_bounds=lon, lat_bounds=lat, nx=nx, ny=ny, ref_lat=ref_lat
    )
    bundle = build(sea_floor, era5)  # validates the layout
    assert dict(bundle.sizes) == {"y": ny, "x": nx}
    assert float(bundle["mask"].mean()) == pytest.approx(wet, abs=0.02)
    assert float(bundle["bathymetry"].max()) > 4000.0
