"""The net heat flux into the ocean."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from geocontracts import QNET, validate_dataset

from xrops.ocn import NetHeatFlux, net_heat_flux


# a winter month over the Gulf Stream, W m-2: strong cooling
PARTS = {"msnlwrf": -80.0, "msnswrf": 110.0, "mslhf": -250.0, "msshf": -90.0}


@pytest.fixture
def ds() -> xr.Dataset:
    return xr.Dataset(
        {
            name: (("lat", "lon"), np.full((2, 3), value), {"units": "W m-2"})
            for name, value in PARTS.items()
        }
    )


def test_it_is_the_sum_of_the_parts_positive_down(ds):
    ds["mslhf"][0, 0] = np.nan
    out = net_heat_flux(ds)
    np.testing.assert_allclose(out["qnet"][1], -310.0)
    assert np.isnan(out["qnet"][0, 0])
    assert out["qnet"].attrs["positive"] == "down"
    assert out["qnet"].attrs["units"] == "W m-2"
    assert validate_dataset(out, [QNET]).ok
    assert "qnet" not in ds


def test_the_coordinates_keep_their_attributes(ds):
    ds = ds.assign_coords(lat=("lat", [35.0, 36.0], {"units": "degrees_north"}))
    out = net_heat_flux(ds)
    assert out["lat"].attrs == {"units": "degrees_north"}
    assert out["qnet"]["lat"].attrs == {"units": "degrees_north"}


def test_accumulated_and_upward_fluxes_are_refused(ds):
    accumulated = ds.assign(mslhf=ds["mslhf"].assign_attrs(units="J m**-2"))
    with pytest.raises(ValueError, match="J m"):
        net_heat_flux(accumulated)
    upward = ds.assign(mslhf=ds["mslhf"].assign_attrs(positive="up"))
    with pytest.raises(ValueError, match="positive up"):
        net_heat_flux(upward)


def test_the_operator_matches_the_function(ds):
    renamed = ds.rename(msshf="sensible")
    op = NetHeatFlux(sensible="sensible", variable="heat")
    xr.testing.assert_identical(
        op(renamed), net_heat_flux(renamed, variable="heat", sensible="sensible")
    )
    assert NetHeatFlux.from_state(op.state).get_config() == op.get_config()
