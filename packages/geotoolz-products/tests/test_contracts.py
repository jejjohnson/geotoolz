"""Every reader declares what it returns, and the declaration can fail (#928)."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from datetime import UTC, datetime

import numpy as np
import pytest
from geoarray import PixelWindow
from geocontracts import SLA, Contract

import geoproducts
from geoproducts import DataSource, ProductContract, ProductReader, toy_sensor


SUBPACKAGES = sorted(
    m.name
    for m in pkgutil.iter_modules(geoproducts.__path__)
    if m.ispkg and m.name != "_src"
)
#: Public names that look like readers and return no product.
NOT_PRODUCTS = {
    "himawari.read_header": "the header of an HSD segment, not its pixels",
    "carbonmapper.CarbonMapperConfig": "credentials",
    "aemet.AemetArchive": "a local copy of the datasets AemetSource describes",
    "cds.CDSInsituArchive": "a local copy of the datasets CDSSource describes",
}
#: Archive datasets with no registry variables, so nothing to hold them to.
NO_VARIABLES = {
    "aemet_stations": "an inventory of stations",
    "aemet_extremes": "ragged records of station extremes",
    "aemet_pollution": "analytes the registry does not hold",
}


def _is_reader(name: str, value: object) -> bool:
    if inspect.isclass(value):
        return issubclass(value, ProductReader) or any(
            callable(getattr(value, method, None)) for method in ("load", "read_window")
        )
    return callable(value) and name.startswith(("read_", "open_"))


def _undeclared(module: object, namespace: str, names: list[str]) -> list[str]:
    """The readers among ``names`` that neither define nor list a contract."""
    listed = getattr(module, "CONTRACTS", {})
    missing = []
    for name in names:
        value = getattr(module, name)
        if not _is_reader(name, value) or f"{namespace}.{name}" in NOT_PRODUCTS:
            continue
        own = getattr(value, "contract", None)
        inherited = own is None or own is ProductReader.contract
        if inherited and not isinstance(listed.get(name), ProductContract):
            missing.append(f"{namespace}.{name}")
    return missing


@pytest.mark.parametrize("subpackage", SUBPACKAGES)
def test_every_reader_declares_a_contract(subpackage: str) -> None:
    if subpackage == "carbonmapper":
        pytest.importorskip("pydantic")
    module = importlib.import_module(f"geoproducts.{subpackage}")
    names = list(getattr(module, "__all__", ()))
    assert _undeclared(module, subpackage, names) == []
    # and nothing is declared that is not there
    assert set(getattr(module, "CONTRACTS", {})) <= set(names)


def test_a_reader_without_a_contract_is_found() -> None:
    class Undeclared(ProductReader):
        pass

    class Facade:
        Reader = Undeclared

        @staticmethod
        def open_new_product() -> None: ...

    names = ["Reader", "open_new_product"]
    assert _undeclared(Facade, "new", names) == ["new.Reader", "new.open_new_product"]


def _sources() -> list[type[DataSource]]:
    found = []
    for subpackage in SUBPACKAGES:
        if subpackage == "carbonmapper":
            continue
        module = importlib.import_module(f"geoproducts.{subpackage}")
        found += [
            value
            for name in module.__all__
            if inspect.isclass(value := getattr(module, name))
            and issubclass(value, DataSource)
        ]
    return found


def test_every_archive_dataset_declares_a_contract() -> None:
    sources = _sources()
    assert {s.__module__.split(".")[1] for s in sources} >= {
        *("aemet", "cds", "cmems", "gebco", "local"),
    }
    datasets = [
        dataset
        for source in sources
        # list_datasets reads the catalog only, so no credentials are needed
        for dataset in source.list_datasets(object.__new__(source))
    ]
    assert len(datasets) > 40
    for dataset in datasets:
        if dataset.dataset_id in NO_VARIABLES:
            with pytest.raises(NotImplementedError, match=dataset.dataset_id):
                _ = dataset.contract
        else:
            assert len(dataset.contract.contracts) == len(dataset.variables)


def test_the_level_is_what_the_data_holds_and_the_label_is_kept() -> None:
    track = "cmems_obs-sl_glo_phy-ssh_my_s3a-l3-duacs_PT1S_202411"
    declared = geoproducts.cmems.CMEMSSource().describe(track).contract
    assert declared.provider_level == "L3"
    # one value per measurement along the track, so L2
    assert [(c.level, c.shape) for c in declared.contracts] == [("L2", "collection")]


def test_glorys_temperature_is_potential_temperature_in_celsius() -> None:
    xr = pytest.importorskip("xarray")
    # the attributes and a value of a file, read on 26 Dec 2026 at 60 W, 35 N
    thetao = xr.DataArray(
        np.full((1, 1, 2, 2), 22.3),
        dims=("time", "depth", "latitude", "longitude"),
        attrs={
            "standard_name": "sea_water_potential_temperature",
            "units": "degrees_C",
        },
    )
    glorys = geoproducts.describe("glorys12.daily").contract
    assert glorys.check(xr.Dataset({"thetao": thetao})).issues == []
    kelvin = (thetao + 273.15).assign_attrs(thetao.attrs, units="K")
    report = glorys.check(xr.Dataset({"thetao": kelvin}))
    assert "wrong_units" in {issue.code for issue in report.errors()}


class TestToyReaders:
    TIME = datetime(2026, 12, 26, 10, 30, tzinfo=UTC)

    def reader(self, **kwargs: object) -> toy_sensor.Reader:
        return toy_sensor.Reader("scene.tif", data=np.ones((4, 5, 6)), **kwargs)

    def swath(self, **kwargs: object) -> toy_sensor.SwathReader:
        lat, lon = np.meshgrid(np.arange(5.0), np.arange(6.0), indexing="ij")
        data = np.ones((4, 5, 6))
        return toy_sensor.SwathReader("scene.nc", data=data, lat=lat, lon=lon, **kwargs)

    @pytest.mark.parametrize("make", ["reader", "swath"])
    def test_reads_and_scenes_meet_the_contract(self, make: str) -> None:
        reader = getattr(self, make)(time=self.TIME)
        assert not reader.contract.check(reader.load()).errors()
        window = PixelWindow(col_off=1, row_off=1, width=2, height=3)
        scene = reader.read_scene(window)
        assert (scene.scene_id, scene.time) == ("scene", self.TIME)
        assert scene.data.shape == (4, 3, 2)
        assert not reader.contract.check(scene).errors()

    @pytest.mark.parametrize("make", ["reader", "swath"])
    def test_a_scene_needs_a_time(self, make: str) -> None:
        with pytest.raises(ValueError, match="when it was acquired"):
            getattr(self, make)().read_scene()


class TestProductContract:
    DECLARED = ProductContract((Contract("L4", SLA, "field"),), "L4")

    def test_a_dataset_that_holds_none_of_it_is_refused(self) -> None:
        xr = pytest.importorskip("xarray")
        with pytest.raises(KeyError, match="sla"):
            self.DECLARED.check(xr.Dataset({"other": ("x", [1.0])}))

    def test_other_units_are_an_error(self) -> None:
        xr = pytest.importorskip("xarray")
        values = xr.DataArray(np.ones((2, 2)), dims=("lat", "lon"))
        ds = xr.Dataset({"sla": values.assign_attrs(units="cm")})
        assert self.DECLARED.check(ds).errors()

    def test_an_undeclared_reader_says_so(self) -> None:
        with pytest.raises(NotImplementedError, match="declares no contract"):
            ProductReader.contract.fget(object())
