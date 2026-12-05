"""Gate P2 of the radtrax design: the moved families raise and name their home.

``geoops.plume`` moved to ``plumax.geo`` and ``geoops.matched_filter`` to ``radtrax.geo`` (geotoolz#482). Both depend on geoops, so geoops cannot re-export them; importing an old path raises an ``ImportError`` that says where to go.
"""

from __future__ import annotations

import importlib
import sys

import pytest

import geoops


@pytest.mark.parametrize(
    ("module", "home"),
    [("geoops.plume", "plumax.geo"), ("geoops.matched_filter", "radtrax.geo")],
)
def test_a_moved_module_raises_naming_its_home(module: str, home: str) -> None:
    sys.modules.pop(module, None)
    with pytest.raises(ImportError, match=home):
        importlib.import_module(module)


def test_from_import_of_a_moved_module_names_plumax() -> None:
    sys.modules.pop("geoops.plume", None)
    with pytest.raises(ImportError, match=r"plumax\.geo"):
        from geoops.plume import PlumeMask  # noqa: F401


@pytest.mark.parametrize(
    ("name", "home"),
    [
        ("PlumeMask", "plumax.geo"),
        ("ColumnToMass", "plumax.geo"),
        ("SBMP", "radtrax.geo"),
        ("MatchedFilter", "radtrax.geo"),
        ("ColumnEnhancement", "radtrax.geo"),
    ],
)
def test_a_moved_top_level_name_raises_naming_its_home(name: str, home: str) -> None:
    with pytest.raises(ImportError, match=home):
        getattr(geoops, name)


def test_moved_names_are_no_longer_exported() -> None:
    assert not set(geoops.__all__) & set(geoops._MOVED)


def test_an_unknown_name_is_still_an_attribute_error() -> None:
    with pytest.raises(AttributeError):
        geoops.no_such_name  # noqa: B018
