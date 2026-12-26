"""`ProductContract`: what a reader says its product is.

A product is placed by what its data holds, not by what its provider calls it
(geostack#486): a provider's "L2" plume list is objects, so L3. The provider's
label is kept beside the level, so the product can still be found by it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from geocontracts import (
    DETECTOR_COUNTS,
    TOA_BRIGHTNESS_TEMPERATURE,
    TOA_REFLECTANCE_FACTOR,
    TOA_SPECTRAL_RADIANCE,
    TOA_SPECTRAL_RADIANCE_WAVENUMBER,
    Contract,
    ValidationReport,
    resolve,
)


__all__ = ["ProductContract", "imager_contract"]


@dataclass(frozen=True)
class ProductContract:
    """The contracts one product meets, and its provider's own level.

    Args:
        contracts: One `geocontracts.Contract` for each quantity.
        provider_level: What the provider calls the level (``"L2B"``), or
            ``None`` when it gives none.

    Example:
        >>> from geoproducts import emit
        >>> declared = emit.CONTRACTS["read_l1b"]
        >>> [str(c.level) for c in declared.contracts], declared.provider_level
        (['L1'], 'L1B')
    """

    contracts: tuple[Contract, ...]
    provider_level: str | None = None

    def check(self, x: Any) -> ValidationReport:
        """Check a read against every contract.

        A ``Dataset`` is checked for the quantities it holds, under their
        registry names or a provider's, since a request may ask for some of
        them only.

        Args:
            x: What `geocontracts.Contract.check` takes.

        Raises:
            KeyError: A ``Dataset`` that holds none of the quantities.
        """
        report = ValidationReport()
        if not hasattr(x, "data_vars"):
            for contract in self.contracts:
                report.issues.extend(contract.check(x).issues)
            return report
        held = 0
        declared = {resolve(c.variable).name for c in self.contracts}
        for contract in self.contracts:
            variable = resolve(contract.variable)
            # a provider's name may be the registry name of another quantity:
            # GEBCO's depth is made from its "elevation"
            aliases = set(variable.aliases.values()) - declared
            names = (variable.name, *sorted(aliases))
            name = next((n for n in names if n in x.data_vars), None)
            if name is not None:
                held += 1
                target = x if name == variable.name else x[name]
                report.issues.extend(contract.check(target).issues)
        if not held:
            raise KeyError(
                f"none of {[resolve(c.variable).name for c in self.contracts]} is in "
                f"the Dataset; it holds {sorted(map(str, x.data_vars))}"
            )
        return report


def imager_contract(calibration: str, units: str) -> ProductContract:
    """What one calibration of a geostationary imager's L1b file is.

    The radiances keep the provider's units, so they do not meet
    `geocontracts.L1_RADIANCE_SCENE`, which also asks for band widths.
    """
    if calibration == "counts":
        return ProductContract((Contract("L0", DETECTOR_COUNTS, "scene"),), "L1b")
    if calibration == "radiance":
        variable = (
            TOA_SPECTRAL_RADIANCE_WAVENUMBER
            if units == TOA_SPECTRAL_RADIANCE_WAVENUMBER.units
            else replace(TOA_SPECTRAL_RADIANCE, units=units)
        )
    else:
        variable = {
            "reflectance": TOA_REFLECTANCE_FACTOR,
            "brightness_temperature": TOA_BRIGHTNESS_TEMPERATURE,
        }[calibration]
    return ProductContract(
        (Contract("L1", variable, "scene", ("wavelengths",)),), "L1b"
    )
