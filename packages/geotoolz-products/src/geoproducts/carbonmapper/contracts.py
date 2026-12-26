"""What Carbon Mapper's rasters are, by class name.

Their files state neither the gas nor the units, so the variables have none.
"""

from __future__ import annotations

from geocontracts import Contract, Variable

from geoproducts._src.contracts import ProductContract


__all__ = ["CONTRACTS"]

#: `CMImageRaster` is declared for its ``cmf``, `CMPlumeImage` for its
#: ``concentrations``.
CONTRACTS: dict[str, ProductContract] = {
    "CMImageRaster": ProductContract(
        (
            Contract(
                "L2",
                Variable("cmf", long_name="Column-wise matched filter enhancement"),
                "scene",
            ),
        ),
        "L2B",
    ),
    # one plume, cut from its scene: an object
    "CMPlumeImage": ProductContract(
        (
            Contract(
                "L3",
                Variable("concentrations", long_name="Enhancement inside one plume"),
                "scene",
            ),
        ),
        "L3A",
    ),
    # a source is a place that emitted in one or more passes
    "CMSourceRaster": ProductContract(
        (
            Contract(
                "L5",
                Variable("source_mask", long_name="Where the known sources are"),
                "field",
            ),
        )
    ),
}
