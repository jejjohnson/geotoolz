"""What each opener of `geoproducts.local` returns, by the function's name."""

from __future__ import annotations

from geocontracts import CH4_EMISSION_FLUX, Contract, Variable

from geoproducts._src.contracts import ProductContract
from geoproducts.local._src.catalog import LOCAL_DATASETS


CONTRACTS: dict[str, ProductContract] = {
    "open_tropomi_ch4_l2": LOCAL_DATASETS["tropomi.ch4"].contract,
    "open_emit_ch4_l2b": LOCAL_DATASETS["emit.ch4"].contract,
    "open_av3_ch4_l2b": LOCAL_DATASETS["av3.ch4"].contract,
    "open_ghgsat_ch4_l2": LOCAL_DATASETS["ghgsat.ch4"].contract,
    # flags and auxiliary quantities on one array, so no units
    "open_emit_l2a_mask": ProductContract(
        (Contract("L2", Variable("mask", long_name="EMIT L2A mask"), "scene"),),
        "L2A",
    ),
    "open_ch4_inventory": ProductContract(
        (Contract("L4", CH4_EMISSION_FLUX, "field"),)
    ),
    # a list of plumes is objects, so L3 whatever scene each one came from
    "open_ch4_plume_complexes": ProductContract(
        tuple(
            Contract(
                "L3",
                Variable(
                    f"origin_{axis}",
                    standard_name=standard_name,
                    long_name=f"{standard_name.title()} of the largest enhancement",
                    units=units,
                ),
                "collection",
            )
            for axis, standard_name, units in (
                ("lon", "longitude", "degrees_east"),
                ("lat", "latitude", "degrees_north"),
            )
        ),
        "L2B",
    ),
}
