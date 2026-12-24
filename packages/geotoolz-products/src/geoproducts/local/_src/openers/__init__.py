"""Product openers: one satellite L2 file -> one flat CF Dataset."""

from geoproducts.local._src.openers.aviris3 import open_av3_ch4_l2b
from geoproducts.local._src.openers.emit import (
    open_emit_ch4_l2b,
    open_emit_l2a_mask,
    orthorectify,
)
from geoproducts.local._src.openers.ghgsat import open_ghgsat_ch4_l2
from geoproducts.local._src.openers.inventory import open_ch4_inventory
from geoproducts.local._src.openers.plume_complex import (
    open_ch4_plume_complexes,
    plume_outline,
)
from geoproducts.local._src.openers.tropomi import open_tropomi_ch4_l2


__all__ = [
    "open_av3_ch4_l2b",
    "open_ch4_inventory",
    "open_ch4_plume_complexes",
    "open_emit_ch4_l2b",
    "open_emit_l2a_mask",
    "open_ghgsat_ch4_l2",
    "open_tropomi_ch4_l2",
    "orthorectify",
    "plume_outline",
]
