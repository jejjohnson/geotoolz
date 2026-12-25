"""xrops — xarray operators for Earth System Data Cubes.

The operator package of the xrtoolz family (``pip install xrtoolz-ops``).
Each family is a subpackage: :mod:`xrops.anomaly`, :mod:`xrops.atm`,
:mod:`xrops.budgets`, :mod:`xrops.cf`, :mod:`xrops.geom`,
:mod:`xrops.inference`, :mod:`xrops.interpolate`, :mod:`xrops.lagrangian`,
:mod:`xrops.mask`, :mod:`xrops.metrics`, :mod:`xrops.ocn`,
:mod:`xrops.phenomena`, :mod:`xrops.transforms`, :mod:`xrops.utils`,
:mod:`xrops.viz` and :mod:`xrops.wavelets`. The composition layer
(``Sequential``, ``Graph``, ``Input``, ``Tap``) and ``Signature`` are
:mod:`pipekit_ops`; :class:`Operator` is the xarray-aware base every xrops
operator subclasses (``DataTree`` dispatch on top of ``pipekit_ops.Operator``).
"""

from xrops._src.lift import Lift, lift
from xrops._src.operator import Operator
from xrops.combinators import ApplyToEach, Augment
from xrops.grad import Difference, Gradient


__version__ = "0.10.0"  # x-release-please-version

__all__ = [
    "ApplyToEach",
    "Augment",
    "Difference",
    "Gradient",
    "Lift",
    "Operator",
    "__version__",
    "lift",
]
