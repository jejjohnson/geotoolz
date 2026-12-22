"""Each public operator's API page, for pipekit's display.

pipekit's ``card()`` and HTML view link an operator to its documentation
through the class's ``__doc_url__``. `stamp_doc_urls` sets it on every
public operator of every family, once, when geoops is imported: the
mkdocstrings anchor of the class on its family's API page,
``…/reference/operators/api/indices/#geoops.indices.NDVI``. A subnamespace
(``geom.coregister``) is on its family's page. A class that sets its own
``__doc_url__`` keeps it.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable

from pipekit_ops import Operator


__all__ = ["API_PAGES", "stamp_doc_urls"]

#: Where the operator API pages are deployed
API_PAGES = "https://jejjohnson.github.io/geotoolz/reference/operators/api/"


def stamp_doc_urls(namespaces: Iterable[str]) -> None:
    """Set ``__doc_url__`` on the public operators of each namespace.

    Args:
        namespaces: Module names, ``"geoops.indices"``; each one's public
            names (``__all__``) are read.

    Example:
        >>> import geoops
        >>> geoops.indices.NDVI.__doc_url__.rsplit("/", 2)[-2:]
        ['indices', '#geoops.indices.NDVI']
    """
    for namespace in namespaces:
        module = importlib.import_module(namespace)
        page = namespace.split(".")[1]
        for name in getattr(module, "__all__", ()):
            obj = getattr(module, name, None)
            if (
                isinstance(obj, type)
                and issubclass(obj, Operator)
                and obj.__module__.startswith("geoops.")
                and "__doc_url__" not in vars(obj)
            ):
                obj.__doc_url__ = f"{API_PAGES}{page}/#{namespace}.{name}"
