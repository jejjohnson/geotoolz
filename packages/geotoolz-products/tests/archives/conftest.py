"""Collection rules for the archive tests.

Most need xarray, which comes with the extra of each provider; on a base
install only the tests of the catalogue, the credentials, the request types and
the forms run.
"""

from __future__ import annotations

import importlib.util


collect_ignore_glob = (
    [
        "test_aemet_archive.py",
        "test_aemet_monthly_extremes.py",
        "test_aemet_source.py",
        "test_cds_insitu_archive.py",
        "test_cds_surface_forcing.py",
        "test_end_to_end.py",
        "test_gebco.py",
        "test_inventory.py",
        "test_local_l2.py",
        "test_plume_products.py",
        "test_review_*.py",
    ]
    if importlib.util.find_spec("xarray") is None
    else []
)
