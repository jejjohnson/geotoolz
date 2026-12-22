"""Credentials for the Climate Data Store, read and never written.

`load_cds` looks in the places of
`geoproducts._src.credentials.find_credentials`; the service's own config file
is ``~/.cdsapirc``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from geoproducts._src.credentials import find_credentials


_VARIABLES = {"url": "CDSAPI_URL", "key": "CDSAPI_KEY"}


@dataclass(frozen=True)
class CDSCredentials:
    """URL / key pair for the Climate Data Store."""

    url: str
    key: str


def load_cds(
    url: str | None = None,
    key: str | None = None,
    path: Path | None = None,
) -> CDSCredentials | None:
    """Load CDS credentials, or ``None`` if none could be found.

    In order: the arguments; ``path``, which stops the lookup there; the
    environment (``CDSAPI_URL`` and ``CDSAPI_KEY``); the
    nearest ``.env`` file, from the working directory upwards, with the same
    names; ``~/.cdsapirc``.

    Args:
        url: The URL of the API.
        key: The API key.
        path: A ``key: value`` config file to read instead of ``~/.cdsapirc``.
    """
    found = find_credentials(
        _VARIABLES,
        {"url": url, "key": key},
        path=path,
        default=Path.home() / ".cdsapirc",
    )
    return None if found is None else CDSCredentials(**found)
