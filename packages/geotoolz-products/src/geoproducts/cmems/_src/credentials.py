"""Credentials for the Copernicus Marine Data Store, read and never written.

`load_cmems` looks in the places of
`geoproducts._src.credentials.find_credentials`; the service's own config file
is ``~/.cmems``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from geoproducts._src.credentials import find_credentials


_VARIABLES = {
    "username": "COPERNICUSMARINE_SERVICE_USERNAME",
    "password": "COPERNICUSMARINE_SERVICE_PASSWORD",
}


@dataclass(frozen=True)
class CMEMSCredentials:
    """Username / password pair for Copernicus Marine."""

    username: str
    password: str


def load_cmems(
    username: str | None = None,
    password: str | None = None,
    path: Path | None = None,
) -> CMEMSCredentials | None:
    """Load CMEMS credentials, or ``None`` if none could be found.

    In order: the arguments; ``path``, which stops the lookup there; the
    environment (``COPERNICUSMARINE_SERVICE_USERNAME`` and
    ``COPERNICUSMARINE_SERVICE_PASSWORD``); the nearest ``.env`` file, from the
    working directory upwards, with the same names; ``~/.cmems``.

    Args:
        username: The user name.
        password: The password.
        path: A ``key: value`` config file to read instead of ``~/.cmems``.
    """
    found = find_credentials(
        _VARIABLES,
        {"username": username, "password": password},
        path=path,
        default=Path.home() / ".cmems",
    )
    return None if found is None else CMEMSCredentials(**found)
