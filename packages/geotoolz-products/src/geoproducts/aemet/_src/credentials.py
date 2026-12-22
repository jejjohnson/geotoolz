"""Credentials for AEMET OpenData, read and never written.

`load_aemet` looks in the places of
`geoproducts._src.credentials.find_credentials`; the service's own config file
is ``~/.aemet``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from geoproducts._src.credentials import find_credentials


_VARIABLES = {"api_key": "AEMET_API_KEY"}


@dataclass(frozen=True)
class AEMETCredentials:
    """API key for AEMET OpenData."""

    api_key: str


def load_aemet(
    api_key: str | None = None,
    path: Path | None = None,
) -> AEMETCredentials | None:
    """Load AEMET credentials, or ``None`` if none could be found.

    In order: the arguments; ``path``, which stops the lookup there; the
    environment (``AEMET_API_KEY``); the
    nearest ``.env`` file, from the working directory upwards, with the same
    names; ``~/.aemet``.

    Args:
        api_key: The API key.
        path: A ``key: value`` config file to read instead of ``~/.aemet``.
    """
    found = find_credentials(
        _VARIABLES,
        {"api_key": api_key},
        path=path,
        default=Path.home() / ".aemet",
    )
    return None if found is None else AEMETCredentials(**found)
