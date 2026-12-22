"""Credentials for the Copernicus Marine Data Store, read and never written.

`load_cmems` looks in order at its keyword arguments, the environment, a
``.env`` file found by walking up from the working directory (as
``python-dotenv`` does) and the service's own config file (``~/.cmems``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from geoproducts._src.credentials import parse_key_values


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

    Resolution order:

    1. Explicit ``username`` + ``password`` arguments.
    2. Environment variables ``COPERNICUSMARINE_SERVICE_USERNAME`` +
       ``COPERNICUSMARINE_SERVICE_PASSWORD``.
    3. ``.env`` file walked up from CWD (same keys), matching the
       ``python-dotenv`` lookup the CDS / AEMET loaders use, so a
       notebook started under ``docs/`` still picks up the project-root
       ``.env``.
    4. ``~/.cmems`` (or ``path``) parsed as a ``key: value`` config.
    """
    if username and password:
        return CMEMSCredentials(username=username, password=password)

    env_u = os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME")
    env_p = os.environ.get("COPERNICUSMARINE_SERVICE_PASSWORD")
    if env_u and env_p:
        return CMEMSCredentials(username=env_u, password=env_p)

    # Only walk up for ``.env`` when no explicit ``path`` override is given,
    # so callers passing ``path`` get a deterministic lookup.
    if path is None:
        for candidate in (Path.cwd(), *Path.cwd().parents):
            dotenv = candidate / ".env"
            if dotenv.is_file():
                parsed = parse_key_values(dotenv.read_text())
                u = parsed.get("copernicusmarine_service_username")
                p = parsed.get("copernicusmarine_service_password")
                if u and p:
                    return CMEMSCredentials(username=u, password=p)
                break

    cfg = path or Path.home() / ".cmems"
    if cfg.is_file():
        parsed = parse_key_values(cfg.read_text())
        u = parsed.get("username")
        p = parsed.get("password")
        if u and p:
            return CMEMSCredentials(username=u, password=p)

    return None
