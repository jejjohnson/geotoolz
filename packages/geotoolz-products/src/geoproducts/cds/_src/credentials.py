"""Credentials for the Climate Data Store, read and never written.

`load_cds` looks in order at its keyword arguments, the environment, a
``.env`` file found by walking up from the working directory (as
``python-dotenv`` does) and the service's own config file (``~/.cdsapirc``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from geoproducts._src.credentials import parse_key_values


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

    Resolution order:

    1. Explicit ``url`` + ``key`` arguments.
    2. Explicit ``path`` argument (parsed as a ``key: value`` config).
       When given, this bypasses env vars and ``.env`` lookup so the
       caller has a deterministic override.
    3. Environment variables ``CDSAPI_URL`` + ``CDSAPI_KEY``.
    4. ``.env`` file walked up from CWD (``CDSAPI_URL`` and
       ``CDSAPI_KEY`` keys), matching the ``python-dotenv`` lookup
       behaviour. A notebook started under ``docs/`` still picks up
       the project-root ``.env``.
    5. ``~/.cdsapirc`` parsed as a ``key: value`` config.
    """
    if url and key:
        return CDSCredentials(url=url, key=key)

    if path is not None:
        return _load_cds_from_file(path)

    env_url = os.environ.get("CDSAPI_URL")
    env_key = os.environ.get("CDSAPI_KEY")
    if env_url and env_key:
        return CDSCredentials(url=env_url, key=env_key)

    for candidate in (Path.cwd(), *Path.cwd().parents):
        dotenv = candidate / ".env"
        if dotenv.is_file():
            parsed = parse_key_values(dotenv.read_text())
            u = parsed.get("cdsapi_url")
            k = parsed.get("cdsapi_key")
            if u and k:
                return CDSCredentials(url=u, key=k)
            break

    return _load_cds_from_file(Path.home() / ".cdsapirc")


def _load_cds_from_file(cfg: Path) -> CDSCredentials | None:
    if not cfg.is_file():
        return None
    parsed = parse_key_values(cfg.read_text())
    u = parsed.get("url") or parsed.get("cdsapi_url")
    k = parsed.get("key") or parsed.get("cdsapi_key")
    if u and k:
        return CDSCredentials(url=u, key=k)
    return None
