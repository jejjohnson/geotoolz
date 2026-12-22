"""Credentials for AEMET OpenData, read and never written.

`load_aemet` looks in order at its keyword arguments, the environment, a
``.env`` file found by walking up from the working directory (as
``python-dotenv`` does) and the service's own config file (``~/.aemet``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from geoproducts._src.credentials import parse_key_values


@dataclass(frozen=True)
class AEMETCredentials:
    """API key for AEMET OpenData."""

    api_key: str


def load_aemet(
    api_key: str | None = None,
    path: Path | None = None,
) -> AEMETCredentials | None:
    """Load AEMET credentials, or ``None`` if none could be found.

    Resolution order:

    1. Explicit ``api_key`` argument.
    2. ``AEMET_API_KEY`` environment variable.
    3. ``.env`` file in the current working directory (one
       ``AEMET_API_KEY=...`` line).
    4. ``path`` (or ``~/.aemet``) parsed as a ``key: value`` config.

    The ``.env`` step matches the most common local-dev workflow
    without introducing a ``python-dotenv`` dependency — we parse the
    single key we need and leave the file alone.
    """
    if api_key:
        return AEMETCredentials(api_key=api_key)

    env_key = os.environ.get("AEMET_API_KEY")
    if env_key:
        return AEMETCredentials(api_key=env_key)

    # Walk up from CWD looking for ``.env``; matches how
    # ``python-dotenv`` behaves so a notebook opened in ``docs/``
    # still picks up the project-root ``.env``.
    for candidate in (Path.cwd(), *Path.cwd().parents):
        dotenv = candidate / ".env"
        if dotenv.is_file():
            parsed = parse_key_values(dotenv.read_text())
            k = parsed.get("aemet_api_key")
            if k:
                return AEMETCredentials(api_key=k)
            break

    cfg = path or Path.home() / ".aemet"
    if cfg.is_file():
        parsed = parse_key_values(cfg.read_text())
        k = parsed.get("api_key") or parsed.get("aemet_api_key")
        if k:
            return AEMETCredentials(api_key=k)

    return None
