"""Credential storage shared by provider clients.

Every authenticated provider keeps its credentials in one owner-only JSON
file, ``~/.geoproducts/auth_<provider>.json``, with environment variables
taking priority. This module holds the parts that do not depend on the
provider: the path convention, owner-only writes, reading, and JWT expiry.
The archive services (CMEMS, CDS, AEMET) have config files of their own, which
are read and never written: `find_credentials` is the one lookup of their
loaders.
"""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from geoproducts._src.files import write_private_json


__all__ = [
    "auth_path",
    "find_credentials",
    "jwt_expiry",
    "parse_key_values",
    "read_json_config",
    "write_private_json",
]


def auth_path(provider: str) -> Path:
    """The canonical credentials file of ``provider``.

    Examples:
        >>> auth_path("carbonmapper").name
        'auth_carbonmapper.json'
    """
    return Path.home() / ".geoproducts" / f"auth_{provider}.json"


def read_json_config(path: Path | str) -> dict[str, Any]:
    """A JSON object from ``path`` (``~`` expanded).

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: The file is not a JSON object.
    """
    with Path(path).expanduser().open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} holds {type(data).__name__}, not a JSON object.")
    return data


def jwt_expiry(token: str) -> float | None:
    """The ``exp`` claim (Unix seconds) of a JWT, or ``None``.

    Decodes the payload only — no signature check; the issuing API
    validates the token itself. ``None`` when ``token`` is not a JWT with a
    numeric ``exp``.

    Examples:
        >>> jwt_expiry("not-a-jwt") is None
        True
    """
    parts = token.split(".")
    if len(parts) != 3:
        return None
    payload = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        claims = json.loads(base64.urlsafe_b64decode(payload))
    except (ValueError, TypeError):
        return None
    exp = claims.get("exp") if isinstance(claims, dict) else None
    return float(exp) if isinstance(exp, int | float) else None


def parse_key_values(text: str) -> dict[str, str]:
    """Parse ``key: value`` / ``key=value`` / ``key value`` config files.

    Separators are tried in order ``=``, ``:``, ``<space>`` — ``=``
    first so URL values like ``https://...`` don't get mis-split on
    their embedded scheme colon. ``.cdsapirc`` (colon-separated) still
    parses correctly because its lines never contain ``=``.
    """
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        for sep in ("=", ":", " "):
            if sep in line:
                k, _, v = line.partition(sep)
                out[k.strip().lower()] = v.strip()
                break
    return out


def find_credentials(
    variables: Mapping[str, str],
    given: Mapping[str, str | None],
    *,
    path: Path | None,
    default: Path,
) -> dict[str, str] | None:
    """The credentials of a service from the first place that has all of them.

    The places are never mixed, so a user name from one is not paired with a
    password from another. In order:

    1. ``given``, the arguments of the caller.
    2. ``path``, if there is one. Nothing after it is tried.
    3. The environment.
    4. The nearest ``.env`` file, from the working directory upwards, as
       ``python-dotenv`` looks for it: a notebook in ``docs/`` finds the one of
       the project.
    5. ``default``, the config file of the service.

    Args:
        variables: The environment variable of each field. A config file may
            name a field either way, in any case.
        given: The value of each field that the caller passed, if any.
        path: A config file to read instead of looking further.
        default: The service's own config file.

    Returns:
        A value for each field, or ``None`` if no place has all of them.
    """

    def complete(values: Mapping[str, str | None]) -> dict[str, str] | None:
        found = {field: values.get(field) for field in variables}
        full = {field: value for field, value in found.items() if value}
        return full if len(full) == len(variables) else None

    def config(file: Path) -> dict[str, str] | None:
        if not file.is_file():
            return None
        parsed = parse_key_values(file.read_text())
        return complete(
            {f: parsed.get(f) or parsed.get(v.lower()) for f, v in variables.items()}
        )

    if found := complete(given):
        return found
    if path is not None:
        return config(Path(path))
    if found := complete({f: os.environ.get(v) for f, v in variables.items()}):
        return found
    for folder in (Path.cwd(), *Path.cwd().parents):
        dotenv = folder / ".env"
        if dotenv.is_file():
            # only the full names: a bare ``url`` there is some other service's
            parsed = parse_key_values(dotenv.read_text())
            if found := complete(
                {f: parsed.get(v.lower()) for f, v in variables.items()}
            ):
                return found
            break
    return config(default)
