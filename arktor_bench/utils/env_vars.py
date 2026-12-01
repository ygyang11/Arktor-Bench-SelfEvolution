"""Fill in ${VAR} and ${VAR:-default} values from the host environment."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

# Only a whole value is a template; any other text is kept as written.
_TEMPLATE = re.compile(r"\$\{([^}:]+)(?::-(.*))?\}")


def _resolve(value: str, env: Mapping[str, str]) -> str:
    match = _TEMPLATE.fullmatch(value)
    if match is None:
        return value
    name, default = match.groups()
    if name in env:
        return env[name]
    if default is None:
        raise ValueError(f"environment variable {name} is not set")
    return default


def resolve_env_vars(values: Mapping[str, str],
                     environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """${VAR} requires VAR to be set. ${VAR:-default} uses the default only when VAR is unset,
    so an empty VAR stays empty."""
    env = os.environ if environ is None else environ
    return {key: _resolve(value, env) for key, value in values.items()}
