"""Load string configuration from environment variables and a TOML config file.

The default config file is ``config`` in the current working directory. If it
does not exist, ``~/config`` is used. Environment variables override values
from the selected file.

Example config file::

    OPENAI_API_KEY = "..."
    MODEL = "gpt-5"
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Iterable
from pathlib import Path


def load_config(
    keys: Iterable[str] | None = None,
    config_file: str | Path | None = None,
) -> dict[str, str]:
    """Load config values, with environment variables taking precedence.

    Args:
        keys: Optional names to load. This allows environment-only settings to
            be requested. When omitted, keys are taken from the config file.
        config_file: Optional explicit config file path. By default, ``config``
            in the current working directory is preferred, then ``~/config``.

    Returns:
        A mapping of found setting names to string values. Missing names are
        omitted.

    Raises:
        ValueError: If a config file contains a non-string value.
        tomllib.TOMLDecodeError: If the config file is not valid TOML.
    """
    if config_file is not None:
        path = Path(config_file).expanduser()
    else:
        local_config = Path.cwd() / "config"
        home_config = Path.home() / "config"
        path = local_config if local_config.is_file() else home_config

    file_values: dict[str, str] = {}
    if path.is_file():
        with path.open("rb") as config_stream:
            parsed = tomllib.load(config_stream)
        for name, value in parsed.items():
            if not isinstance(value, str):
                raise ValueError(
                    f"Configuration value {name!r} in {path} must be a string"
                )
            file_values[name] = value

    requested_names = set(keys) if keys is not None else set(file_values)
    result = {
        name: file_values[name]
        for name in requested_names
        if name in file_values
    }
    for name in requested_names:
        if name in os.environ:
            result[name] = os.environ[name]

    return result
