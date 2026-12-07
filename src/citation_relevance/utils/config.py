"""Project configuration: ``configs/config.yaml`` and the OpenAlex keys of ``.env``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[3]
CONFIG_FILE = ROOT / "configs" / "config.yaml"
ENV_FILE = ROOT / ".env"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return the project configuration as a dictionary."""
    with open(path or CONFIG_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_openalex_keys(config: dict[str, Any] | None = None, env_file: str | Path | None = None) -> list[str]:
    """OpenAlex API keys in order of use.

    The variable names come from ``openalex.api_key_envs``. A process environment variable takes
    precedence over the ``.env`` file. Empty and repeated values are skipped. The values must never
    be printed or logged; report only how many keys were found.
    """
    config = config if config is not None else load_config()
    env_path = Path(env_file) if env_file is not None else ENV_FILE
    from_file = dotenv_values(env_path) if env_path.is_file() else {}
    keys: list[str] = []
    for name in config["openalex"]["api_key_envs"]:
        value = (os.environ.get(name) or from_file.get(name) or "").strip()
        if value and value not in keys:
            keys.append(value)
    return keys


def env_value(name: str, env_file: str | Path | None = None) -> str:
    """Value of a secret named ``name``: the process environment first, then ``.env``; empty when it is not set.
    The value must never be printed or logged."""
    env_path = Path(env_file) if env_file is not None else ENV_FILE
    from_file = dotenv_values(env_path) if env_path.is_file() else {}
    return (os.environ.get(name) or from_file.get(name) or "").strip()


def existing_data_dir(config: dict[str, Any] | None = None, key: str = "raw") -> Path:
    """Directory of the reused, read-only data (``existing_data.root`` joined with ``existing_data.<key>``)."""
    config = config if config is not None else load_config()
    existing = config["existing_data"]
    return Path(existing["root"]).expanduser() / existing[key]
