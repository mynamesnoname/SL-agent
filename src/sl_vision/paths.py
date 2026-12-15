"""Portable repository and external data path resolution.

Resolves repository and Euclid data roots cleanly across local development
machines, Google Colab, and remote Linux GPU servers without hardcoded user
home directories.

Environment overrides:
  - ``SL_AGENT_ROOT``: repository root directory (default: auto-detected from this file)
  - ``SL_DATA_DIR``: external Euclid data directory containing ``newdata.tar.gz``,
    ``unsuccess/``, ``train/``, ``test/``, and ``q1_discovery_engine_lens_catalog.csv``
    (default: ``<SL_AGENT_ROOT>/../data`` if present, else ``<SL_AGENT_ROOT>/data``)
  - ``SL_ENV_FILE``: path to ``.env`` file for API credentials
    (default: ``<SL_AGENT_ROOT>/.env`` if present, else ``<SL_AGENT_ROOT>/../.env``)
"""
from __future__ import annotations

import os
from pathlib import Path


def get_repo_root() -> Path:
    env_val = os.environ.get("SL_AGENT_ROOT")
    if env_val:
        return Path(env_val).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def get_data_root() -> Path:
    env_val = os.environ.get("SL_DATA_DIR")
    if env_val:
        return Path(env_val).expanduser().resolve()
    repo = get_repo_root()
    sibling = repo.parent / "data"
    if sibling.exists():
        return sibling
    return repo / "data"


def get_env_path() -> Path:
    env_val = os.environ.get("SL_ENV_FILE")
    if env_val:
        return Path(env_val).expanduser().resolve()
    repo = get_repo_root()
    local_env = repo / ".env"
    if local_env.exists():
        return local_env
    return repo.parent / ".env"


REPO_ROOT: Path = get_repo_root()
DATA_ROOT: Path = get_data_root()
DEFAULT_ENV_PATH: Path = get_env_path()
DEFAULT_ARCHIVE: Path = DATA_ROOT / "newdata.tar.gz"
DEFAULT_ZENODO_CSV: Path = DATA_ROOT / "q1_discovery_engine_lens_catalog.csv"
DEFAULT_UNSUCCESS_DIR: Path = DATA_ROOT / "unsuccess"
DEFAULT_PNG_TRAIN_DIR: Path = DATA_ROOT / "train"
DEFAULT_PNG_TEST_DIR: Path = DATA_ROOT / "test"
