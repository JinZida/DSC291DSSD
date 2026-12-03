"""Every directory the pass-archive build reads or writes.

Inputs are read-only: ``data/raw``, ``data/splits``, ``data/v2`` and the old databases. Outputs live under one
root, ``data/<release>`` (override with ``PASSARCHIVE_DIR``): ``staging`` (Parquet, rebuilt) and ``release``
(the folder that is shared). The release is ``passarchive_v1`` unless ``PASSARCHIVE_RELEASE`` names another one.
"""
from __future__ import annotations

import os
from pathlib import Path

from . import ROOT
from . import KEY_OFFSET, RELEASE


def data_dir() -> Path:
    """The project data folder: ``CROPYIELD_DATA_DIR`` or ``<repository>/data``."""
    return Path(os.environ.get("CROPYIELD_DATA_DIR") or ROOT / "data")


def release_name() -> str:
    """The release being built or read: ``PASSARCHIVE_RELEASE`` or ``passarchive_v1``."""
    name = os.environ.get("PASSARCHIVE_RELEASE") or RELEASE
    if name not in KEY_OFFSET:
        raise ValueError(f"unknown release: {name}")
    return name


def key_offset() -> int:
    """Integer keys of this release start above this number (v1: 0)."""
    return KEY_OFFSET[release_name()]


def archive_dir() -> Path:
    """Root of all pass-archive outputs: ``PASSARCHIVE_DIR`` or ``<data>/<release name>``."""
    return Path(os.environ.get("PASSARCHIVE_DIR") or data_dir() / release_name())


def raw_dir() -> Path:
    return data_dir() / "raw"


def staging_dir(part: str) -> Path:
    """Staging folder of one step: ``survey``, ``catalog`` or ``samples``."""
    if part not in {"survey", "catalog", "samples"}:
        raise ValueError(f"unknown staging part: {part}")
    return archive_dir() / "staging" / part


def release_dir() -> Path:
    """The shareable folder: the DuckDB file, README, dictionary, manifest, checksum."""
    return archive_dir() / "release"


def team_database() -> Path:
    return release_dir() / f"{release_name()}.duckdb"
