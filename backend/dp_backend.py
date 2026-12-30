# SPDX-License-Identifier: LGPL-3.0-or-later
"""PEP 517 build backend wrapping scikit-build-core."""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

from scikit_build_core import build as _orig

from .config import (
    resolve_build_config,
    wheel_settings,
)

__all__ = [
    "build_editable",
    "build_sdist",
    "build_wheel",
    "get_requires_for_build_editable",
    "get_requires_for_build_sdist",
    "get_requires_for_build_wheel",
    "prepare_metadata_for_build_editable",
    "prepare_metadata_for_build_wheel",
]


def __dir__() -> list[str]:
    return __all__


build_sdist = _orig.build_sdist
get_requires_for_build_sdist = _orig.get_requires_for_build_sdist


def get_requires_for_build_wheel(
    config_settings: dict[str, Any] | None = None,
) -> list[str]:
    """Return PEP 517 build requirements for a wheel build."""
    config = resolve_build_config(config_settings)
    return [
        *_orig.get_requires_for_build_wheel(config.settings),
        *config.build_requires,
    ]


def get_requires_for_build_editable(
    config_settings: dict[str, Any] | None = None,
) -> list[str]:
    """Return PEP 517 build requirements for an editable install."""
    config = resolve_build_config(config_settings, state="editable")
    return [
        *_orig.get_requires_for_build_editable(config.settings),
        *config.build_requires,
    ]


def prepare_metadata_for_build_wheel(
    metadata_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    """Configure CMake arguments and generate wheel metadata."""
    with wheel_settings(config_settings, state="metadata_wheel") as settings:
        return _orig.prepare_metadata_for_build_wheel(metadata_directory, settings)


def prepare_metadata_for_build_editable(
    metadata_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    """Configure CMake arguments and generate editable-install metadata."""
    with wheel_settings(config_settings, state="metadata_editable") as settings:
        return _orig.prepare_metadata_for_build_editable(metadata_directory, settings)


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    """Configure CMake arguments and build a wheel."""
    with wheel_settings(config_settings, state="wheel") as settings:
        return _orig.build_wheel(wheel_directory, settings, metadata_directory)


def build_editable(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    """Configure CMake arguments and build an editable wheel."""
    with wheel_settings(config_settings, state="editable") as settings:
        return _orig.build_editable(wheel_directory, settings, metadata_directory)
