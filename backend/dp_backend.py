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
    configure_scikit_build_env,
    resolve_build_config,
)
from .frameworks import (
    pt_build_requires,
    tf_build_requires,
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


def _build_requires() -> list[str]:
    resolve_build_config.cache_clear()
    config = resolve_build_config()
    requires = tf_build_requires(config) + pt_build_requires(config)
    if config.cibuildwheel and "mpich" not in requires:
        requires.append("mpich")
    return requires


def get_requires_for_build_wheel(
    config_settings: dict[str, Any] | None = None,
) -> list[str]:
    """Return PEP 517 build requirements for a wheel build."""
    return [*_orig.get_requires_for_build_wheel(config_settings), *_build_requires()]


def get_requires_for_build_editable(
    config_settings: dict[str, Any] | None = None,
) -> list[str]:
    """Return PEP 517 build requirements for an editable install."""
    return [*_orig.get_requires_for_build_editable(config_settings), *_build_requires()]


def prepare_metadata_for_build_wheel(
    metadata_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    """Configure CMake arguments and generate wheel metadata."""
    configure_scikit_build_env()
    return _orig.prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def prepare_metadata_for_build_editable(
    metadata_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    """Configure CMake arguments and generate editable-install metadata."""
    configure_scikit_build_env()
    return _orig.prepare_metadata_for_build_editable(
        metadata_directory, config_settings
    )


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    """Configure CMake arguments and build a wheel."""
    configure_scikit_build_env()
    return _orig.build_wheel(wheel_directory, config_settings, metadata_directory)


def build_editable(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    """Configure CMake arguments and build an editable wheel."""
    configure_scikit_build_env()
    return _orig.build_editable(wheel_directory, config_settings, metadata_directory)
