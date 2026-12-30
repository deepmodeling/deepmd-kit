# SPDX-License-Identifier: LGPL-3.0-or-later
"""Installed native library directory and build metadata."""

from configparser import (
    ConfigParser,
)
from pathlib import (
    Path,
)

import deepmd.lib

SHARED_LIB_DIR = Path(deepmd.lib.__path__[0])
CONFIG_FILE = SHARED_LIB_DIR / "run_config.ini"


def _get_package_constants() -> dict[str, str]:
    """Read the configuration installed alongside the native libraries."""
    config = ConfigParser(interpolation=None)
    with CONFIG_FILE.open() as stream:
        config.read_file(stream)
    return dict(config.items("CONFIG"))


GLOBAL_CONFIG = _get_package_constants()
