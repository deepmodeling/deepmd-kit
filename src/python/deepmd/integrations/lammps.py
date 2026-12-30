# SPDX-License-Identifier: LGPL-3.0-or-later
"""Discover the LAMMPS plugin in a DeePMD-kit installation."""

from deepmd.build_info import (
    GLOBAL_CONFIG,
)
from deepmd.integrations.runtime import (
    get_op_dir,
)


def get_plugin_dir() -> str:
    """Expose a LAMMPS plugin only for builds that include it."""
    return get_op_dir() if GLOBAL_CONFIG.get("lammps_version") else ""
