# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read the installed version or the source checkout version."""

try:
    from deepmd.files._version import version as __version__
except ModuleNotFoundError:
    # An uninstalled checkout has no generated version module.
    from pathlib import (
        Path,
    )

    __version__ = (Path(__file__).parents[4] / "VERSION").read_text().strip()
