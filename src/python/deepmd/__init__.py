# SPDX-License-Identifier: LGPL-3.0-or-later
"""DeePMD-kit models, training and molecular simulation."""

try:
    from deepmd._version import version as __version__
except ModuleNotFoundError:
    # An uninstalled checkout has no generated version module.
    from pathlib import (
        Path,
    )

    __version__ = (Path(__file__).parents[3] / "VERSION").read_text().strip()

__all__ = ["__version__"]
