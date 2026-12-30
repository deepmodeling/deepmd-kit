# SPDX-License-Identifier: LGPL-3.0-or-later
"""DeePMD-kit models, training and molecular simulation."""

try:
    from deepmd._version import version as __version__
except ImportError:
    from deepmd.__about__ import (
        __version__,
    )

__all__ = ["__version__"]
