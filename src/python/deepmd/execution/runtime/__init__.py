# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the PyTorch release when a workflow enters tensor execution."""

import torch
from packaging.specifiers import (
    SpecifierSet,
)
from packaging.version import (
    Version,
)

TORCH_VERSION = Version(torch.__version__)
if TORCH_VERSION not in SpecifierSet(">=2.13,<2.15", prereleases=False):
    raise RuntimeError(
        f"DeePMD-kit requires PyTorch 2.13.x or 2.14.x, found {TORCH_VERSION}."
    )

__all__ = ["TORCH_VERSION", "torch"]
