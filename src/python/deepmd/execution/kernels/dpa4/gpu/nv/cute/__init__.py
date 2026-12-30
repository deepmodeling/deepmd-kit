# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fused CuTe-DSL SO(2) value path for DPA4 Python inference.

The kernels keep rotation, radial mixing and the gated stack on chip.
The backward recomputes the intermediate values. Runtime compilation
requires CUTLASS and a CUDA driver, so this path is unavailable in
standalone deployment programs.
"""

from __future__ import (
    annotations,
)

from .forward import (
    SEZM_CUTE_AVAILABLE,
)
from .operator import (
    make_cute_value_path,
)

__all__ = [
    "SEZM_CUTE_AVAILABLE",
    "make_cute_value_path",
]
