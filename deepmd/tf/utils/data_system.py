# SPDX-License-Identifier: LGPL-3.0-or-later
"""Alias for backward compatibility."""

from deepmd.data.sampling import (
    prob_sys_size_ext,
    process_sys_probs,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)

__all__ = [
    "DeepmdDataSystem",
    "prob_sys_size_ext",
    "process_sys_probs",
]
