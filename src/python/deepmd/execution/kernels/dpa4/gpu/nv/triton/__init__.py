# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 Triton kernels for NVIDIA GPUs.

The package check concerns the DSL only. Device and driver selection
belong to the execution target. Importing a kernel registers its operators.
"""

import torch

from deepmd.execution.runtime.device import (
    is_nvidia,
)

try:
    import triton.language  # noqa: F401
except ImportError:
    TRITON_AVAILABLE = False
else:
    TRITON_AVAILABLE = True

__all__ = ["TRITON_AVAILABLE", "supports_tensor"]


def supports_tensor(tensor: torch.Tensor) -> bool:
    """Check the runtime operand of a mixed-precision DPA4 Triton operator."""
    return (
        TRITON_AVAILABLE
        and is_nvidia(tensor.device)
        and tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
