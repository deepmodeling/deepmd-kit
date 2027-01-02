# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 Triton kernels for NVIDIA GPUs.

The package check concerns the DSL only. Device and driver selection
belong to the execution target. Importing a kernel registers its operators.

Inference operators use functional ``torch.library.triton_op`` registrations.
Their fake implementations preserve symbolic shapes during tracing. Inductor
can lower the wrapped launches and package them for the C++ runtime.
Triton helpers called inside a kernel must be defined in the same module
for name resolution during archive precompilation.
"""

import torch

from deepmd.execution.runtime.target import (
    is_nvidia,
)

try:
    import triton.language  # noqa: F401
except ImportError:
    TRITON_AVAILABLE = False
else:
    TRITON_AVAILABLE = True

__all__ = ["TRITON_AVAILABLE", "has_no_edges", "supports_tensor", "tile_width"]


def supports_tensor(tensor: torch.Tensor) -> bool:
    """Check the runtime operand of a mixed-precision DPA4 Triton operator."""
    return (
        TRITON_AVAILABLE
        and is_nvidia(tensor.device)
        and tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


def has_no_edges(n_edge: int | torch.SymInt) -> bool:
    """Detect empty eager inputs without guarding symbolic edge counts."""
    return type(n_edge) is int and n_edge == 0


def tile_width(value: int) -> int:
    """Round static dimensions to a power of two that supports tl.dot."""
    return 1 << max(4, (int(value) - 1).bit_length())
