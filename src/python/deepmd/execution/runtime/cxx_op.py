# SPDX-License-Identifier: LGPL-3.0-or-later
"""Load DeePMD-kit PyTorch operators and query device registrations."""

import torch

from deepmd._library import (
    load,
)

_DISPATCH_KEYS: dict[str, str] = {"cpu": "CPU", "cuda": "CUDA"}


def has_op(
    op_name: str,
    device: str | torch.device = "cpu",
    *,
    namespace: str = "deepmd",
    allow_composite: bool = True,
) -> bool:
    """Check for a device kernel or an allowed device-independent decomposition.

    A schema alone can describe an operator built for another device. A
    composite implementation can serve ordinary calls, while a fused engine
    requires registration under the target device's own dispatch key.
    Registration alone does not imply that a GPU is visible or that the
    PyTorch build supports a vendor-specific implementation.
    """
    kind = device.type if isinstance(device, torch.device) else device
    if kind not in _DISPATCH_KEYS:
        kind = torch.device(kind).type
    dispatch_key = _DISPATCH_KEYS.get(kind)
    if dispatch_key is None:
        return False
    if load() is None:
        return False
    qualified = f"{namespace}::{op_name}"
    if not torch._C._dispatch_has_kernel(qualified):
        return False
    if torch._C._dispatch_has_kernel_for_dispatch_key(qualified, dispatch_key):
        return True
    return allow_composite and torch._C._dispatch_has_kernel_for_dispatch_key(
        qualified, "CompositeImplicitAutograd"
    )
