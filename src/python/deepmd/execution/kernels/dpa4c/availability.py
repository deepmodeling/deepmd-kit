# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compiled DPA4C layouts on the selected device."""

from typing import (
    Any,
)

import torch

from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
)


def cuda_shape_available(descriptor: Any) -> bool:
    """Check the compiled width, degree and spin layout on CUDA."""
    if not is_nvidia(backend_device_type()):
        return True
    has_blocks = int(getattr(descriptor, "n_blocks", 1)) > 1
    fn = getattr(torch.ops.deepmd, "dpa4c_shape_compiled", None)
    if fn is None:
        return True
    spin = getattr(descriptor, "spin", None)
    if spin is None:
        spin_mode_int = 0
    else:
        is_orbit = str(getattr(descriptor, "spin_mode", "orbit")) == "orbit"
        spin_mode_int = 1 if is_orbit else 2
    return bool(
        fn(
            int(descriptor.channels),
            int(descriptor.lmax),
            has_blocks,
            spin_mode_int,
        )
    )
