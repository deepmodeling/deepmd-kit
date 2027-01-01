# SPDX-License-Identifier: LGPL-3.0-or-later
"""NVIDIA implementations of DPA4 interactions and their pullbacks."""

from deepmd.execution.kernels.matching.registration import (
    operator_available,
)


def supports_inference(name: str, *, backward: bool = True) -> bool:
    """Check a CUDA forward and its optional analytical coordinate pullback."""
    return operator_available(name, device="cuda") and (
        not backward or operator_available(f"{name}_backward", device="cuda")
    )
