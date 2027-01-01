# SPDX-License-Identifier: LGPL-3.0-or-later
"""NVIDIA implementations of DPA4 interactions and their pullbacks."""

from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

from deepmd.execution.kernels.matching.registration import (
    bind_operator,
    operator_available,
)


def bind_inference(
    name: str,
    fake: Callable[..., Any],
    backward_fake: Callable[..., Any],
    *,
    backward: Callable[..., Any],
    setup_context: Callable[..., Any],
) -> tuple[str, str]:
    """Register and identify an inference operator and its coordinate pullback."""
    pullback = f"{name}_backward"
    bind_operator(name, fake, backward=backward, setup_context=setup_context)
    bind_operator(pullback, backward_fake)
    return name, pullback


def supports_inference(operators: tuple[str, str]) -> bool:
    """Check both CUDA implementations before selecting the pair."""
    return all(operator_available(name, device="cuda") for name in operators)
