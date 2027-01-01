# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind kernel tests to the execution target and isolate reference settings."""

from collections.abc import (
    Iterator,
)

import pytest
import torch

from deepmd.execution.kernels.dispatch import (
    triton_available,
)
from deepmd.execution.runtime.target import (
    backend_device,
    cuda_device,
)

from ...support.dpa4_kernels import portable_baseline as portable_baseline


@pytest.fixture(autouse=True)
def kernel_device() -> Iterator[None]:
    """Keep unindexed tensors, capability queries and launches on the same GPU."""
    with cuda_device(backend_device()):
        yield


@pytest.fixture
def triton_device() -> None:
    if not triton_available(backend_device()):
        pytest.skip("Triton must support the target GPU")


@pytest.fixture
def native_bf16() -> None:
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Native CUDA bfloat16 is required")
