# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit device parameters and kernel controls."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import pytest

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch


CPU = pytest.param("cpu", marks=pytest.mark.cpu_ci)
CUDA = pytest.param("cuda", marks=pytest.mark.cuda_ci)
DEVICES = (CPU, CUDA)
NATIVE_DEVICES = (pytest.param("cpu", marks=pytest.mark.native_cpu_ci), CUDA)


@pytest.fixture
def mps_target(monkeypatch: pytest.MonkeyPatch) -> torch.device:
    """Exercise MPS selection and dtype checks without allocating device storage."""
    import torch

    target = torch.device("mps:0")

    def capabilities(device: torch.device) -> dict[str, set[torch.dtype]]:
        assert device == target
        return {
            "supported_dtypes": {torch.float32, torch.int32, torch.int64, torch.bool}
        }

    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "get_device_capability", capabilities)
    return target


@pytest.fixture
def cpu_policy(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Select the CPU before resolving the process device for a host-only test."""
    from deepmd.tensors.device import (
        default_device,
    )

    monkeypatch.setenv("DEVICE", "cpu")
    default_device.cache_clear()
    try:
        yield
    finally:
        default_device.cache_clear()


@pytest.fixture
def nvidia_target(
    monkeypatch: pytest.MonkeyPatch, cpu_policy: None
) -> Iterator[torch.device]:
    """Trace host tensors under the NVIDIA export policy without launching kernels."""
    import torch

    from deepmd.dpmodel.nn.state.parameters import (
        parameter_placement,
    )

    host = torch.device("cpu")
    monkeypatch.setattr(torch.version, "cuda", "12.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with parameter_placement(host):
        yield torch.device("cuda")


@pytest.fixture
def calibrated_so2_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the calibration GPU's compute-to-bandwidth ratio for SO(2) dispatch."""
    from deepmd.execution.kernels.device.nv.dpa4.cuda import (
        so2_conv,
    )

    monkeypatch.setattr(so2_conv, "_device_ridge_scale", lambda: 1.0)


@pytest.fixture
def kernel_device() -> Iterator[None]:
    """Keep unindexed tensors, capability queries and launches on the same GPU."""
    from deepmd.execution.runtime.target import (
        backend_device,
        cuda_device,
    )

    with cuda_device(backend_device()):
        yield


@pytest.fixture
def triton_device(kernel_device: None) -> None:
    from deepmd.execution.kernels.device.nv.launch.policy import (
        triton_available,
    )
    from deepmd.execution.runtime.target import (
        backend_device,
    )

    if not triton_available(backend_device()):
        pytest.skip("Triton must support the target GPU")


@pytest.fixture
def native_bf16(kernel_device: None) -> None:
    import torch

    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Native CUDA bfloat16 is required")


@pytest.fixture
def portable_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.support.execution.dpa4_kernels import (
        disable_kernel_levels,
    )

    disable_kernel_levels(monkeypatch)
