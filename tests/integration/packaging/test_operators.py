# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify the native operator libraries delivered with a Python installation."""

from pathlib import (
    Path,
)

import pytest

from tools.ci import (
    verify_runtime,
)


@pytest.mark.cpu_ci
def test_core_libraries(tmp_path: Path) -> None:
    """An accelerator build needs its own standalone core even with CPU PyTorch."""
    verify_runtime._check_core_library(tmp_path, "cpu")
    with pytest.raises(AssertionError):
        verify_runtime._check_core_library(tmp_path, "cuda")
    (tmp_path / "libdeepmd_op_cuda.so").touch()
    verify_runtime._check_core_library(tmp_path, "cuda")
    with pytest.raises(AssertionError):
        verify_runtime._check_core_library(tmp_path, "cpu")


@pytest.mark.cpu_ci
def test_rocm_registrations(monkeypatch: pytest.MonkeyPatch) -> None:
    """ROCm exposes shared GPU kernels through CUDA but omits NVIDIA kernels."""

    def registered(op: str, key: str) -> bool:
        return key == "CPU" or op in {
            "deepmd::tabulate_points",
            "deepmd_export::border_op",
        }

    monkeypatch.setattr(verify_runtime, "_has_dispatch_kernel", registered)
    verify_runtime._check_registrations("rocm")
    with pytest.raises(AssertionError):
        verify_runtime._check_registrations("cpu")
    with pytest.raises(AssertionError):
        verify_runtime._check_registrations("cuda")


@pytest.mark.cpu_ci
def test_missing_training_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing node preparation must fail before the CUDA graph test can skip."""
    monkeypatch.setattr(
        verify_runtime,
        "_has_dispatch_kernel",
        lambda op, key: (op, key) != ("deepmd_train::nodes", "CUDA"),
    )
    with pytest.raises(AssertionError, match="deepmd_train::nodes"):
        verify_runtime._check_registrations("cuda")


def test_verify_runtime_loaded_registrations() -> None:
    """Validate verify_runtime operator names against the loaded operator library."""
    from deepmd.build_info import (
        GLOBAL_CONFIG,
    )
    from deepmd.execution.runtime import (
        cxx_op,
    )

    if not cxx_op.ENABLE_CUSTOMIZED_OP:
        pytest.skip("Native PyTorch operator library not built")
    pt_device = GLOBAL_CONFIG["pt_device"]
    verify_runtime._check_registrations(pt_device)
    wrong = "cpu" if pt_device != "cpu" else "cuda"
    with pytest.raises(AssertionError):
        verify_runtime._check_registrations(wrong)
