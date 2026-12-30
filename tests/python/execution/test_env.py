# SPDX-License-Identifier: LGPL-3.0-or-later
import runpy
import sys

import pytest
import torch

from deepmd.execution.runtime import (
    threads,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
    resolve_device,
)


def test_execution_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit index overrides the local rank and must refer to a visible GPU."""
    monkeypatch.delenv("DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device() == torch.device("cpu")
    monkeypatch.setenv("DEVICE", "cuda")
    with pytest.raises(RuntimeError, match=r"cuda.*unavailable"):
        resolve_device()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert resolve_device() == torch.device("cuda:1")
    assert resolve_device("cuda") == torch.device("cuda:0")
    monkeypatch.setenv("DEVICE", "cuda:0")
    assert resolve_device() == torch.device("cuda:0")
    assert resolve_device("cpu") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="cuda:256"):
        resolve_device("cuda:256")
    with pytest.raises(ValueError, match="meta"):
        resolve_device("meta")


def test_nvidia_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tracing on CPU respects the target vendor even when no GPU is visible."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "cuda", "12.0")
    assert is_nvidia(torch.device("cuda:1"))
    assert not is_nvidia("cpu")
    monkeypatch.setattr(torch.version, "cuda", None)
    assert not is_nvidia("cuda")
    monkeypatch.setattr(torch.version, "hip", "6.0")
    assert not is_nvidia("cuda")


def test_has_op_checks_device_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepmd.execution.runtime import (
        cxx_op,
    )

    assert cxx_op.has_op("ragged_nv_prep_and_count", "cpu") is False
    assert cxx_op.has_op("neighbor_search", "mps") is False
    monkeypatch.setattr(
        torch.ops.deepmd, "fake_py_fallback", lambda: None, raising=False
    )
    assert cxx_op.has_op("fake_py_fallback", "cpu") is False
    assert cxx_op.has_op("fake_py_fallback", "cuda") is False


def test_threads_already_initialized(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A host that already owns the thread pools can still load the runtime."""

    def initialized(count: int) -> None:
        raise RuntimeError("thread pool already initialized")

    monkeypatch.setattr(threads, "get_default_nthreads", lambda: (1, 1))
    for pool in ("num_interop_threads", "num_threads"):
        monkeypatch.setattr(torch, f"get_{pool}", lambda: 2)
        monkeypatch.setattr(torch, f"set_{pool}", initialized)
    monkeypatch.delitem(sys.modules, "deepmd.execution.runtime.env", raising=False)
    runpy.run_module("deepmd.execution.runtime.env")
    assert "Could not set torch interop threads" in caplog.text
    assert "Could not set torch intra threads" in caplog.text


def test_growth_tracks_the_inference_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CUDA-capable host still runs bounded CPU batches."""
    from deepmd.execution.runtime import (
        env,
    )
    from deepmd.execution.runtime.batch_size import AutoBatchSize as TorchBatchSize

    assert TorchBatchSize().is_gpu_available() == (env.DEVICE.type == "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    assert not TorchBatchSize().is_gpu_available()
    assert TorchBatchSize(device=torch.device("cuda")).is_gpu_available()
