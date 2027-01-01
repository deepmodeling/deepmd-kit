# SPDX-License-Identifier: LGPL-3.0-or-later
import subprocess
import sys
from concurrent.futures import (
    ThreadPoolExecutor,
)
from threading import (
    Event,
)

import pytest
import torch

from deepmd.execution.runtime import (
    threads,
)
from deepmd.execution.runtime.batching import (
    AutoBatchSize,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
    ValidationPolicy,
    activation_checkpointing_enabled,
    evaluation_amp_enabled,
    prediction_precision,
    validation_policy,
)


def test_parameter_placement() -> None:
    """Host tracing overrides live parameter placement only inside its scope."""
    from deepmd.dpmodel.nn.layers.network import (
        NativeLayer,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    with kernel_target(torch.device("meta")):
        assert NativeLayer(1, 1).w.is_meta
        with kernel_target(torch.device("cuda"), trace_levels={}):
            assert NativeLayer(1, 1).w.device.type == "cpu"
        assert NativeLayer(1, 1).w.is_meta


def test_overlapping_matmul_precision() -> None:
    """Only the last forward restores the host's process-wide setting."""
    host = torch.get_float32_matmul_precision()
    level = "high" if host != "high" else "medium"
    device = torch.device("cuda")
    first = MatmulPrecisionPolicy(False, device=device, eval_precision=level)
    second = MatmulPrecisionPolicy(False, device=device, eval_precision=level)
    entered, released = Event(), Event()

    def evaluate() -> None:
        with second.applied(training=False):
            entered.set()
            assert released.wait(10)
            assert torch.get_float32_matmul_precision() == level
            with pytest.raises(ValueError, match="projection"):
                with second.projected("exact"):
                    assert torch.get_float32_matmul_precision() == "highest"
                    raise ValueError("projection")
            assert torch.get_float32_matmul_precision() == level

    with ThreadPoolExecutor(max_workers=1) as pool:
        with first.applied(training=False):
            result = pool.submit(evaluate)
            assert entered.wait(10)
        released.set()
        result.result(timeout=10)
    assert torch.get_float32_matmul_precision() == host


@pytest.mark.parametrize(
    ("device", "dtype"),
    [
        ("cpu", torch.bfloat16),
        pytest.param("cuda", torch.float16, marks=pytest.mark.cuda_ci),
        pytest.param("cuda", torch.bfloat16, marks=pytest.mark.cuda_ci),
    ],
)
def test_projected_autocast(device: str, dtype: torch.dtype) -> None:
    """Nested projections protect the forward, recomputation and pullback."""
    from torch.utils.checkpoint import (
        checkpoint,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda" and dtype == torch.bfloat16:
        if not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA BF16 unavailable")
    outer = MatmulPrecisionPolicy(False, device=torch.device("cpu"))
    policy = MatmulPrecisionPolicy(True, device=torch.device(device))
    weight = torch.eye(2, device=device, dtype=torch.float32, requires_grad=True)
    calls = []

    def compute(x: torch.Tensor) -> torch.Tensor:
        calls.append(torch.is_autocast_enabled(device))
        return (x @ x).sin()

    with outer.projected("exact"), torch.autocast(device, dtype=dtype):
        with pytest.raises(ValueError, match="projection"):
            with policy.projected("exact"):
                result = checkpoint(compute, weight, use_reentrant=False)
                assert result.dtype == torch.float32
                (grad,) = torch.autograd.grad(result.sum(), weight)
                assert calls == [False, False]
                torch.testing.assert_close(grad, 2 * weight.cos())
                raise ValueError("projection")
        assert torch.is_autocast_enabled(device)
        assert torch.get_autocast_dtype(device) == dtype


def test_process_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """A host can import execution before selecting a device or configuring pools."""
    monkeypatch.setenv("DEVICE", "cuda:256")
    monkeypatch.setenv("DP_INTERFACE_PREC", "")
    monkeypatch.setenv("DP_INTRA_OP_PARALLELISM_THREADS", "2")
    monkeypatch.setenv("DP_INTER_OP_PARALLELISM_THREADS", "2")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
from unittest.mock import patch

import torch

with (
    patch.object(torch, "get_num_threads", return_value=1),
    patch.object(torch, "get_num_interop_threads", return_value=1),
    patch.object(torch, "set_num_threads") as intra,
    patch.object(torch, "set_num_interop_threads") as inter,
    patch.object(torch.cuda, "is_available") as available,
):
    from deepmd.execution.runtime.batching import AutoBatchSize
    from deepmd.infer import prediction_precision
    from deepmd.dpmodel.definition.precision import get_xp_precision

    assert get_xp_precision(torch, "default") == torch.float64
    assert prediction_precision("cpu").dtype == torch.float64
    os.environ["DEVICE"] = "cpu"
    assert not AutoBatchSize().is_gpu_available()
    available.assert_not_called()
    intra.assert_not_called()
    inter.assert_not_called()
""",
        ],
        check=True,
    )


def test_prediction_inside_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A new source session resolves its own settings even during validation."""
    monkeypatch.setenv("DP_AMP_INFER", "off")
    monkeypatch.setenv("DP_ACT_INFER", "yes")
    monkeypatch.setenv("DP_INTERFACE_PREC", "low")
    with validation_policy(ValidationPolicy(True, "high", True)):
        assert evaluation_amp_enabled()
        assert not activation_checkpointing_enabled()
        settings = prediction_precision("cpu")
        assert not settings.amp
        assert settings.activation_checkpointing
        assert settings.dtype == torch.float32
        monkeypatch.setenv("DP_INTERFACE_PREC", "")
        assert prediction_precision("cpu").dtype == torch.float64
    assert not evaluation_amp_enabled()
    assert activation_checkpointing_enabled()


def test_threads_already_initialized(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Explicit thread settings report conflicts with host-owned pools."""

    def initialized(count: int) -> None:
        raise RuntimeError("thread pool already initialized")

    monkeypatch.setattr(threads, "get_default_nthreads", lambda: (1, 1))
    for pool in ("num_interop_threads", "num_threads"):
        monkeypatch.setattr(torch, f"get_{pool}", lambda: 2)
        monkeypatch.setattr(torch, f"set_{pool}", initialized)
    threads.configure_threads()
    assert "Could not set torch interop threads" in caplog.text
    assert "Could not set torch intra threads" in caplog.text


def test_batch_cleanup_error_is_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cleanup failure must propagate even during an allocation failure."""
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "8")
    batches = AutoBatchSize(device=torch.device("cpu"))

    def evaluate(frames: int, start: int) -> tuple[int, int]:
        try:
            raise torch.OutOfMemoryError
        finally:
            raise RuntimeError("release failed")

    with pytest.raises(RuntimeError, match="release failed"):
        batches.execute(evaluate, 0, 2)
    assert batches.current_batch_size == 8
