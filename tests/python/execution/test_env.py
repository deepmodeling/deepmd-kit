# SPDX-License-Identifier: LGPL-3.0-or-later
import runpy
import sys
import warnings
from concurrent.futures import (
    ThreadPoolExecutor,
)
from threading import (
    Event,
)

import numpy as np
import pytest
import torch

from deepmd.device import (
    host_tensor,
    resolve_device,
)
from deepmd.execution.runtime import (
    threads,
)
from deepmd.execution.runtime.batching import (
    AutoBatchSize,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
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


def test_host_tensor_storage() -> None:
    """Borrow Torch-compatible arrays and normalize unsupported host views."""
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    staged = host_tensor(arr, device="cpu")
    assert staged.dtype == torch.float32 and staged.data_ptr() == arr.ctypes.data
    strided = arr[:, ::2]
    view = host_tensor(strided, device="cpu")
    assert view.data_ptr() == strided.ctypes.data
    np.testing.assert_array_equal(view.numpy(), strided)
    reversed_rows = arr[::-1]
    np.testing.assert_array_equal(
        host_tensor(reversed_rows, device="cpu").numpy(), reversed_rows
    )
    column = np.ndarray((6, 1), dtype=arr.dtype, buffer=arr, strides=(4, 1))
    packed = host_tensor(column, device="cpu")
    assert packed.data_ptr() == column.ctypes.data
    np.testing.assert_array_equal(packed.numpy(), column)

    ro, be = np.broadcast_to(arr[:1], (2, 3)), arr.astype(">f4")[::-1][1:2]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ro_t, be_t = host_tensor(ro, device="cpu"), host_tensor(be, device="cpu")
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert ro_t.dtype == be_t.dtype == torch.float32
    np.testing.assert_array_equal(ro_t.numpy(), ro)
    np.testing.assert_array_equal(be_t.numpy(), be)


def test_parameter_placement() -> None:
    """Host tracing overrides live parameter placement only inside its scope."""
    from deepmd.dpmodel.nn.network import (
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


@pytest.mark.native_cpu_ci
def test_has_op_checks_device_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepmd.execution.runtime import (
        cxx_op,
    )

    with torch.library._scoped_library("device_probe", "DEF") as library:
        library.define("square(Tensor x) -> Tensor")
        library.impl("square", torch.square, "CPU")
        assert cxx_op.has_op("square", "cpu", namespace="device_probe")
        assert not cxx_op.has_op("square", "cuda", namespace="device_probe")
    assert not cxx_op.has_op("square", "cpu", namespace="device_probe")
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

    assert AutoBatchSize().is_gpu_available() == (env.DEVICE.type == "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    assert not AutoBatchSize().is_gpu_available()
    assert AutoBatchSize(device=torch.device("cuda")).is_gpu_available()


def test_inference_settings(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    """Validate only the effective kernel switches and allow an untiled run."""
    from deepmd.execution.kernels.dispatch import (
        use_cute_infer,
        use_cutile_infer,
    )
    from deepmd.execution.kernels.fitting.graph import (
        node_tile,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    for name, enabled in (
        ("DP_CUTE_INFER", use_cute_infer),
        ("DP_CUTILE_INFER", use_cutile_infer),
    ):
        monkeypatch.setenv(name, "nooo")
        with pytest.raises(ValueError, match=f"{name}.*nooo"):
            enabled()
        with kernel_target(nvidia_target, trace_levels={name: " OFF "}):
            assert not enabled()
        with kernel_target(torch.device("cpu")):
            assert not enabled()
    for value in ("-1", "small"):
        monkeypatch.setenv("DP_NODE_TILE", value)
        with pytest.raises(ValueError, match=f"DP_NODE_TILE.*{value}"):
            node_tile()
    monkeypatch.setenv("DP_NODE_TILE", "0")
    assert node_tile() == 0


def test_batch_backoff_stops_at_the_callers_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an allocation failure in the current batch warrants a retry."""
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "8")
    batches = AutoBatchSize(device=torch.device("cpu"))

    def evaluate(frames: int, start: int) -> tuple[int, int]:
        if frames > 2:
            raise RuntimeError("forward failed") from torch.OutOfMemoryError()
        return frames, start

    assert batches.execute(evaluate, 5, 2) == (0, None)
    assert batches.execute(evaluate, 5, 2) == (2, 5)
    failure = RuntimeError("forward failed")

    def unrelated(frames: int, start: int) -> tuple[int, int]:
        raise failure

    try:
        raise torch.OutOfMemoryError
    except torch.OutOfMemoryError:
        with pytest.raises(RuntimeError) as caught:
            batches.execute(unrelated, 7, 2)
    assert caught.value is failure
    assert batches.current_batch_size == 4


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
