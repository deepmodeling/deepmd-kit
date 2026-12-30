# SPDX-License-Identifier: LGPL-3.0-or-later
import runpy
import sys

import pytest
import torch

from deepmd.data.lmdb import (
    workers,
)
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


def test_lmdb_num_workers_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "12")
    assert workers.get_lmdb_num_workers() == 12


@pytest.mark.parametrize(
    ("configured", "expected_error"),
    [
        ("many", "must be a non-negative integer"),
        ("-1", "must be non-negative"),
    ],
)
def test_lmdb_num_workers_rejects_invalid_override(
    monkeypatch: pytest.MonkeyPatch,
    configured: str,
    expected_error: str,
) -> None:
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", configured)
    with pytest.raises(ValueError, match=expected_error):
        workers.get_lmdb_num_workers()


@pytest.mark.parametrize(
    ("configured", "expected_error"),
    [("many", "positive integer"), ("0", "must be positive")],
)
def test_lmdb_num_workers_rejects_invalid_local_world_size(
    monkeypatch: pytest.MonkeyPatch,
    configured: str,
    expected_error: str,
) -> None:
    monkeypatch.delenv("DP_LMDB_NUM_WORKERS", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", configured)
    with pytest.raises(ValueError, match=expected_error):
        workers.get_lmdb_num_workers()


def test_lmdb_num_workers_falls_back_without_affinity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DP_LMDB_NUM_WORKERS", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delattr(workers.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 12)
    assert workers.get_lmdb_num_workers() == 12


def test_lmdb_num_workers_partitions_node_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DP_LMDB_NUM_WORKERS", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(
        workers.os,
        "sched_getaffinity",
        lambda _pid: set(range(80)),
        raising=False,
    )
    assert workers.get_lmdb_num_workers() == 16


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
