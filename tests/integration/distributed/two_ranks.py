# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind each distributed worker's device before importing DeePMD-kit."""

import importlib
import os
import time
from collections.abc import (
    Callable,
)
from datetime import (
    timedelta,
)
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    Any,
)

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _launch_worker(
    rank: int,
    module_name: str,
    worker: str,
    root: Path,
    device: str,
    shared: bool,
    timeout: int | None,
    args: tuple[Any, ...],
) -> None:
    os.environ["DEVICE"] = device
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = "2"
    if device == "cuda":
        torch.cuda.set_device(rank)
    else:
        torch.set_num_threads(1)

    from deepmd.execution.runtime.env import (
        DEVICE,
    )

    expected = torch.device("cuda", rank) if device == "cuda" else torch.device("cpu")
    assert DEVICE == expected
    module = importlib.import_module(module_name)
    # Private output directories expose stray writes by non-chief ranks.
    directory = root if shared else root / str(rank)
    directory.mkdir(exist_ok=True)
    os.chdir(directory)
    dist.init_process_group(
        backend="nccl" if device == "cuda" else "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=None if timeout is None else timedelta(seconds=timeout),
    )
    try:
        result = getattr(module, worker)(rank, *args)
        if result is not None:
            torch.save(result, root / f"{rank}.pt")
    finally:
        dist.destroy_process_group()


def spawn_two_ranks(
    worker: Callable[..., dict | None],
    root: Path,
    *args: Any,
    device: str = "cpu",
    shared: bool = True,
    timeout: int | None = None,
) -> None:
    """Run a pair of workers, optionally bounding stalled checkpoint collectives."""
    context = mp.spawn(
        _launch_worker,
        args=(worker.__module__, worker.__name__, root, device, shared, timeout, args),
        nprocs=2,
        join=timeout is None,
    )
    if timeout is None:
        return
    try:
        # The outer deadline also bounds failures outside process-group calls.
        deadline = time.monotonic() + 120
        while not context.join(timeout=max(0, deadline - time.monotonic())):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Checkpoint workers did not finish within 120 seconds"
                )
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join(timeout=10)


def run_two_ranks(
    worker: Callable[..., dict], *args: Any, shared: bool = False
) -> tuple[dict, dict]:
    """Collect both CPU snapshots before releasing the workers' output directory."""
    from deepmd.execution.runtime.env import (
        DEVICE,
    )

    with TemporaryDirectory() as directory:
        root = Path(directory)
        spawn_two_ranks(worker, root, *args, device=DEVICE.type, shared=shared)
        return (
            torch.load(root / "0.pt", weights_only=True),
            torch.load(root / "1.pt", weights_only=True),
        )
