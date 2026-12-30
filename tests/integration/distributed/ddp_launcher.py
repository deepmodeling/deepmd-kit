# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind the device of a spawned process before importing DeePMD-kit."""

import importlib
import os
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import torch
import torch.distributed as dist


def launch_worker(
    rank: int,
    module_name: str,
    worker: str,
    root: Path,
    device: str,
    shared: bool,
    args: tuple[Any, ...],
) -> None:
    """Run a two-rank test with a private rendezvous and rank-local outputs."""
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = "2"
    if device == "cuda":
        torch.cuda.set_device(rank)
    module = importlib.import_module(module_name)
    expected = torch.device("cuda", rank) if device == "cuda" else torch.device("cpu")
    assert module.DEVICE == expected
    # Only checkpoint round trips need a shared working directory. Separate
    # directories make it possible to catch stray writes by non-chief ranks.
    directory = root if shared else root / str(rank)
    directory.mkdir(exist_ok=True)
    os.chdir(directory)
    dist.init_process_group(
        backend="nccl" if device == "cuda" else "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
    )
    try:
        result = getattr(module, worker)(rank, *args)
        torch.save(result, root / f"{rank}.pt")
    finally:
        dist.destroy_process_group()
