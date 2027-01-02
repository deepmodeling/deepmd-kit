# SPDX-License-Identifier: LGPL-3.0-or-later
"""Report the training environment and model size."""

from __future__ import (
    annotations,
)

import logging
import os
import socket
from typing import (
    TYPE_CHECKING,
)

import deepmd
from deepmd.dpmodel.definition.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.files.citation import (
    SOFTWARE_KEY,
    bibliography,
)
from deepmd.tensors.device import (
    default_device,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )

    import torch

    from deepmd.train.session.tasks import (
        TrainingTask,
    )

log = logging.getLogger(__name__)

_WELCOME = (
    r" _____               _____   __  __  _____           _     _  _   ",
    r"|  __ \             |  __ \ |  \/  ||  __ \         | |   (_)| |  ",
    r"| |  | |  ___   ___ | |__) || \  / || |  | | ______ | | __ _ | |_ ",
    r"| |  | | / _ \ / _ \|  ___/ | |\/| || |  | ||______|| |/ /| || __|",
    r"| |__| ||  __/|  __/| |     | |  | || |__| |        |   < | || |_ ",
    r"|_____/  \___| \___||_|     |_|  |_||_____/         |_|\_\|_| \__|",
)


def log_training_summary() -> None:
    """Report the build, execution device and distributed training environment."""
    import torch

    distributed = (
        torch.distributed.is_available() and torch.distributed.is_initialized()
    )
    if distributed and torch.distributed.get_rank() != 0:
        return
    device = default_device()
    build_info = {
        "Installed to": "\n".join(deepmd.__path__),
        "DeePMD-kit": deepmd.__version__,
        "Interface Precision": GLOBAL_NP_FLOAT_PRECISION.__name__,
        "PT Ver": f"v{torch.__version__}-g{torch.version.git_version[:11]}",
    }
    build_info["Running on"] = socket.gethostname()
    build_info["Computing Device"] = str(device).upper()
    if device.type == "cuda":
        build_info["Device Name"] = torch.cuda.get_device_name(device)
    if torch.version.cuda is not None:
        build_info["CUDA_VISIBLE_DEVICES"] = os.environ.get(
            "CUDA_VISIBLE_DEVICES", "unset"
        )
    if torch.version.hip is not None:
        build_info["HIP_VISIBLE_DEVICES"] = os.environ.get(
            "HIP_VISIBLE_DEVICES", "unset"
        )
    if torch.version.cuda is not None or torch.version.hip is not None:
        build_info["Visible GPU Count"] = str(torch.cuda.device_count())

    world_size = str(torch.distributed.get_world_size()) if distributed else "1"
    processes = f"{world_size} total"
    local_size = os.environ.get("LOCAL_WORLD_SIZE", "1" if world_size == "1" else None)
    if local_size is not None:
        processes += f", {local_size} on this node"
    build_info["Distributed Processes"] = processes

    build_info["Num Intra Threads"] = str(torch.get_num_threads())
    build_info["Num Inter Threads"] = str(torch.get_num_interop_threads())
    width = max(map(len, build_info)) + 2
    value_width = max(
        len(line) for value in build_info.values() for line in value.split("\n")
    )
    divider = "-" * (width + value_width)
    for line in _WELCOME:
        log.info(line)
    log.info("Please cite %s.", bibliography()[SOFTWARE_KEY].split("\n", 1)[0])
    log.info(divider)
    for key, value in build_info.items():
        for index, line in enumerate(value.split("\n")):
            label = f"{key}: " if index == 0 else ""
            log.info("%-*s%s", width, label, line)
    log.info(divider)


def log_parameter_counts(
    counts: Mapping[str, tuple[int, int]],
    *,
    multi_task: bool,
) -> None:
    """Log the parameter count of every task.

    Parameters
    ----------
    counts : Mapping[str, tuple[int, int]]
        The ``(trainable, total)`` parameter count of each task, keyed by task
        key and ordered as the trainer orders its tasks.
    multi_task : bool
        Whether the run trains named task branches.
    """
    if not multi_task:
        trainable, total = next(iter(counts.values()))
        log.info(
            f"Model Params:  {total / 1e6:.3f} M   (Trainable: {trainable / 1e6:.3f} M)"
        )
        return
    log.info(
        "Counts are per task. Summing them can count shared parameters more than once."
    )
    for task_key, (trainable, total) in counts.items():
        log.info(
            f"Model Params [{task_key}]: {total / 1e6:.3f} M   "
            f"(Trainable: {trainable / 1e6:.3f} M)"
        )


def log_hessian_precision(
    tasks: Mapping[str, TrainingTask],
    *,
    amp_dtype: torch.dtype | None,
    matmul_precision: str,
) -> None:
    """Report precision settings overridden by Hessian supervision."""
    import torch

    disabled = []
    if amp_dtype in (torch.bfloat16, torch.float16):
        disabled.append("AMP autocast")
    if matmul_precision != "highest":
        disabled.append("TF32")
    keys = [key for key, task in tasks.items() if task.loss.hessian_method is not None]
    if disabled and keys:
        modes = " and ".join(disabled)
        if len(tasks) > 1:
            modes += f" for {', '.join(map(repr, keys))}"
        log.info(
            "Hessian supervision disables %s. Model precision is preserved.", modes
        )


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    """Count trainable and total parameter elements in a single traversal."""
    trainable = total = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return trainable, total
