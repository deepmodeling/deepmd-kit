# SPDX-License-Identifier: LGPL-3.0-or-later
"""Checkpoint the consumed data cursors and random streams."""

from __future__ import (
    annotations,
)

from collections.abc import (
    Iterator,
    Mapping,
)
from contextlib import (
    contextmanager,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.sampling.plan import rng as sampling_rng

if TYPE_CHECKING:
    import torch


def make_task_rng(mode: str, seed: int | None, rank: int) -> np.random.Generator:
    """Keep the established seeded task sequence for each sampling mode."""
    task_seed = None if seed is None else seed % (2**32)
    if mode == "independent" and task_seed is not None:
        task_seed = [task_seed, rank]
    return np.random.default_rng(task_seed)


def task_rng_rank_state(
    mode: str, seed: int | None, rng: np.random.Generator
) -> dict[str, Any]:
    """Keep the configured data seed local even with a shared task stream."""
    state: dict[str, Any] = {"configured_seed": seed}
    if mode == "independent":
        state["task_rng"] = rng.bit_generator.state
    return state


def task_rng_checkpoint(
    mode: str,
    rng: np.random.Generator,
    ranks: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Record one synchronized task stream or an independent stream per rank."""
    progress = {
        "version": 2,
        "task_sampling": mode,
        "world_size": len(ranks),
        "ranks": ranks,
    }
    if mode == "synchronized":
        progress["task_rng"] = rng.bit_generator.state
    return progress


def validate_task_rng_checkpoint(
    progress: Mapping[str, Any], *, sampling: str, reset: bool
) -> tuple[int, list[Mapping[str, Any]]]:
    """Validate the layout and policy before reset or topology fallbacks."""
    if not isinstance(progress, Mapping):
        raise ValueError("Data-progress checkpoint must be a mapping.")
    if (
        type(progress.get("version")) is not int
        or progress["version"] not in (1, 2)
        or progress.get("task_sampling") not in ("synchronized", "independent")
    ):
        raise ValueError(
            "Unsupported distributed data-progress version or sampling mode."
        )
    world_size = progress.get("world_size")
    if type(world_size) is not int or world_size < 1:
        raise ValueError("Data-progress checkpoint world size must be positive.")
    ranks = progress.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != world_size:
        raise ValueError("Data-progress checkpoint must contain every rank.")
    if not all(isinstance(state, Mapping) for state in ranks):
        raise ValueError("Data-progress checkpoint rank states must be mappings.")
    if not reset and progress["task_sampling"] != sampling:
        raise ValueError(
            "Task sampling changed; set training.reset_data_progress=true."
        )
    return world_size, ranks


def restore_task_rng(
    progress: Mapping[str, Any], *, seed: int | None, rank: int, restart_streams: bool
) -> np.random.Generator:
    """Rebuild the stream without applying any state to a running trainer."""
    per_rank = progress["task_sampling"] == "independent"
    # Version 1 recorded only the chief's seed and required every rank to
    # match it. A missing version 2 rank seed cannot inherit that default.
    settings = (progress,) if progress["version"] == 1 else progress["ranks"]
    for index, state in enumerate(settings):
        if "configured_seed" not in state or (
            state["configured_seed"] is not None
            and type(state["configured_seed"]) is not int
        ):
            raise ValueError(f"Invalid or missing sampling seed for rank {index}.")
    if not restart_streams:
        saved = settings[0 if progress["version"] == 1 else rank]
        if saved["configured_seed"] != seed:
            raise ValueError(
                "Training data progress is incompatible: "
                f"training.seed changed on rank {rank}; "
                "set training.reset_data_progress=true to restart data sampling."
            )
    # All ranks validate the same snapshot. Reuse an isolated generator
    # so a malformed remote stream cannot leave peers entering collectives.
    records = progress["ranks"] if per_rank else (progress,)
    rng = np.random.default_rng(0)
    for index, record in enumerate(records):
        try:
            rng.bit_generator.state = record["task_rng"]
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid task RNG state for rank {index}.") from error
    if per_rank and not restart_streams:
        rng.bit_generator.state = records[rank]["task_rng"]
    return rng


@contextmanager
def preserve_training_streams(readers: Mapping[str, Any]) -> Iterator[None]:
    """Isolate validation and compiler warmup from sampling and model RNGs."""
    import torch

    device = default_device()
    devices = [device] if device.type == "cuda" else []
    with (
        preserve_training_data_progress(readers),
        torch.random.fork_rng(devices=devices),
    ):
        yield


def capture_model_rng(device: torch.device) -> dict[str, torch.Tensor]:
    """Snapshot the default generators used by this rank's training forwards."""
    import torch

    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def model_rng_state(
    ranks: list[Mapping[str, Any]],
    device: torch.device,
    *,
    rank: int,
) -> Mapping[str, torch.Tensor]:
    """Validate the forward streams and derive an independent stream for a new rank."""
    import torch

    # Require the same streams on every rank. A CPU-only checkpoint has
    # no CUDA stream, even when the target run uses a GPU.
    states = [record.get("model_rng") for record in ranks]
    for index, state in enumerate(states):
        if not isinstance(state, Mapping):
            raise ValueError(f"Missing model RNG state for rank {index}.")
    streams = ["cpu"]
    if any("cuda" in state for state in states):
        streams.append("cuda")
    for stream in streams:
        # Validate all streams against independent generators. A failed
        # restart must leave the process-wide generators untouched.
        generator = None
        if stream == "cpu" or device.type == "cuda":
            generator = torch.Generator(device="cpu" if stream == "cpu" else device)
        for index, state in enumerate(states):
            value = state.get(stream)
            if (
                not isinstance(value, torch.Tensor)
                or value.dtype != torch.uint8
                or value.ndim != 1
                or value.numel() == 0
                or not value.is_contiguous()
                or value.device.type != "cpu"
            ):
                raise ValueError(f"Invalid {stream} model RNG state for rank {index}.")
            if generator is not None:
                try:
                    generator.set_state(value)
                except RuntimeError as exc:
                    raise ValueError(
                        f"Invalid {stream} model RNG state for rank {index}."
                    ) from exc
    if rank < len(states):
        return states[rank]

    # The chief's generator state includes its initial seed, even without a
    # configured sampling seed. New ranks must not share its dropout stream.
    seed = torch.Generator().set_state(states[0]["cpu"]).initial_seed()
    sequence = np.random.SeedSequence([seed, rank])
    rank_seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
    result = {"cpu": torch.Generator().manual_seed(rank_seed).get_state()}
    if device.type == "cuda":
        result["cuda"] = (
            torch.Generator(device=device).manual_seed(rank_seed).get_state()
        )
    return result


def restore_model_rng(
    state: Mapping[str, torch.Tensor] | None, device: torch.device
) -> None:
    """Install the validated model streams after the last setup read."""
    import torch

    if state is None:
        return
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


DATA_PROGRESS_CHECKPOINT_KEY = "data_progress"
DATA_PROGRESS_VERSION = 1


def collect_training_data_progress(
    training_data_by_task: Mapping[str, Any],
) -> dict[str, Any]:
    """Collect every training cursor and the shared data-source RNG."""
    return {
        "version": DATA_PROGRESS_VERSION,
        "tasks": {
            key: data.state_dict() for key, data in training_data_by_task.items()
        },
        "rng": sampling_rng.get_state(),
    }


def validate_training_data_progress(
    training_data_by_task: Mapping[str, Any],
    progress: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Validate the task cursors and random stream before a possible reset."""
    if progress.get("version") != DATA_PROGRESS_VERSION:
        raise ValueError(
            f"Expected data-progress checkpoint version {DATA_PROGRESS_VERSION}, "
            f"got {progress.get('version')!r}."
        )
    tasks = progress.get("tasks")
    if not isinstance(tasks, Mapping):
        raise ValueError("data-progress 'tasks' must be a mapping.")
    if set(tasks) != set(training_data_by_task):
        missing = sorted(training_data_by_task.keys() - tasks.keys())
        extra = sorted(tasks.keys() - training_data_by_task.keys())
        raise ValueError(
            "Training tasks differ from the saved data sources. "
            f"The checkpoint lacks {missing} and contains additional tasks {extra}."
        )
    try:
        sampling_rng.numpy_state(progress["rng"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid or missing data selection RNG state.") from error
    for key, cursor in tasks.items():
        if not isinstance(cursor, Mapping) or not cursor:
            raise ValueError(f"Missing data cursor for task {key!r}.")
    return tasks


def prepare_training_data_schedule(
    training_data_by_task: Mapping[str, Any],
    progress: Mapping[str, Any],
) -> None:
    """Reconstruct the first pass used to determine steps and task weights.

    A pass can change length with the shuffle. The original sampling rules
    apply to epoch zero, irrespective of the checkpoint's consumed position.
    """
    tasks = validate_training_data_progress(training_data_by_task, progress)
    for key, data in training_data_by_task.items():
        data.prepare_initial_epoch(tasks[key])


def restore_training_data_progress(
    training_data_by_task: Mapping[str, Any],
    progress: Mapping[str, Any] | None,
) -> None:
    """Restore cursors lazily when continuing an existing sampling stream.

    The source implementations validate their sampling configuration and must
    not read or decode data here. Restoring the shared RNG last also isolates
    it from any source-specific reconstruction.
    """
    if progress is None:
        return
    tasks = validate_training_data_progress(training_data_by_task, progress)
    for key, data in training_data_by_task.items():
        data.load_state_dict(tasks[key])
    sampling_rng.set_state(progress["rng"])


@contextmanager
def preserve_training_data_progress(
    training_data_by_task: Mapping[str, Any],
) -> Iterator[None]:
    """Keep diagnostics and compilation from consuming the training stream."""
    progress = collect_training_data_progress(training_data_by_task)
    try:
        yield
    finally:
        restore_training_data_progress(training_data_by_task, progress)
