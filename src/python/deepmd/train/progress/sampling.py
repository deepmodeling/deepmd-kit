# SPDX-License-Identifier: LGPL-3.0-or-later
"""Task selection and recovery of synchronized or rank-local random streams."""

from __future__ import (
    annotations,
)

from bisect import (
    bisect_right,
)
from collections.abc import (
    Callable,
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

if TYPE_CHECKING:
    import torch

    from deepmd.train.tasks import (
        TrainingTask,
    )


def bind_task_selection(
    tasks: Mapping[str, TrainingTask],
    probabilities: np.ndarray | None,
    rng: np.random.Generator,
    *,
    saved: Mapping[str, float] | None = None,
) -> Callable[[], TrainingTask]:
    """Bind the task order and the restored random stream for this run."""
    choices = tuple(tasks.values())
    if not choices:
        raise ValueError("At least one training task is required.")
    if len(choices) == 1:
        task = choices[0]
        return lambda: task

    assert probabilities is not None
    if saved is not None:
        if not isinstance(saved, Mapping) or tuple(saved) != tuple(tasks):
            raise ValueError(
                "The task order changed. Set training.reset_data_progress=true "
                "to restart sampling."
            )
        stored = np.asarray(list(saved.values()), dtype=np.float64)
        if stored.shape != probabilities.shape or not np.allclose(
            stored, probabilities, rtol=1e-12, atol=0
        ):
            raise ValueError(
                "Task probabilities changed. Set training.reset_data_progress=true "
                "to restart sampling."
            )
        # Rounding on another host must not move a sample across a threshold.
        probabilities = stored
    for choice, probability in zip(choices, probabilities, strict=True):
        choice.probability = float(probability)
    # Match Generator.choice's normalization and right-open intervals,
    # including zero-weight tasks, without rebuilding the CDF on every draw.
    cumulative = np.cumsum(probabilities / probabilities.sum())
    thresholds = (cumulative / cumulative[-1]).tolist()

    def select() -> TrainingTask:
        return choices[bisect_right(thresholds, rng.random())]

    return select


def make_task_rng(mode: str, seed: int | None, rank: int) -> np.random.Generator:
    """Keep the established seeded task sequence for each sampling mode."""
    task_seed = None if seed is None else seed % (2**32)
    if mode == "independent" and task_seed is not None:
        task_seed = [task_seed, rank]
    return np.random.default_rng(task_seed)


def task_rng_rank_state(mode: str, rng: np.random.Generator) -> dict[str, Any]:
    """Return the selection state to gather with each rank's data cursors."""
    return {"task_rng": rng.bit_generator.state} if mode == "independent" else {}


def task_rng_checkpoint(
    mode: str,
    seed: int | None,
    rng: np.random.Generator,
    ranks: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Record one synchronized task stream or an independent stream per rank."""
    progress = {
        "version": 1,
        "task_sampling": mode,
        "world_size": len(ranks),
        "configured_seed": seed,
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
        or progress["version"] != 1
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
    progress: Mapping[str, Any], *, seed: int | None, rank: int
) -> np.random.Generator:
    """Rebuild the stream without applying any state to a running trainer."""
    per_rank = progress["task_sampling"] == "independent"
    if "configured_seed" not in progress or (
        not per_rank and "task_rng" not in progress
    ):
        raise ValueError(
            "Data-progress checkpoint lacks its seed or task RNG identity."
        )
    if progress["configured_seed"] != seed:
        raise ValueError(
            "Training data progress is incompatible: training.seed changed; "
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
    if per_rank:
        rng.bit_generator.state = records[rank]["task_rng"]
    return rng


@contextmanager
def preserve_training_streams(readers: Mapping[str, Any]) -> Iterator[None]:
    """Isolate validation and compiler warmup from sampling and model RNGs."""
    import torch

    from deepmd.data.progress import (
        preserve_training_data_progress,
    )
    from deepmd.execution.runtime import (
        env,
    )

    devices = [env.DEVICE] if env.DEVICE.type == "cuda" else []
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
