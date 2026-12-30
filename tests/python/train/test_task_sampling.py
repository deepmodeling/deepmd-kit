# SPDX-License-Identifier: LGPL-3.0-or-later
"""Task-stream parity and checkpoint layout without distributed collectives."""

from copy import (
    deepcopy,
)

import numpy as np
import pytest

from deepmd.train.progress.sampling import (
    bind_task_selection,
    make_task_rng,
    restore_task_rng,
    task_rng_checkpoint,
    task_rng_rank_state,
    task_sampling_mode,
    validate_task_rng_checkpoint,
)
from deepmd.train.tasks import (
    TrainingTask,
)


@pytest.mark.parametrize(
    ("sampling", "seed", "rank"),
    [("synchronized", 0, 1), ("independent", 19, 0), ("independent", 2**40 + 19, 7)],
)
def test_shared_selection_preserves_existing_sequence(
    sampling: str, seed: int, rank: int
) -> None:
    """Task draws and RNG state must match the rank-specific seed convention."""
    task_seed = seed % (2**32)
    if sampling == "independent":
        task_seed = [task_seed, rank]
    reference = np.random.default_rng(task_seed)
    actual = make_task_rng(sampling, seed, rank)
    keys = ["first", "inactive", "second", "third"]
    tasks = {key: TrainingTask(key, None, None) for key in keys}
    probabilities = np.array([0.7, 0.0, 0.2, 0.1])
    select = bind_task_selection(tasks, probabilities, actual)
    expected = reference.choice(keys, size=128, p=probabilities)
    assert [select().key for _ in expected] == expected.tolist()
    assert actual.bit_generator.state == reference.bit_generator.state


def test_single_task_does_not_consume_task_rng() -> None:
    assert task_sampling_mode({}, 1) == "synchronized"
    rng = make_task_rng("synchronized", 19, 0)
    before = deepcopy(rng.bit_generator.state)
    task = TrainingTask("Default", None, None)
    select = bind_task_selection({task.key: task}, None, rng)
    for _ in range(10):
        assert select() is task
    assert rng.bit_generator.state == before


@pytest.mark.parametrize(
    ("sampling", "seed", "world_size"),
    [("synchronized", 19, 1), ("synchronized", None, 2), ("independent", 19, 2)],
)
def test_task_rng_checkpoint_roundtrip(
    sampling: str, seed: int | None, world_size: int
) -> None:
    generators = [make_task_rng(sampling, seed, rank) for rank in range(world_size)]
    for rng in generators:
        rng.random(13)
    ranks = [task_rng_rank_state(sampling, rng) for rng in generators]
    progress = task_rng_checkpoint(sampling, seed, generators[0], ranks)
    if sampling == "synchronized":
        # Exactly the old keys, values and insertion order, with no new defaults.
        old_record = {
            "version": 1,
            "world_size": world_size,
            "configured_seed": seed,
            "task_rng": generators[0].bit_generator.state,
            "ranks": ranks,
        }
        assert progress == old_record
        assert list(progress) == list(old_record)
    else:
        assert progress["format"] == "per_rank_task_rng"
        assert "version" not in progress
        assert "task_rng" not in progress
    assert validate_task_rng_checkpoint(progress, sampling=sampling, reset=False) == (
        world_size,
        ranks,
    )
    for rank in range(world_size):
        restored = restore_task_rng(progress, seed=seed, rank=rank)
        reference = generators[rank] if sampling == "independent" else generators[0]
        # Do not advance a synchronized reference before the next rank compares.
        expected = np.random.default_rng()
        expected.bit_generator.state = reference.bit_generator.state
        np.testing.assert_array_equal(restored.random(100), expected.random(100))


@pytest.mark.parametrize("changed", [{"version": 1}, {"format": "unknown"}])
def test_ambiguous_or_unknown_layout_is_rejected(changed) -> None:
    rng = make_task_rng("independent", 19, 0)
    progress = task_rng_checkpoint(
        "independent", 19, rng, [task_rng_rank_state("independent", rng)]
    )
    with pytest.raises(ValueError, match="version or format"):
        validate_task_rng_checkpoint(
            progress | changed, sampling="independent", reset=True
        )
