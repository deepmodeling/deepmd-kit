# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest

from deepmd.data.fields import (
    DataBatch,
)
from deepmd.data.stat_file import (
    StatFileSpec,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)
from deepmd.dpmodel.train.data import (
    _print_summary,
    iter_training_task_configs,
    next_training_batch,
)


def test_print_summary_supports_legacy_no_probability_signature() -> None:
    class LegacySummary:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def print_summary(self, name: str) -> None:
            self.calls.append(name)

    data = LegacySummary()

    _print_summary(data, "training", [1.0])

    assert data.calls == ["training"]


def test_print_summary_does_not_swallow_internal_type_error() -> None:
    class BrokenSummary:
        def print_summary(self, name: str, prob: list[float] | None) -> None:
            raise TypeError("internal summary failure")

    with pytest.raises(TypeError, match="internal summary failure"):
        _print_summary(BrokenSummary(), "training", [1.0])


def test_training_task_config_preserves_stat_file_mode() -> None:
    config = {
        "model": {},
        "training": {
            "training_data": {},
            "stat_file": "stat.hdf5",
            "stat_file_mode": "read",
        },
    }

    task = next(iter_training_task_configs(config))

    assert task.stat_file_spec == StatFileSpec("stat.hdf5", "read")


def test_output_statistics_count_labeled_frames_across_sources() -> None:
    """An unlabeled source and padded slots do not change the fitted bias."""
    plain = {"natoms": np.array([[1, 1, 1]])}
    labeled = {"energy": np.array([[1.0]]), "find_energy": True}
    padded = {
        "natoms": np.tile([2, 2, 2], (2, 1)),
        "real_natoms_vec": np.tile([2, 2, 1], (2, 1)),
        "energy": np.array([[5.0], [9.0]]),
        "find_energy": True,
    }
    # Three frames with one physical atom each contribute equal weight.
    bias, std = compute_output_stats([plain, plain | labeled, padded], 1, "energy")
    np.testing.assert_allclose(bias["energy"], [[5.0]])
    np.testing.assert_allclose(std["energy"], [[np.std([1.0, 5.0, 9.0])]])


@pytest.mark.parametrize("valid", [False, True])
def test_training_filter_retries_empty_batches_and_preserves_ragged_fields(
    valid: bool,
) -> None:
    class Data:
        def __init__(self) -> None:
            self.calls = 0

        def get_batch(self) -> dict[str, np.ndarray]:
            self.calls += 1
            # An all-virtual frame has no rows on the flat node axis.
            # Three frames and three nodes still require different masks.
            keep = 1.2 if valid and self.calls == 2 else 0.2
            return DataBatch(
                {
                    "atype": np.array([0, 1, 1]),
                    "coord": np.arange(9).reshape(3, 3),
                    "force": np.arange(9).reshape(3, 3),
                    "find_force": np.array([True, False, True]),
                    "n_node": np.array([2, 0, 1]),
                    "energy": np.array([[7.0], [0.0], [0.5]]),
                    "find_pair_margin": np.asarray(True),
                    "pair_margin": np.array([[0.2], [keep], [keep]]),
                },
                per_atom_strides={"atype": 1, "coord": 1, "force": 1},
            )

        def get_batch_pass_length(self) -> int:
            return 2

    data = Data()
    if not valid:
        with pytest.raises(RuntimeError, match="No training frame of task 'test'"):
            next_training_batch(data, filter_enabled=True, task_key="test")
        assert data.calls == 2
        return
    batch = next_training_batch(data, filter_enabled=True, task_key="test")
    assert data.calls == 2
    np.testing.assert_array_equal(batch["n_node"], [0, 1])
    np.testing.assert_array_equal(batch["atype"], [1])
    np.testing.assert_array_equal(batch["force"], [[6, 7, 8]])
    np.testing.assert_array_equal(batch["find_force"], [False, True])
    np.testing.assert_array_equal(batch["energy"], [[0.0], [0.5]])
