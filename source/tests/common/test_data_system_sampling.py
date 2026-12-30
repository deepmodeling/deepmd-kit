# SPDX-License-Identifier: LGPL-3.0-or-later
"""Copy-weighted training passes for NumPy and HDF5 readers."""

from pathlib import (
    Path,
)

import h5py
import numpy as np
import pytest

from deepmd.data.fields import (
    min_pair_dist_requirement,
)
from deepmd.data.group import (
    GroupedDataSystem,
    epoch_batch_counts,
)
from deepmd.data.sampling import (
    compute_total_numb_batch,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.train.data import (
    next_training_batch,
)
from deepmd.utils import random as dp_random


def _write_system(tmp_path: Path, hdf5: bool) -> str:
    coord = np.zeros((2, 6))
    coord[:, 3] = [0.5, 2.0]
    box = np.tile(10.0 * np.eye(3).reshape(1, 9), (2, 1))
    if hdf5:
        path = tmp_path / "data.h5"
        with h5py.File(path, "w") as handle:
            handle["type.raw"] = [0, 0]
            handle["set.000/coord.npy"] = coord
            handle["set.000/box.npy"] = box
            handle["set.000/numb_copy.npy"] = [5, 1]
    else:
        path = tmp_path
        (path / "type.raw").write_text("0\n0\n")
        (path / "set.000").mkdir()
        np.save(path / "set.000/coord.npy", coord)
        np.save(path / "set.000/box.npy", box)
        np.save(path / "set.000/numb_copy.npy", [5, 1])
    return str(path)


@pytest.mark.parametrize("hdf5", [False, True], ids=["directory", "hdf5"])
@pytest.mark.parametrize(
    ("batch_size", "pass_length", "epoch"), [(1, 6, 2), ("mixed:4", 2, 1)]
)
def test_filter_reaches_last_copy_weighted_draw(
    tmp_path: Path, hdf5: bool, batch_size: int | str, pass_length: int, epoch: int
) -> None:
    """Both one-frame and mixed batches reach the valid sixth draw."""
    data = DeepmdDataSystem([_write_system(tmp_path, hdf5)], batch_size, 1)
    requirement = min_pair_dist_requirement(1.0)
    assert requirement is not None
    data.add_data_requirements([requirement])
    rng = dp_random.get_state()
    try:
        # The first five draws select the frame below the distance threshold.
        dp_random.seed(0)
        batch = next_training_batch(data, filter_enabled=True)
    finally:
        dp_random.set_state(rng)
    np.testing.assert_array_equal(np.unique(batch["coord"][:, 3]), [2.0])
    assert data.get_batch_pass_length() == pass_length
    np.testing.assert_array_equal(data.get_epoch_batch_counts(1), [epoch])


def test_group_epoch_and_reader_pass_lengths(tmp_path: Path) -> None:
    """Epochs use source probabilities. Reader passes also include copy weights."""
    path = _write_system(tmp_path, hdf5=False)
    first = DeepmdDataSystem([path, path], [1, 2], 1, sys_probs=[0.6, 0.4])
    second = DeepmdDataSystem([path], 1, 1)
    group = GroupedDataSystem([first, second], [0.45, 0.55], seed=0)

    # The first source dominates both counts. Scheduling rounds 2 / (0.6 * 0.45)
    # once. Reading takes 6 / 0.6 draws in the first group, sampled at rate 0.45.
    counts = epoch_batch_counts(group, world_size=1)
    np.testing.assert_array_equal(counts, [2, 1, 2])
    assert compute_total_numb_batch(counts, group.sys_probs) == 8
    assert group.get_batch_pass_length() == 23
