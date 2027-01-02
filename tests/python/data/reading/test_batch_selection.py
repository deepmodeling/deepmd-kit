# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest

from deepmd.train.sampling.delivery.batch import (
    select_frames,
)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_select_rectangular_frames() -> None:
    batch = {
        "coord": np.arange(3 * 6, dtype=np.float64).reshape(3, 6),
        "energy": np.array([[1.0], [2.0], [3.0]]),
        "find_energy": np.bool_(True),
        "box": None,
    }
    kept = select_frames(batch, np.array([True, False, True]))
    np.testing.assert_array_equal(kept["coord"], batch["coord"][[0, 2]])
    np.testing.assert_array_equal(kept["energy"][:, 0], [1.0, 3.0])
    assert kept["find_energy"]
    assert kept["box"] is None


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_select_ragged_frames() -> None:
    # Three frames of two, one and three atoms on one flat node axis.
    n_node = np.array([2, 1, 3])
    frame_of_node = np.repeat(np.arange(3), n_node)
    batch = {
        "n_node": n_node,
        "atype": frame_of_node.copy(),
        "coord": np.repeat(frame_of_node, 3).reshape(6, 3).astype(np.float64),
        # A per-atom field stored flat, with two entries per atom.
        "aparam": np.repeat(frame_of_node, 2).astype(np.float64),
        "energy": np.array([[10.0], [11.0], [12.0]]),
        "box": np.arange(27, dtype=np.float64).reshape(3, 9),
    }
    kept = select_frames(
        batch,
        np.array([True, False, True]),
        per_atom_strides={"atype": 1, "coord": 1, "aparam": 2},
    )
    np.testing.assert_array_equal(kept["n_node"], [2, 3])
    np.testing.assert_array_equal(kept["atype"], [0, 0, 2, 2, 2])
    np.testing.assert_array_equal(kept["coord"][:, 0], [0, 0, 2, 2, 2])
    np.testing.assert_array_equal(kept["aparam"], np.repeat([0, 0, 2, 2, 2], 2))
    np.testing.assert_array_equal(kept["energy"][:, 0], [10.0, 12.0])
    np.testing.assert_array_equal(kept["box"], batch["box"][[0, 2]])
