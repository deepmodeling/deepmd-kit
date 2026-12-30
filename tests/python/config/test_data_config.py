# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared dataset configuration and sampling contracts."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.data import random as dp_random
from deepmd.data.config import (
    resolve_data_groups,
)
from deepmd.data.sampling import (
    group_probabilities,
    system_probabilities,
)
from deepmd.data.sources import (
    get_data,
)

from ...cases.paths import (
    EXAMPLES,
)
from ..support.sampling import preserve_data_rng as preserve_data_rng

pytestmark = pytest.mark.usefixtures("preserve_data_rng")


def test_group_probabilities_do_not_equalize_unweighted_groups() -> None:
    np.testing.assert_allclose(group_probabilities([2, 8], [None, None]), [0.2, 0.8])
    np.testing.assert_allclose(group_probabilities([2, 8], [0.6, 0.4]), [0.6, 0.4])
    np.testing.assert_allclose(
        group_probabilities([2, 3, 9], [0.6, None, None]), [0.6, 0.1, 0.3]
    )
    np.testing.assert_allclose(group_probabilities([2, 8], [1.0, None]), [1.0, 0.0])


def test_block_weights_scale_system_sizes_within_each_block() -> None:
    inner = system_probabilities([1, 2, 7], auto_prob="prob_sys_size;0:1:0.5;1:3:0.5")
    np.testing.assert_allclose(inner, [0.5, 1.0 / 9.0, 3.5 / 9.0])
    with pytest.raises(ValueError, match="Overlapping sampling block"):
        system_probabilities([1, 1, 1], auto_prob="prob_sys_size;0:2:0.5;1:3:0.5")


@pytest.mark.parametrize("systems_as_list", [False, True])
def test_multi_lmdb_accepts_size_and_uniform_auto_prob(
    tmp_path: Path, systems_as_list: bool
) -> None:
    first = tmp_path / "first.lmdb"
    second = tmp_path / "nested" / "second.lmdb"
    first.mkdir()
    second.mkdir(parents=True)
    systems = [str(second), str(first)] if systems_as_list else str(tmp_path)
    expected = tuple(systems) if systems_as_list else None

    for policy in (None, "prob_sys_size", "prob_uniform"):
        config = {"systems": systems}
        if policy is not None:
            config["auto_prob"] = policy
        (group,) = resolve_data_groups(config)
        if expected is None:
            assert sorted(group.systems) == sorted((str(first), str(second)))
            expected = group.systems
        assert group.systems == expected
        assert group.auto_prob == policy
    with pytest.raises(ValueError, match="auto_prob must be prob_sys_size"):
        resolve_data_groups({"systems": systems, "auto_prob": "prob_sys_size;0:1:1"})
    with pytest.raises(ValueError, match="sys_probs is not supported"):
        resolve_data_groups({"systems": systems, "sys_probs": [-1, -1]})


def test_empty_groups_cannot_receive_positive_probability() -> None:
    with pytest.raises(ValueError, match="must contain batches"):
        group_probabilities([0, 8], [0.5, 0.5])
    np.testing.assert_allclose(group_probabilities([0, 8], [None, None]), [0, 1])


def test_single_lmdb_groups_retain_internal_auto_prob() -> None:
    groups = resolve_data_groups(
        [
            {
                "systems": "first.lmdb",
                "auto_prob": "prob_sys_size;0:10:0.5;10:30:0.5",
                "prob": 0.6,
            },
            {"systems": "second.lmdb", "prob": 0.4},
        ]
    )

    assert groups[0].auto_prob == "prob_sys_size;0:10:0.5;10:30:0.5"
    assert groups[1].auto_prob is None
    with pytest.raises(ValueError, match="sys_probs is not supported"):
        resolve_data_groups({"systems": "first.lmdb", "sys_probs": [1.0]})
    assert [group.prob for group in groups] == [0.6, 0.4]


def test_numpy_groups_follow_the_training_seed() -> None:
    system = str(EXAMPLES / "datasets" / "qm9" / "bands" / "train" / "0")
    config = [{"systems": system, "batch_size": size} for size in (1, 2)]
    sequences = []
    for _ in range(2):
        dp_random.seed(123)
        data = get_data(config, None)
        sequences.append([data.get_batch()["coord"].shape[0] for _ in range(24)])
    assert sequences[0] == sequences[1]
    assert set(sequences[0]) == {1, 2}


def test_numpy_parent_discovery_preserves_format_scope(tmp_path: Path) -> None:
    numpy = tmp_path / "numpy"
    numpy.mkdir()
    (numpy / "type.raw").touch()
    lmdb = tmp_path / "frames.lmdb"
    lmdb.mkdir()
    groups = resolve_data_groups({"systems": str(tmp_path)}, formats=("deepmd",))
    assert groups[0].systems == (str(numpy),)
