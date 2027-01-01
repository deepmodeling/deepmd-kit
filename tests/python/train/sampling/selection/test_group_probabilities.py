# SPDX-License-Identifier: LGPL-3.0-or-later
from contextlib import (
    closing,
)
from fractions import (
    Fraction,
)

import pytest

from deepmd.train.sampling.plan import rng as sampling_rng
from deepmd.train.sampling.plan.probabilities import (
    group_probabilities,
    system_probabilities,
)
from deepmd.train.sampling.plan.sources import (
    DataSelection,
)
from tests.cases.data.paths import (
    EXAMPLES,
)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_group_probabilities_do_not_equalize_unweighted_groups() -> None:
    assert group_probabilities([2, 8], [None, None]) == (Fraction(1, 5), Fraction(4, 5))
    assert group_probabilities([2, 8], [0.6, 0.4]) == (Fraction(3, 5), Fraction(2, 5))
    assert group_probabilities([2, 3, 9], [0.6, None, None]) == (
        Fraction(3, 5),
        Fraction(1, 10),
        Fraction(3, 10),
    )
    assert group_probabilities([2, 8], [1.0, None]) == (1, 0)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_block_weights_scale_system_sizes_within_each_block() -> None:
    inner = system_probabilities([1, 2, 7], auto_prob="prob_sys_size;0:1:0.5;1:3:0.5")
    assert inner == (Fraction(1, 2), Fraction(1, 9), Fraction(7, 18))
    with pytest.raises(ValueError, match="Overlapping sampling block"):
        system_probabilities([1, 1, 1], auto_prob="prob_sys_size;0:2:0.5;1:3:0.5")


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_empty_groups_cannot_receive_positive_probability() -> None:
    with pytest.raises(ValueError, match="must contain batches"):
        group_probabilities([0, 8], [0.5, 0.5])
    assert group_probabilities([0, 8], [None, None]) == (0, 1)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_numpy_groups_follow_the_training_seed() -> None:
    system = str(EXAMPLES / "datasets" / "qm9" / "bands" / "train" / "0")
    config = [{"systems": system, "batch_size": size} for size in (1, 2)]

    def draws(
        seed: int | None, ambient: int, lmdb_seed: int | None = None
    ) -> list[int]:
        sampling_rng.seed(ambient)
        with closing(
            DataSelection(config).open(None, seed=seed, lmdb_seed=lmdb_seed)
        ) as data:
            return [data.get_batch()["coord"].shape[0] for _ in range(24)]

    first = draws(17, 123)
    assert set(first) == {1, 2}
    assert first == draws(17, 456)
    assert first == draws(17, 456, lmdb_seed=18)
    assert first != draws(18, 123)
    assert draws(None, 123) == draws(None, 123)
    assert draws(None, 123) != draws(None, 456)
