# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor statistics and their defaults under parameter sharing."""

import numpy as np

from deepmd.dpmodel.descriptor import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.descriptor import (
    DescriptorBlock,
)
from deepmd.dpmodel.descriptor.make_base_descriptor import (
    make_base_descriptor,
)
from deepmd.dpmodel.stats.env_mat import (
    merge_env_stat,
)


def test_stat_defaults() -> None:
    for cls in (DescriptorBlock, make_base_descriptor(np.ndarray, "call")):
        assert not cls.set_davg_zero
        assert not cls.set_stddev_constant


def _sample() -> dict:
    rng = np.random.default_rng(0)
    nf, nloc = 2, 6
    coord = rng.normal(size=(nf, nloc, 3)) * 2.0
    atype = np.array([[0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0]], dtype=np.int64)
    box = np.tile((np.eye(3) * 12.0).reshape(1, 9), (nf, 1))
    return {"coord": coord, "atype": atype, "box": box}


def test_merge_env_stat_on_bare_descriptor() -> None:
    """Merging two identical samples doubles counts without changing the mean."""
    base = DescrptSeA(6.0, 0.5, [10, 10])
    link = DescrptSeA(6.0, 0.5, [10, 10])
    sample = _sample()
    base.compute_input_stats([sample])
    link.compute_input_stats([sample])
    mean, stddev = base.get_stat_mean_and_stddev()
    counts = {key: stat.number for key, stat in base.stats.items()}
    merge_env_stat(base, link)
    assert counts
    for key, count in counts.items():
        assert base.stats[key].number == 2 * count
    actual_mean, actual_stddev = base.get_stat_mean_and_stddev()
    np.testing.assert_allclose(actual_mean, mean)
    np.testing.assert_allclose(actual_stddev, stddev)
