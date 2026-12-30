# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model and descriptor exclusions both contribute zeros to input statistics.

Excluded pairs retain their share of the configured sample count. A
non-excluded control distinguishes zero contributions from missing samples.
"""

import numpy as np

from deepmd.dpmodel.descriptor import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.repflows import (
    DescrptBlockRepflows,
)
from deepmd.dpmodel.stats.env_mat import (
    merge_env_stat,
)


def _sample() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    nf, nloc = 2, 6
    coord = rng.normal(size=(nf, nloc, 3)) * 2.0
    atype = np.array([[0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0]], dtype=np.int64)
    box = np.tile((np.eye(3) * 12.0).reshape(1, 9), (nf, 1))
    return {"coord": coord, "atype": atype, "box": box}


def _stats(
    exclude_types: list[tuple[int, int]], pair_exclude_types: list[tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    descriptor = DescrptSeA(6.0, 0.5, [10, 10], exclude_types=exclude_types)
    descriptor.compute_input_stats(
        [{**_sample(), "pair_exclude_types": pair_exclude_types}]
    )
    return descriptor.get_stat_mean_and_stddev()


def test_model_level_equals_descriptor_level_exclusion() -> None:
    """Both exclusion levels remove the same nonzero contributions."""
    control = _stats([], [])
    model = _stats([], [(0, 1)])
    descriptor = _stats([(0, 1)], [])
    np.testing.assert_allclose(model, descriptor, rtol=1e-14, atol=1e-14)
    assert not np.allclose(control[1], model[1])


def test_merge_excluded_slots_with_fixed_scale() -> None:
    """Excluded slots affect the weighted mean but leave the fixed scale intact."""

    def block() -> DescrptBlockRepflows:
        return DescrptBlockRepflows(
            e_rcut=4.0,
            e_rcut_smth=2.5,
            e_sel=2,
            a_rcut=3.0,
            a_rcut_smth=2.5,
            a_sel=1,
            ntypes=1,
            nlayers=1,
            n_dim=8,
            e_dim=8,
            a_dim=8,
            set_davg_zero=False,
            fix_stat_std=0.3,
        )

    sample = {
        "atype": np.array([[0, 0]]),
        "coord": np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]),
    }
    base, link = block(), block()
    base.compute_input_stats([sample])
    link.compute_input_stats([{**sample, "pair_exclude_types": [(0, 0)]}])
    merge_env_stat(base, link, model_prob=0.5)
    # Each sample has four slots. Only the base contributes two unit values.
    assert base.stats["r_0"].number == 6
    np.testing.assert_allclose(base.mean[0, :, 0], 2.0 / 6)
    np.testing.assert_array_equal(base.stddev, 0.3)
