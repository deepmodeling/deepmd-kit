# SPDX-License-Identifier: LGPL-3.0-or-later
"""Input statistics use bounded neighborhoods and count vacant slots as zeros."""

import array_api_strict
import numpy as np
import pytest

from deepmd.dpmodel.descriptor import (
    DescrptDPA1,
    DescrptSeA,
    DescrptSeR,
)
from deepmd.dpmodel.neighbor.env_mat import (
    EnvMat,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.dpmodel.stats.env_mat import (
    EnvMatStatSe,
)
from deepmd.dpmodel.stats.environment import (
    StatItem,
)


def _sample() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    nf, nloc = 2, 6
    coord = rng.normal(size=(nf, nloc, 3)) * 2.0
    # The first center has two type-1 neighbors closer than any type-0
    # neighbor. Neither a type quota nor an exclusion may refill their slots.
    atype = np.array([[0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, -1]], dtype=np.int64)
    box = np.tile((np.eye(3) * 8.0).reshape(1, 9), (nf, 1))
    return {"coord": coord, "atype": atype, "box": box}


def _assert_moments(item: StatItem, values: np.ndarray) -> None:
    assert item.number == values.size
    np.testing.assert_allclose(
        [item.sum, item.squared_sum],
        [values.sum(), np.square(values).sum()],
        rtol=1e-15,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    ("descriptor_type", "exclude_types", "pair_exclude_types"),
    [
        (DescrptSeA, [], []),
        (DescrptSeA, [], [(0, 1)]),
        (DescrptSeA, [(0, 1)], []),
        (DescrptSeR, [(0, 0)], [(1, 1)]),
        (DescrptDPA1, [], []),
        (DescrptDPA1, [], [(0, 1)]),
    ],
)
def test_input_stats_match_dense_environment(
    descriptor_type: type[DescrptSeA | DescrptSeR | DescrptDPA1],
    exclude_types: list[tuple[int, int]],
    pair_exclude_types: list[tuple[int, int]],
) -> None:
    """Check raw moments and stored normalization against explicit padded rows."""
    sample = _sample()
    atype = sample["atype"]
    radial_only = descriptor_type is DescrptSeR
    if descriptor_type is DescrptDPA1:
        descriptor = DescrptDPA1(
            6.0, 0.5, 2, ntypes=2, attn_layer=0, exclude_types=exclude_types
        ).se_atten
    else:
        sel = [10, 10] if radial_only else [1, 1]
        descriptor = descriptor_type(6.0, 0.5, sel, exclude_types=exclude_types)
    systems = [{**sample, "pair_exclude_types": pair_exclude_types}]
    descriptor.compute_input_stats(systems)
    mean, stddev = descriptor.get_stat_mean_and_stddev()

    # DPA1 samples compact edges. The SE descriptors use padded rows.
    if not radial_only:
        other = EnvMatStatSe(descriptor, use_graph=descriptor_type is not DescrptDPA1)
        other.compute_stats(systems)
        np.testing.assert_allclose(other(), (mean, stddev), rtol=1e-15, atol=1e-15)

    coord_ext, atype_ext, _, nlist = extend_input_and_build_neighbor_list(
        sample["coord"],
        atype,
        6.0,
        descriptor.get_sel(),
        mixed_types=descriptor.mixed_types(),
        box=sample["box"],
        pair_excl=PairExcludeMask(2, pair_exclude_types),
    )
    env, _, _ = EnvMat(6.0, 0.5).call(
        coord_ext, atype_ext, nlist, radial_only=radial_only
    )
    mask = PairExcludeMask(2, exclude_types).build_type_exclude_mask(nlist, atype_ext)
    env *= mask[..., None]
    assert mean.shape == stddev.shape == (2, *env.shape[2:])
    for i in range(2):
        rows = env[atype == i]
        radial = rows[..., 0]
        _assert_moments(descriptor.stats[f"r_{i}"], radial)
        np.testing.assert_allclose(mean[i, :, 0], radial.mean(), rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(
            stddev[i, :, 0], radial.std(), rtol=1e-15, atol=1e-15
        )
        if not radial_only:
            _assert_moments(other.stats[f"r_{i}"], radial)
            angular = rows[..., 1:]
            _assert_moments(descriptor.stats[f"a_{i}"], angular)
            _assert_moments(other.stats[f"a_{i}"], angular)
            np.testing.assert_array_equal(mean[i, :, 1:], 0.0)
            np.testing.assert_allclose(
                stddev[i, :, 1:], angular.std(), rtol=1e-15, atol=1e-15
            )


@pytest.mark.parametrize("use_graph", [False, True])
def test_dpa1_block_accepts_missing_box_for_nonperiodic_sample(use_graph: bool) -> None:
    """A missing box key and an explicit None both denote a nonperiodic system."""
    descriptor = DescrptDPA1(6.0, 0.5, 20, ntypes=2, attn_layer=0).se_atten
    sample = {
        key: array_api_strict.asarray(value)
        for key, value in _sample().items()
        if key != "box"
    }
    missing = EnvMatStatSe(descriptor, use_graph=use_graph)
    missing.load_or_compute_stats([sample])
    explicit = EnvMatStatSe(descriptor, use_graph=use_graph)
    explicit.load_or_compute_stats([{**sample, "box": None}])
    np.testing.assert_array_equal(missing(), explicit())


def test_isolated_center_and_absent_type() -> None:
    """Only a real center contributes slots when the graph has no edges."""
    block = DescrptDPA1(6.0, 0.5, 3, ntypes=2, attn_layer=0).se_atten
    block.compute_input_stats(
        [{"coord": np.zeros((1, 2, 3)), "atype": np.array([[0, -1]])}]
    )
    assert block.stats["r_0"].number == 3
    assert block.stats["a_0"].number == 9
    assert block.stats["r_1"].number == block.stats["a_1"].number == 0
    np.testing.assert_array_equal(block.mean, 0.0)
    np.testing.assert_array_equal(block.stddev[0], 1e-2)
    np.testing.assert_array_equal(block.stddev[1], 1e-1)
