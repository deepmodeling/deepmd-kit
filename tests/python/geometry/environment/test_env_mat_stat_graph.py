# SPDX-License-Identifier: LGPL-3.0-or-later
"""Input statistics use bounded neighborhoods and count vacant slots as zeros."""

from pathlib import (
    Path,
)

import array_api_strict
import numpy as np
import pytest

from deepmd.dpmodel.descriptor import (
    DescrptDPA1,
    DescrptSeA,
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.repflows import (
    DescrptBlockRepflows,
)
from deepmd.dpmodel.neighbor.env_mat import (
    EnvMat,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.dpmodel.stats import (
    StatItem,
)
from deepmd.dpmodel.stats.env_mat import (
    EnvMatStat,
    merge_env_stat,
)
from deepmd.files.paths import (
    DPPath,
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


def _check_input_stats(
    descriptor_type: type[DescrptSeA | DescrptSeR | DescrptDPA1],
    exclude_types: list[tuple[int, int]],
    pair_exclude_types: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Check raw moments and stored normalization against explicit padded rows."""
    sample = _sample()
    atype = sample["atype"]
    radial_only = descriptor_type is DescrptSeR
    if descriptor_type is DescrptDPA1:
        descriptor = DescrptDPA1(
            6.0, 0.5, [1, 1], ntypes=2, attn_layer=0, exclude_types=exclude_types
        )
    else:
        sel = [10, 10] if radial_only else [1, 1]
        descriptor = descriptor_type(6.0, 0.5, sel, exclude_types=exclude_types)
    descriptor.compute_input_stats(
        [{**sample, "pair_exclude_types": pair_exclude_types}]
    )
    mean, stddev = descriptor.get_stat_mean_and_stddev()

    if descriptor_type is DescrptDPA1:
        for values in (mean, stddev):
            np.testing.assert_array_equal(
                values, np.broadcast_to(values[:, :1], values.shape)
            )
        descriptor = descriptor.se_atten

    coord_ext, atype_ext, _, nlist = extend_input_and_build_neighbor_list(
        sample["coord"],
        atype,
        6.0,
        descriptor.get_sel(),
        mixed_types=descriptor.mixed_types(),
        box=sample["box"],
        pair_excl=PairExclusions(2, pair_exclude_types),
    )
    env, _, _ = EnvMat(6.0, 0.5).call(
        coord_ext, atype_ext, nlist, radial_only=radial_only
    )
    mask = PairExclusions(2, exclude_types)(nlist, atype_ext)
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
            angular = rows[..., 1:]
            _assert_moments(descriptor.stats[f"a_{i}"], angular)
            np.testing.assert_array_equal(mean[i, :, 1:], 0.0)
            np.testing.assert_allclose(
                stddev[i, :, 1:], angular.std(), rtol=1e-15, atol=1e-15
            )
    return mean, stddev


def test_exclusion_levels_match_dense_environment() -> None:
    """Model and descriptor exclusions remove the same nonzero contributions."""
    control = _check_input_stats(DescrptSeA, [], [])
    model = _check_input_stats(DescrptSeA, [], [(0, 1)])
    descriptor = _check_input_stats(DescrptSeA, [(0, 1)], [])
    np.testing.assert_allclose(model, descriptor, rtol=1e-14, atol=1e-14)
    assert not np.allclose(control[1], model[1])


@pytest.mark.parametrize(
    ("descriptor_type", "exclude_types", "pair_exclude_types"),
    [
        (DescrptSeR, [(0, 0)], [(1, 1)]),
        (DescrptDPA1, [], []),
        (DescrptDPA1, [], [(0, 1)]),
    ],
)
def test_input_stats_match_dense_environment(
    descriptor_type: type[DescrptSeR | DescrptDPA1],
    exclude_types: list[tuple[int, int]],
    pair_exclude_types: list[tuple[int, int]],
) -> None:
    _check_input_stats(descriptor_type, exclude_types, pair_exclude_types)


@pytest.mark.parametrize(
    "invalid", [[1, 2], [1, np.nan, 3], [0, 1, 0], [-1, 0, 2], [3, 2, -1]]
)
def test_invalid_environment_statistics(tmp_path: Path, invalid: list[float]) -> None:
    """A malformed row invalidates the group, including other cached types."""
    path = DPPath(str(tmp_path), "a")
    block = DescrptSeR(4.0, 2.0, [2, 2])
    expected = EnvMatStat(block)
    expected.load_or_compute_stats([_sample()], path)
    (path / "r_0").save_numpy(np.array(invalid))
    (path / "r_1").save_numpy(np.zeros(3))
    with pytest.raises(ValueError, match="r_0"):
        EnvMatStat(block).load_or_compute_stats([], DPPath(str(tmp_path), "r"))
    measured = EnvMatStat(block)
    measured.load_or_compute_stats([_sample()], path)
    assert measured.stats == expected.stats


def test_cached_statistics_distinguish_radial_parameters(tmp_path: Path) -> None:
    """Each block sharing a cache must use its own cutoff and denominator."""
    sample = {
        "coord": np.array([[[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]]]),
        "atype": np.array([[0, 0]]),
    }
    path = DPPath(str(tmp_path), "a")
    for rcut, smooth, protection in (
        (4.0, 3.0, 0.0),
        (4.0, 3.0, 0.125),
        (4.001, 3.0, 0.0),
        (4.0, 3.001, 0.0),
    ):
        descriptor = DescrptDPA1(
            rcut, smooth, 2, ntypes=1, attn_layer=0, env_protection=protection
        )
        descriptor.compute_input_stats([sample], path)
        mean, _ = descriptor.get_stat_mean_and_stddev()
        # Each center has one neighbor in the switching region and one vacancy.
        u = (3.5 - smooth) / (rcut - smooth)
        switch = 1 - 10 * u**3 + 15 * u**4 - 6 * u**5
        expected = switch / (2 * (3.5 + protection))
        np.testing.assert_allclose(mean[..., 0], expected, rtol=1e-14)


def test_dpa1_block_accepts_missing_box_for_nonperiodic_sample() -> None:
    """A missing box key and an explicit None both denote a nonperiodic system."""
    descriptor = DescrptDPA1(6.0, 0.5, 20, ntypes=2, attn_layer=0).se_atten
    sample = {
        key: array_api_strict.asarray(value)
        for key, value in _sample().items()
        if key != "box"
    }
    missing = EnvMatStat(descriptor)
    missing.load_or_compute_stats([sample])
    explicit = EnvMatStat(descriptor)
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


def test_duplicate_sample_doubles_counts() -> None:
    """Duplicating a periodic sample leaves its population mean and variance unchanged."""
    base, link = [DescrptSeA(6.0, 0.5, [10, 10], seed=seed) for seed in (1, 2)]
    sample = _sample()
    base.compute_input_stats([sample])
    link.compute_input_stats([sample])
    mean, std = base.get_stat_mean_and_stddev()
    expected = mean.copy(), std.copy()
    counts = {key: stat.number for key, stat in base.stats.items()}
    merge_env_stat(base, link)
    assert counts
    for key, count in counts.items():
        assert base.stats[key].number == 2 * count
    np.testing.assert_allclose(base.get_stat_mean_and_stddev(), expected)
