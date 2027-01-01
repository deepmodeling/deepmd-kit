# SPDX-License-Identifier: LGPL-3.0-or-later
"""Input statistics use bounded neighborhoods and count vacant slots as zeros."""

from pathlib import (
    Path,
)

import array_api_strict
import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.dpa2.descriptor import (
    DescrptDPA2,
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3.repflow import (
    DescrptBlockRepflows,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    EnvMat,
    compute_smooth_weight,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.stats.env_mat import (
    EnvMatStat,
    merge_env_stat,
)
from deepmd.dpmodel.stats.moments import (
    StatItem,
)
from deepmd.execution.search.dense import (
    extend_input_and_build_neighbor_list,
)
from deepmd.train.prepare.stat_cache import (
    DirectoryCache,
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

    mean = mean.cpu().numpy()
    stddev = stddev.cpu().numpy()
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
                stddev[i, :, 1:],
                np.sqrt(np.square(angular).mean()),
                rtol=1e-15,
                atol=1e-15,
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
    path = DirectoryCache(str(tmp_path), "a")
    block = DescrptSeR(4.0, 2.0, [2, 2])
    expected = EnvMatStat(block)
    expected.load_or_compute_stats([_sample()], path)
    (path / "r_0").save_numpy(np.array(invalid))
    (path / "r_1").save_numpy(np.zeros(3))
    with pytest.raises(ValueError, match="r_0"):
        EnvMatStat(block).load_or_compute_stats([], DirectoryCache(str(tmp_path), "r"))
    measured = EnvMatStat(block)
    measured.load_or_compute_stats([_sample()], path)
    assert measured.stats == expected.stats


def test_cached_statistics_distinguish_radial_parameters(tmp_path: Path) -> None:
    """Each block sharing a cache must use its own cutoff and denominator."""
    sample = {
        "coord": np.array([[[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]]]),
        "atype": np.array([[0, 0]]),
    }
    path = DirectoryCache(str(tmp_path), "a")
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
        np.testing.assert_allclose(mean[..., 0].cpu().numpy(), expected, rtol=1e-14)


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
    np.testing.assert_array_equal(block.mean.cpu().numpy(), 0.0)
    np.testing.assert_array_equal(block.stddev[0].cpu().numpy(), 1e-2)
    np.testing.assert_array_equal(block.stddev[1].cpu().numpy(), 1e-1)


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
    np.testing.assert_allclose(base.mean[0, :, 0].cpu().numpy(), 2.0 / 6)
    np.testing.assert_array_equal(base.stddev.cpu().numpy(), 0.3)


def test_duplicate_sample_doubles_counts() -> None:
    """Duplicating a periodic sample leaves its population mean and variance unchanged."""
    base, link = [DescrptSeA(6.0, 0.5, [10, 10], seed=seed) for seed in (1, 2)]
    sample = _sample()
    base.compute_input_stats([sample])
    link.compute_input_stats([sample])
    mean, std = base.get_stat_mean_and_stddev()
    expected = mean.clone(), std.clone()
    counts = {key: stat.number for key, stat in base.stats.items()}
    merge_env_stat(base, link)
    assert counts
    for key, count in counts.items():
        assert base.stats[key].number == 2 * count
    torch.testing.assert_close(
        base.get_stat_mean_and_stddev(), expected, rtol=1e-7, atol=0
    )


def test_hybrid_subquota_sees_third_neighbor_in_stats_and_cache(tmp_path: Path) -> None:
    """With quotas [1, 1] and [2, 1] on A, A, B, child 0 sees B and isolates its cache."""
    # Center 0 (A @ 0.0) has neighbors A(1.0), A(2.1), B(2.5); center 1 (A @ 1.0)
    # has A(1.0), A(1.1), B(1.5). Standalone [1, 1] truncates to the nearest 2
    # candidates and omits B on both centers; inside the hybrid with [2, 1]
    # (parent limit 3), forward and stats both see B.
    coord = np.array(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.1, 0.0, 0.0], [2.5, 0.0, 0.0]]]
    )
    atype = np.array([[0, 0, 0, 1]], dtype=np.int64)
    sample = {"coord": coord, "atype": atype}
    rcut, rcut_smth = 6.0, 5.5

    standalone = DescrptSeA(rcut, rcut_smth, [1, 1], seed=1)
    first = DescrptSeA(rcut, rcut_smth, [1, 1], seed=1)
    second = DescrptSeA(rcut, rcut_smth, [2, 1], seed=2)
    hybrid = DescrptHybrid(list=[first, second])

    cache = DirectoryCache(str(tmp_path), "a")
    standalone.compute_input_stats([sample], cache)

    draws = 0

    def draw() -> list[dict]:
        nonlocal draws
        draws += 1
        return [sample]

    hybrid.compute_input_stats(draw, cache)
    assert draws == 1

    # Hand-compute child 0's raw radial and angular moments from the actual
    # hybrid parent slots [2, 1] sliced to [1, 1] for each center.
    _, _, _, nlist = extend_input_and_build_neighbor_list(
        coord, atype, rcut, [2, 1], mixed_types=False
    )
    child0_nlist = nlist[:, :, [0, 2]]
    env, _, _ = EnvMat(rcut, rcut_smth).call(coord, atype, child0_nlist)
    for t in range(2):
        rows = env[atype == t]
        _assert_moments(first.stats[f"r_{t}"], rows[..., 0])
        _assert_moments(first.stats[f"a_{t}"], rows[..., 1:])
    # Standalone [1, 1] misses B (atom 3) on centers 0 (d=2.5) and 1 (d=1.5),
    # both inside the unsmoothed region r <= rcut_smth where w(r) = 1.
    np.testing.assert_allclose(
        first.stats["r_0"].sum - standalone.stats["r_0"].sum,
        1.0 / 2.5 + 1.0 / 1.5,
        rtol=1e-14,
        atol=1e-14,
    )
    assert first.stats["r_1"] == standalone.stats["r_1"]

    # Child 1 matches standalone [2, 1] and reuses its cache entry.
    standalone_wide = DescrptSeA(rcut, rcut_smth, [2, 1], seed=3)
    standalone_wide.compute_input_stats(
        lambda: pytest.fail("Widest child cache must be reused by standalone [2, 1]"),
        cache,
    )
    torch.testing.assert_close(
        standalone_wide.get_stat_mean_and_stddev(),
        second.get_stat_mean_and_stddev(),
        rtol=1e-7,
        atol=0,
    )

    # Re-reading the hybrid from the cache skips sampling completely.
    restored = DescrptHybrid(
        list=[
            DescrptSeA(rcut, rcut_smth, [1, 1], seed=4),
            DescrptSeA(rcut, rcut_smth, [2, 1], seed=5),
        ]
    )
    restored.compute_input_stats(
        lambda: pytest.fail("Cached hybrid must not resample"),
        DirectoryCache(str(tmp_path), "r"),
    )
    for actual, expected in zip(
        restored.descrpt_list, hybrid.descrpt_list, strict=True
    ):
        torch.testing.assert_close(
            actual.get_stat_mean_and_stddev(),
            expected.get_stat_mean_and_stddev(),
            rtol=1e-7,
            atol=0,
        )

    # A hybrid with a wider sibling uses a distinct cache entry for child 0.
    wider_first = DescrptSeA(rcut, rcut_smth, [1, 1], seed=6)
    wider_hybrid = DescrptHybrid(
        list=[wider_first, DescrptSeA(rcut, rcut_smth, [4, 1], seed=7)]
    )
    with pytest.raises(FileNotFoundError):
        wider_hybrid.compute_input_stats([], DirectoryCache(str(tmp_path), "r"))

    # Deserializing a hybrid preserves existing weight statistics without recomputation.
    saved = DescrptHybrid.deserialize(hybrid.serialize())
    for actual, expected in zip(saved.descrpt_list, hybrid.descrpt_list, strict=True):
        torch.testing.assert_close(
            actual.get_stat_mean_and_stddev(),
            expected.get_stat_mean_and_stddev(),
            rtol=0,
            atol=0,
        )


def test_hybrid_model_vs_descriptor_exclusions_and_padding() -> None:
    """Model exclusions compact before mixed child prefixes; descriptor exclusions do not."""
    # Center 0 (type 0) has neighbors at x = 0.5 (type 1), 1.0 (type 0), 1.5 (type 0),
    # 2.0 (type 2), plus a padded column (-1) that must be ignored.
    coord = np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [99.0, 99.0, 99.0],
            ]
        ]
    )
    atype = np.array([[0, 1, 0, 0, 2, -1]], dtype=np.int8)
    rcut, rcut_smth = 6.0, 5.5

    def make_hybrid(desc_excl: list[tuple[int, int]]) -> DescrptHybrid:
        return DescrptHybrid(
            list=[
                DescrptDPA1(
                    rcut,
                    rcut_smth,
                    2,
                    ntypes=3,
                    attn_layer=0,
                    exclude_types=desc_excl,
                    seed=1,
                ),
                DescrptSeA(rcut, rcut_smth, [1, 0, 2], seed=2),
                DescrptSeR(rcut, rcut_smth, [3, 1, 0], seed=3),
            ]
        )

    # Model exclusion (0, 1) removes atom 1 from the parent's 4-neighbor row before
    # DPA1 takes its 2-neighbor prefix -> center 0 sees atoms 2 (1.0) and 3 (1.5).
    model_excl = make_hybrid([])
    model_excl.compute_input_stats(
        [{"coord": coord, "atype": atype, "pair_exclude_types": [(0, 1)]}]
    )
    # Descriptor exclusion (0, 1) applies after DPA1 takes its first 2 candidates
    # [atom 1 (0.5), atom 2 (1.0)] -> atom 1 is zeroed and center 0 sees only atom 2.
    desc_excl = make_hybrid([(0, 1)])
    desc_excl.compute_input_stats([{"coord": coord, "atype": atype}])

    r_model = model_excl.descrpt_list[0].se_atten.stats["r_0"]
    r_desc = desc_excl.descrpt_list[0].se_atten.stats["r_0"]
    # Three type-0 centers with 2 slots each -> 6 slots, ignoring the -1 padding row.
    assert r_model.number == r_desc.number == 6
    # Compaction adds atom 3 (d=1.5) for center 0 and atom 0 (d=1.0) for center 2.
    np.testing.assert_allclose(
        r_model.sum - r_desc.sum,
        1.0 / 1.5 + 1.0 / 1.0,
        rtol=1e-14,
        atol=1e-14,
    )

    # Without padding, the moments are identical.
    unpadded = make_hybrid([])
    unpadded.compute_input_stats(
        [
            {
                "coord": coord[:, :-1],
                "atype": atype[:, :-1].astype(np.int64),
                "pair_exclude_types": [(0, 1)],
            }
        ]
    )
    for actual, expected in zip(
        model_excl.descrpt_list, unpadded.descrpt_list, strict=True
    ):
        torch.testing.assert_close(
            actual.get_stat_mean_and_stddev(),
            expected.get_stat_mean_and_stddev(),
            rtol=1e-15,
            atol=1e-15,
        )


def test_dpa2_repformers_compacts_model_exclusions_from_parent_limit() -> None:
    """DPA2 blocks share one parent graph so model exclusions match call_graph."""
    coord = np.array(
        [[[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [1.0, 0.0, 0.0], [1.4, 0.0, 0.0]]]
    )
    atype = np.array([[0, 1, 1, 0]], dtype=np.int64)

    def make_dpa2(exclude_types: list[tuple[int, int]]) -> DescrptDPA2:
        return DescrptDPA2(
            ntypes=2,
            repinit=RepinitArgs(rcut=6.0, rcut_smth=5.5, nsel=3, set_davg_zero=False),
            repformer=RepformerArgs(
                rcut=4.0, rcut_smth=3.5, nsel=2, nlayers=1, set_davg_zero=False
            ),
            exclude_types=exclude_types,
            seed=1,
        )

    model_excl = make_dpa2([])
    model_excl.compute_input_stats(
        [{"coord": coord, "atype": atype, "pair_exclude_types": [(0, 1)]}]
    )
    desc_excl = make_dpa2([(0, 1)])
    desc_excl.compute_input_stats([{"coord": coord, "atype": atype}])

    # Under model exclusion (0, 1), center 0 (type 0) compacts out atoms 1 and 2
    # from the 3-neighbor parent and sees atom 3 (d=1.4) in repformers (nsel=2).
    # Under descriptor exclusion, atoms 1 and 2 occupy both repformer slots.
    r_model = model_excl.repformers.stats["r_0"].sum
    r_desc = desc_excl.repformers.stats["r_0"].sum
    expected_edge = compute_smooth_weight(np.array([1.4]), 3.5, 4.0)[0] / 1.4
    # Both type-0 centers (atoms 0 and 3) gain the (0, 3) edge at d=1.4.
    np.testing.assert_allclose(r_model - r_desc, 2.0 * expected_edge, rtol=1e-14)


def test_angular_scale_is_invariant_to_bond_orientation() -> None:
    """One occupied unit slot and one empty slot give a common RMS of 1/sqrt(6)."""
    for direction in ([1.0, 0.0, 0.0], np.ones(3) / np.sqrt(3)):
        descriptor = DescrptSeA(6.0, 2.0, [1, 1], env_protection=0.0, seed=1)
        sample = {
            "coord": np.array([[[0.0, 0.0, 0.0], direction]]),
            "atype": np.array([[0, 1]]),
        }
        descriptor.compute_input_stats([sample])
        _, scale = descriptor.get_stat_mean_and_stddev()
        np.testing.assert_allclose(
            scale[..., 1:].cpu().numpy(), 1.0 / np.sqrt(6), rtol=1e-14
        )
