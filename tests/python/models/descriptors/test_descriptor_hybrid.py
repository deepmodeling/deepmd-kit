# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.dpa3 import (
    DescrptDPA3,
)
from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.descriptor.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.neighbor.graph import (
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
)

from ....cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)
from ....cases.models.bounded_descriptors import (
    DPA2_CONFIG,
    descriptor_dpa3,
    se_e2_a_child,
)
from ....cases.models.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from ....cases.seed import (
    GLOBAL_SEED,
)
from ...support.descriptor_cases import (
    dpa3,
)


class TestDescrptHybrid(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

    def test_hybrid_statistics_and_cutoffs(self) -> None:
        sea = DescrptSeA(self.rcut, self.rcut_smth, self.sel, seed=GLOBAL_SEED)
        attention = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            sum(self.sel) - 1,
            ntypes=self.nt,
            seed=GLOBAL_SEED,
        )
        radial = DescrptSeR(self.rcut / 2, self.rcut_smth / 2, [3, 1], seed=GLOBAL_SEED)
        hybrid = DescrptHybrid(list=[sea, attention, radial])
        self.assertAlmostEqual(hybrid.get_env_protection(), 0.0)
        self.assertAlmostEqual(hybrid.get_rcut_smth(), self.rcut_smth / 2)

        rng = np.random.default_rng(GLOBAL_SEED)
        mean, std = hybrid.get_stat_mean_and_stddev()
        offsets = [rng.normal(size=value.shape) for value in mean]
        scales = [0.1 + np.abs(rng.normal(size=value.shape)) for value in std]
        hybrid.set_stat_mean_and_stddev(offsets, scales)
        expected = hybrid.call(self.coord_ext, self.atype_ext, self.nlist)
        self.assertEqual(hybrid.get_rotation_dim(), expected[1].shape[-2])
        restored = DescrptHybrid.deserialize(hybrid.serialize())
        for model in (hybrid, restored):
            for child, offset, scale in zip(
                model.descrpt_list, offsets, scales, strict=True
            ):
                np.testing.assert_array_equal(
                    child.get_stat_mean_and_stddev(), (offset, scale)
                )
        actual = restored.call(self.coord_ext, self.atype_ext, self.nlist)
        for index in (0, 1):
            np.testing.assert_allclose(actual[index], expected[index])

    def test_serialization_preserves_vacant_slots(self) -> None:
        """Excluding a real neighbor leaves the networks for vacant slots intact."""
        args = (self.rcut, self.rcut_smth, self.sel)
        hybrid = DescrptHybrid(
            list=[
                DescrptSeA(
                    *args, type_one_side=False, exclude_types=[[0, 1]], seed=GLOBAL_SEED
                ),
                DescrptSeT(*args, exclude_types=[(0, 1)], seed=GLOBAL_SEED),
            ]
        )
        inputs = (self.coord_ext, self.atype_ext, self.nlist)
        baseline = hybrid.call(*inputs)[0]
        mean, std = hybrid.get_stat_mean_and_stddev()
        hybrid.set_stat_mean_and_stddev([np.full_like(m, 0.3) for m in mean], std)
        expected = hybrid.call(*inputs)[0]
        # All real neighbors of center 2 in frame 0 are excluded.
        offset = 0
        for child in hybrid.descrpt_list:
            stop = offset + child.get_dim_out()
            assert not np.allclose(
                baseline[0, 2, offset:stop], expected[0, 2, offset:stop]
            )
            offset = stop
        restored = DescrptHybrid.deserialize(copy.deepcopy(hybrid.serialize()))
        np.testing.assert_allclose(restored.call(*inputs)[0], expected)

    def test_zero_neighbor_capacity(self) -> None:
        """A zero-width species contributes no rows to either type of sum."""
        width = self.sel[0]
        children = (DescrptSeR, DescrptSeT)
        hybrid = DescrptHybrid(
            list=[
                cls(self.rcut, self.rcut_smth, [width, 0], seed=GLOBAL_SEED)
                for cls in children
            ]
        )
        nlist = self.nlist[..., :width]
        result, rotation, *_ = hybrid.call(self.coord_ext, self.atype_ext, nlist)
        # All surviving slots use the first species network. With default
        # statistics the center's type has no effect on its input.
        expected = [
            cls(self.rcut, self.rcut_smth, [width], seed=GLOBAL_SEED).call(
                self.coord_ext, np.zeros_like(self.atype_ext), nlist
            )[0]
            for cls in children
        ]
        np.testing.assert_allclose(result, np.concatenate(expected, axis=-1))
        self.assertIsNone(rotation)
        self.assertEqual(hybrid.get_rotation_dim(), 0)

    def test_element_order_and_failed_updates(self) -> None:
        """Children share one type index and reject unsupported updates together."""
        order = ["H", "O"]
        args = (self.rcut, self.rcut_smth, self.sel)
        attention = DescrptDPA1(
            *args, ntypes=2, type_map=order, tebd_input_mode="strip", seed=GLOBAL_SEED
        )
        angular = DescrptSeT(*args, type_map=order, seed=GLOBAL_SEED)
        with pytest.raises(ValueError, match=r"Hybrid child 1.*type_map"):
            DescrptHybrid(list=[attention, DescrptSeA(*args, type_map=order[::-1])])
        hybrid = DescrptHybrid(list=[attention, angular])
        inputs = (self.coord_ext, self.atype_ext, self.nlist)
        expected = hybrid.call(*inputs)[0]
        with pytest.raises(NotImplementedError, match="type map"):
            hybrid.change_type_map(["O"])
        with pytest.raises(NotImplementedError, match="compression"):
            hybrid.enable_compression(0.5)
        assert not attention.compress
        assert hybrid.get_type_map() == order
        np.testing.assert_array_equal(hybrid.call(*inputs)[0], expected)

    def test_compression_prepares_each_leaf_before_binding(self) -> None:
        """An invalid grid leaves all shared and type-only tables unbound."""
        args = (self.rcut, self.rcut_smth, self.sel)
        attention = DescrptDPA1(
            *args,
            ntypes=self.nt,
            tebd_input_mode="strip",
            attn_layer=1,
            seed=GLOBAL_SEED,
        )
        radial = DescrptSeR(*args, seed=GLOBAL_SEED)
        hybrid = DescrptHybrid(list=[attention, radial, radial])
        inputs = (self.coord_ext, self.atype_ext, self.nlist)
        expected = hybrid.call(*inputs)[0]
        with (
            pytest.warns(UserWarning, match="type embedding"),
            pytest.raises(ValueError, match="strides"),
        ):
            hybrid.enable_compression(0.5, table_stride_1=0)
        assert not attention.compress and not radial.compress
        assert attention.type_embd_data is None
        with pytest.warns(UserWarning, match="type embedding"):
            hybrid.enable_compression(0.5)
        assert attention.compress and radial.compress
        np.testing.assert_allclose(hybrid.call(*inputs)[0], expected)

    def test_inconsistent_protection(self) -> None:
        sea = DescrptSeA(self.rcut, self.rcut_smth, self.sel)
        radial = DescrptSeR(
            self.rcut / 2, self.rcut_smth / 2, [3, 1], env_protection=0.1
        )
        with self.assertRaisesRegex(ValueError, "protection"):
            DescrptHybrid(list=[sea, radial]).get_env_protection()


@pytest.mark.parametrize(
    ("second", "expected"),
    [([5.0, 1.0], [5.0, 1.0]), (None, None), ([6.0, 1.0], None)],
)
def test_shared_default_charge_spin(
    second: list[float] | None, expected: list[float] | None
) -> None:
    def _make_dpa3(default_chg_spin: list[float] | None) -> DescrptDPA3:
        return DescrptDPA3(
            **dpa3(
                4.0,
                0.5,
                [6, 6],
                ["O", "H"],
                add_chg_spin_ebd=True,
                default_chg_spin=default_chg_spin,
            )
        )

    hybrid = DescrptHybrid(list=[_make_dpa3([5.0, 1.0]), _make_dpa3(second)])
    assert hybrid.get_default_chg_spin() == expected


def test_hybrid_conflicting_default_charge_spin_requires_explicit_state() -> None:
    """Children with differing default charge states never silently diverge."""

    def _make_dpa3(default_chg_spin: list[float] | None, seed: int) -> DescrptDPA3:
        return DescrptDPA3(
            **dpa3(
                4.0,
                0.5,
                [4, 4],
                ["O", "H"],
                add_chg_spin_ebd=True,
                default_chg_spin=default_chg_spin,
                seed=seed,
            )
        )

    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    atype = np.array([[0, 1]], dtype=np.int64)

    divergent = DescrptHybrid(
        list=[_make_dpa3([0.0, 1.0], 1), _make_dpa3([1.0, 2.0], 2)]
    )
    graph = build_bounded_graph(
        coord,
        atype,
        None,
        divergent.get_rcut(),
        divergent.get_nsel(),
        edge_dtype=coord.dtype,
    )
    nlist = build_neighbor_list(
        coord, atype, 2, divergent.get_rcut(), divergent.get_sel(), False
    )
    mapping = np.array([[0, 1]], dtype=np.int64)
    with pytest.raises(ValueError, match="charge_spin"):
        divergent.call_graph(graph, atype.ravel())
    with pytest.raises(ValueError, match="charge_spin"):
        divergent.call(coord, atype, nlist, mapping)

    explicit = np.array([[2.0, 3.0]])
    actual = divergent.call_graph(graph, atype.ravel(), charge_spin=explicit).invariant
    expected = np.concatenate(
        [
            child.call_graph(graph, atype.ravel(), charge_spin=explicit).invariant
            for child in divergent.descrpt_list
        ],
        axis=-1,
    )
    np.testing.assert_allclose(actual, expected)

    # Agreeing defaults apply consistently to both graph and slot evaluation.
    agreed = DescrptHybrid(list=[_make_dpa3([1.0, 2.0], 1), _make_dpa3([1.0, 2.0], 2)])
    np.testing.assert_allclose(
        agreed.call_graph(graph, atype.ravel()).invariant,
        agreed.call_graph(
            graph, atype.ravel(), charge_spin=np.array([[1.0, 2.0]])
        ).invariant,
    )
    np.testing.assert_allclose(
        agreed.call(coord, atype, nlist, mapping)[0],
        agreed.call(coord, atype, nlist, mapping, charge_spin=np.array([[1.0, 2.0]]))[
            0
        ],
    )


def test_hybrid_dpa4c_calibration_rejects_missing_state_on_divergent_defaults() -> None:
    """Calibration refuses omitted or placeholder charge_spin when defaults disagree."""

    def _make_dpa4c(default_chg_spin: list[float] | None, seed: int) -> DescrptDPA4C:
        return DescrptDPA4C(
            rcut=3.0,
            ntypes=2,
            channels=8,
            n_radial=4,
            lmax=2,
            n_blocks=1,
            precision="float64",
            type_map=["O", "H"],
            add_chg_spin_ebd=True,
            default_chg_spin=default_chg_spin,
            seed=seed,
        )

    coord = np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [1.1, 0.2, -0.1],
                [-0.4, 0.9, 0.3],
                [0.2, -0.5, 1.2],
                [-0.7, -0.3, -0.8],
            ]
        ],
        dtype=np.float64,
    )
    atype = np.array([[0, 1, 0, 1, 0]], dtype=np.int64)
    sample = {"coord": coord, "atype": atype}

    first = _make_dpa4c([0.0, 1.0], 1)
    second = _make_dpa4c([1.0, 2.0], 2)
    initial_std = first.stddev.copy()
    hybrid = DescrptHybrid(list=[first, second])

    for bad in (
        sample,
        {**sample, "charge_spin": np.zeros((1, 2)), "find_charge_spin": False},
    ):
        with pytest.raises(ValueError, match="default_chg_spin"):
            hybrid.compute_input_stats([bad])
        np.testing.assert_array_equal(first.stddev, initial_std)

    hybrid.compute_input_stats([{**sample, "charge_spin": np.array([[0.0, 1.0]])}])
    assert not np.array_equal(first.stddev, initial_std)

    # Folded/compressed charge state participates in the common default check.
    first.compress = True
    assert hybrid.get_default_chg_spin() is None
    plain = DescrptDPA4C(
        rcut=3.0,
        ntypes=2,
        channels=8,
        n_radial=4,
        lmax=2,
        n_blocks=1,
        precision="float64",
        type_map=["O", "H"],
    )
    assert DescrptHybrid(list=[first, plain]).get_default_chg_spin() == [0.0, 1.0]
    matching = _make_dpa4c([0.0, 1.0], 3)
    assert DescrptHybrid(list=[first, matching]).get_default_chg_spin() == [0.0, 1.0]


@pytest.mark.parametrize(
    ("child", "messages", "exchange"),
    [
        ("se_e2_a", False, False),
        ("dpa1", False, False),
        ("dpa2", True, True),
        ("dpa3_local", True, False),
        ("dpa3_ghost", True, True),
    ],
)
def test_message_passing(child: str, messages: bool, exchange: bool) -> None:
    """Only children that read remote features require a halo exchange."""
    from deepmd.config.factory import get_model as get_array_model

    if child.startswith("dpa3"):
        config = descriptor_dpa3 | {"use_loc_mapping": child == "dpa3_local"}
    elif child == "dpa2":
        config = DPA2_CONFIG["descriptor"]
    elif child == "dpa1":
        config = SMALL_DPA1_CONFIG["descriptor"] | {"attn_layer": 1}
    else:
        config = se_e2_a_child()
    model = get_array_model(
        {
            "type_map": ["O", "H"],
            "descriptor": {"type": "hybrid", "list": [se_e2_a_child(), config]},
            "fitting_net": {"neuron": [4, 4], "seed": GLOBAL_SEED},
        }
    )
    hybrid = model.atomic_model.descriptor
    for descriptor in (hybrid.descrpt_list[1], hybrid):
        assert descriptor.has_message_passing() is messages
        assert descriptor.has_message_passing_across_ranks() is exchange
