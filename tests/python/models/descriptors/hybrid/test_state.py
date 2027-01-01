# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest

import numpy as np
import pytest
import torch

from deepmd.dpmodel.definition.constraints import (
    env_protection_descriptors,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.dpa3.descriptor import (
    DescrptDPA3,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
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
from deepmd.dpmodel.descriptor.se.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.execution.search.dense import (
    build_neighbor_list,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.cluster import (
    five_atom_cluster,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.model_inputs.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from tests.cases.model_inputs.dpa2 import (
    DPA2_CONFIG,
)
from tests.cases.model_inputs.dpa3 import (
    descriptor_dpa3,
)
from tests.cases.model_inputs.se_a import (
    se_e2_a_child,
)
from tests.python.models.assembly.construction.descriptor_inputs import (
    dpa3,
)
from tests.python.models.descriptors.invariants.descriptor_checks import (
    DescriptorFrame,
)


class TestDescrptHybrid(DescriptorFrame, unittest.TestCase):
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
        offsets = [value.new_tensor(rng.normal(size=value.shape)) for value in mean]
        scales = [
            value.new_tensor(0.1 + np.abs(rng.normal(size=value.shape)))
            for value in std
        ]
        hybrid.set_stat_mean_and_stddev(offsets, scales)
        expected = hybrid(self.coord_ext, self.atype_ext, self.nlist)
        self.assertEqual(hybrid.get_rotation_dim(), expected[1].shape[-2])
        restored = DescrptHybrid.deserialize(hybrid.serialize())
        for model in (hybrid, restored):
            for child, offset, scale in zip(
                model.descrpt_list, offsets, scales, strict=True
            ):
                torch.testing.assert_close(
                    child.get_stat_mean_and_stddev(), (offset, scale), rtol=0, atol=0
                )
        actual = restored(self.coord_ext, self.atype_ext, self.nlist)
        for index in (0, 1):
            torch.testing.assert_close(
                actual[index], expected[index], rtol=1e-7, atol=0
            )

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
        baseline = hybrid(*inputs)[0]
        mean, std = hybrid.get_stat_mean_and_stddev()
        hybrid.set_stat_mean_and_stddev([torch.full_like(m, 0.3) for m in mean], std)
        expected = hybrid(*inputs)[0]
        # All real neighbors of center 2 in frame 0 are excluded.
        offset = 0
        for child in hybrid.descrpt_list:
            stop = offset + child.get_dim_out()
            assert not torch.allclose(
                baseline[0, 2, offset:stop], expected[0, 2, offset:stop]
            )
            offset = stop
        restored = DescrptHybrid.deserialize(copy.deepcopy(hybrid.serialize()))
        torch.testing.assert_close(restored(*inputs)[0], expected, rtol=1e-7, atol=0)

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
        result, rotation, *_ = hybrid(self.coord_ext, self.atype_ext, nlist)
        # All surviving slots use the first species network. With default
        # statistics the center's type has no effect on its input.
        expected = [
            cls(self.rcut, self.rcut_smth, [width], seed=GLOBAL_SEED)(
                self.coord_ext, torch.zeros_like(self.atype_ext), nlist
            )[0]
            for cls in children
        ]
        torch.testing.assert_close(
            result, torch.cat(expected, dim=-1), rtol=1e-7, atol=0
        )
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
        expected = hybrid(*inputs)[0]
        with pytest.raises(NotImplementedError, match="type map"):
            hybrid.change_type_map(["O"])
        assert hybrid.get_type_map() == order
        torch.testing.assert_close(hybrid(*inputs)[0], expected, rtol=0, atol=0)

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
        flow = DescrptDPA3(**dpa3(*args, ["O", "H"]))
        with pytest.raises(NotImplementedError, match="compression"):
            DescrptHybrid(list=[attention, flow]).enable_compression(0.5)
        assert not attention.compress

        hybrid = DescrptHybrid(list=[attention, radial, attention])
        inputs = (self.coord_ext, self.atype_ext, self.nlist)
        scalar, basis = attention(*inputs)[:2]
        expected = torch.cat((scalar, radial(*inputs)[0], scalar), dim=-1)
        rotation = torch.cat((basis, basis), dim=-2)
        torch.testing.assert_close(
            hybrid(*inputs)[:2], (expected, rotation), rtol=1e-7, atol=0
        )
        with pytest.raises(ValueError, match="strides"):
            hybrid.enable_compression(0.5, table_stride_1=0)
        assert not attention.compress and not radial.compress
        assert attention.type_embd_data is None
        hybrid.enable_compression(0.5)
        assert not attention.geo_compress
        assert attention.compress and radial.compress
        torch.testing.assert_close(
            hybrid(*inputs)[:2], (expected, rotation), rtol=1e-7, atol=0
        )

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

    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.tensor([[0, 1]], dtype=torch.int64, device=default_device())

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
    mapping = torch.tensor([[0, 1]], dtype=torch.int64, device=default_device())
    with pytest.raises(ValueError, match="charge_spin"):
        divergent.call_graph(graph, atype.ravel())
    with pytest.raises(ValueError, match="charge_spin"):
        divergent(coord, atype, nlist, mapping)

    explicit = torch.tensor([[2.0, 3.0]], dtype=torch.float64, device=default_device())
    actual = divergent.call_graph(graph, atype.ravel(), charge_spin=explicit).invariant
    expected = torch.cat(
        [
            child.call_graph(graph, atype.ravel(), charge_spin=explicit).invariant
            for child in divergent.descrpt_list
        ],
        dim=-1,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-7, atol=0)

    # Agreeing defaults apply consistently to both graph and slot evaluation.
    agreed = DescrptHybrid(list=[_make_dpa3([1.0, 2.0], 1), _make_dpa3([1.0, 2.0], 2)])
    torch.testing.assert_close(
        agreed.call_graph(graph, atype.ravel()).invariant,
        agreed.call_graph(
            graph, atype.ravel(), charge_spin=coord.new_tensor([[1.0, 2.0]])
        ).invariant,
        rtol=1e-7,
        atol=0,
    )
    torch.testing.assert_close(
        agreed(coord, atype, nlist, mapping)[0],
        agreed(
            coord, atype, nlist, mapping, charge_spin=coord.new_tensor([[1.0, 2.0]])
        )[0],
        rtol=1e-7,
        atol=0,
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

    positions, types = five_atom_cluster()
    coord = torch.tensor(positions, device=default_device())
    atype = torch.tensor(types, device=default_device())
    sample = {"coord": coord, "atype": atype}

    first = _make_dpa4c([0.0, 1.0], 1)
    second = _make_dpa4c([1.0, 2.0], 2)
    initial_std = first.stddev.clone()
    hybrid = DescrptHybrid(list=[first, second])

    for bad in (
        sample,
        {
            **sample,
            "charge_spin": torch.zeros(
                (1, 2), dtype=torch.float64, device=default_device()
            ),
            "find_charge_spin": False,
        },
    ):
        with pytest.raises(ValueError, match="default_chg_spin"):
            hybrid.compute_input_stats([bad])
        torch.testing.assert_close(first.stddev, initial_std, rtol=0, atol=0)

    hybrid.compute_input_stats(
        [{**sample, "charge_spin": coord.new_tensor([[0.0, 1.0]])}]
    )
    assert not torch.equal(first.stddev, initial_std)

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
    from deepmd.dpmodel import (
        build,
    )

    if child.startswith("dpa3"):
        config = descriptor_dpa3 | {"use_loc_mapping": child == "dpa3_local"}
    elif child == "dpa2":
        config = DPA2_CONFIG["descriptor"]
    elif child == "dpa1":
        config = SMALL_DPA1_CONFIG["descriptor"] | {"attn_layer": 1}
    else:
        config = se_e2_a_child()
    model = build(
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


def test_hybrid_only_configures_environment_matrix_children() -> None:
    environment = {"type": "se_e2_a", "env_protection": 0.02}
    dpa4 = {"type": "DPA4", "eps": 1e-7}
    nested_environment = {"type": "se_atten"}
    hybrid = {
        "type": "hybrid",
        "env_protection": 0.04,
        "list": [nested_environment, {"type": "dpa4c"}, {"type": "SeZM"}],
    }
    descriptor = {
        "type": "hybrid",
        "env_protection": 0.03,
        "list": [environment, dpa4, hybrid],
    }
    (first_path, first), (second_path, second) = env_protection_descriptors(descriptor)
    assert first_path == (0,)
    assert second_path == (2, 0)
    assert first is environment and second is nested_environment
    assert environment["env_protection"] == 0.02
    assert nested_environment["env_protection"] == 0.04
    assert "env_protection" not in descriptor
    assert "env_protection" not in hybrid
    assert dpa4 == {"type": "DPA4", "eps": 1e-7}
