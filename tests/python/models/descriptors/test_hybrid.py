# SPDX-License-Identifier: LGPL-3.0-or-later

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DPDescrptDPA1
from deepmd.dpmodel.descriptor.hybrid import DescrptHybrid as DPDescrptHybrid
from deepmd.dpmodel.descriptor.se_e2_a import DescrptSeA as DPDescrptSeA
from deepmd.dpmodel.descriptor.se_r import DescrptSeR as DPDescrptSeR
from deepmd.dpmodel.descriptor.se_t_tebd import DescrptSeTTebd as DPDescrptSeTTebd
from deepmd.dpmodel.model.ener_model import EnergyModel as DPEnergyModel
from deepmd.dpmodel.neighbor.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.graph import (
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.descriptors import (
    DescrptSeA,
    DescrptSeR,
)
from deepmd.execution.descriptors.dpa1 import (
    DescrptDPA1,
)
from deepmd.execution.descriptors.hybrid import (
    DescrptHybrid,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.env import (
    PRECISION_DICT,
)

from ....cases.models.bounded_descriptors import (
    se_e2_a_child,
)
from ....cases.seed import (
    GLOBAL_SEED,
)
from .descriptor_cases import (
    RCUT,
    RCUT_SMTH,
    SEL,
    check_consistency,
    check_export,
    check_gradients,
    set_statistics,
)


def _descriptor(precision: str) -> DescrptHybrid:
    return DescrptHybrid(
        list=[
            DescrptSeA(RCUT, RCUT_SMTH, SEL, precision=precision, seed=GLOBAL_SEED),
            DescrptSeR(RCUT, RCUT_SMTH, SEL, precision=precision, seed=GLOBAL_SEED),
        ]
    ).to(env.DEVICE)


def test_consistency() -> None:
    check_consistency(_descriptor("float64"))


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_exportable(prec: str) -> None:
    check_export(_descriptor(prec), prec)


def test_make_fx() -> None:
    descriptor = _descriptor("float64")
    set_statistics(descriptor)
    check_gradients(descriptor)


def test_hybrid_ranked_graph() -> None:
    """Keep the parent budget, per-child prefixes and endpoint precisions."""
    angular = DescrptSeA(
        3.0,
        0.5,
        [1, 0, 2],
        neuron=[4, 8],
        axis_neuron=2,
        precision="float32",
        seed=GLOBAL_SEED,
    )
    radial = DescrptSeR(
        3.0, 0.5, [4, 1, 0], neuron=[4, 8], precision="float64", seed=GLOBAL_SEED
    )
    attention = DescrptDPA1(
        3.0,
        0.5,
        [1, 1, 0],
        3,
        neuron=[4, 8],
        axis_neuron=2,
        attn=4,
        attn_layer=1,
        precision="float64",
        seed=GLOBAL_SEED,
    )
    hybrid = DescrptHybrid(list=[angular, radial, attention]).to(env.DEVICE)
    # The translation distinguishes FP32 endpoint rounding from rounding
    # the displacement. Only the first center is used for the comparison.
    coord = torch.zeros((1, 7, 3), dtype=torch.float64, device=env.DEVICE)
    coord[..., 0] = coord.new_tensor([0, 0.3, 0.62, 0.87, 1.12, 1.32, 1.67]) + 10000
    atype = torch.tensor([[0, 1, 0, 0, 0, 2, 2]], device=env.DEVICE)
    graph = build_bounded_graph(
        coord,
        atype,
        None,
        hybrid.get_rcut(),
        hybrid.get_nsel(),
        edge_dtype=PRECISION_DICT.get(hybrid.ranked_edge_precision()),
        pair_excl=PairExclusions(3, [(0, 1)]),
    )
    features = hybrid.call_graph(graph, atype.flatten())

    # Atom 1 is excluded after the five-neighbor cap. SE-A still sees
    # atom 5 beyond its mixed prefix, and DPA1 sees atoms 2 and 3.
    reference = DPDescrptHybrid.deserialize(hybrid.serialize())
    invariant, rotation, *_ = reference.call(
        coord.cpu().numpy(), atype.cpu().numpy(), np.array([[[2, 3, 4, 5, -1]]])
    )
    assert features.rot_mat.shape[1] == hybrid.get_rotation_dim() == 16
    np.testing.assert_allclose(
        features.invariant[0].detach().cpu().numpy(), invariant[0, 0], atol=1e-6
    )
    np.testing.assert_allclose(
        features.rot_mat[0].detach().cpu().numpy(), rotation[0, 0], atol=1e-6
    )


def _unimol_child() -> dict:
    return {
        "type": "unimol",
        "encoder_layers": 1,
        "encoder_embed_dim": 8,
        "encoder_ffn_embed_dim": 8,
        "encoder_attention_heads": 2,
        "max_atoms": 4,
        "single_precision_basis": False,
        "precision": "float64",
        "seed": 17,
    }


def test_hybrid_molecular_full_neighbors() -> None:
    """A full neighbor search cannot use the nominal molecular cutoff."""
    full = {"type": "dpa4c", "rcut": 4.0, "channels": 8, "seed": GLOBAL_SEED}
    with pytest.raises(ValueError, match=r"complete molecular frames.*full neighbor"):
        get_model(
            {
                "type_map": ["C", "N"],
                "descriptor": {"type": "hybrid", "list": [_unimol_child(), full]},
                "fitting_net": {"neuron": [4], "seed": GLOBAL_SEED},
            }
        )


@pytest.mark.parametrize(
    ("child", "exclude"),
    [("unimol", True), ("se_e2_a", False), ("se_e2_a", True), ("dpa1", False)],
)
def test_hybrid_molecular_graph(child: str, exclude: bool) -> None:
    """Molecular attention and local edges differentiate the same physical atoms."""
    molecule = _unimol_child()
    if child == "unimol":
        other = molecule | {"seed": 18}
    elif child == "se_e2_a":
        other = se_e2_a_child() | {"sel": [1, 1]}
    else:
        other = se_e2_a_child() | {
            "type": "dpa1",
            "sel": 4,
            "attn": 4,
            "attn_layer": 2,
            "set_davg_zero": False,
        }
    model = get_model(
        {
            "type_map": ["C", "N"],
            "descriptor": {"type": "hybrid", "list": [molecule, other]},
            "pair_exclude_types": [[0, 1]] if exclude else [],
            "fitting_net": {"neuron": [4], "precision": "float64", "seed": 4},
        }
    ).eval()
    coord = torch.tensor(
        [
            [[0.2, 0, 0.1], [-1.1, 0.1, 0], [0.9, 0, 0], [0.2, -1.8, 0.6]],
            [[-0.2, 1.7, 0.5], [-0.8, 0.9, -1], [0, 0, 0], [1, 0.2, 1.3]],
        ],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.tensor([[0, 1, 1, 0], [0, 1, -1, 0]], device=env.DEVICE)
    if child == "dpa1":
        # A virtual first atom distinguishes padding from the first real type.
        # A nonzero mean makes vacant environment slots contribute.
        atype[0, 0] = -1
        mean, _ = model.get_descriptor().descrpt_list[1].get_stat_mean_and_stddev()
        mean[..., 0].fill_(0.25)
    result = forward_graph(model, coord, atype, do_atomic_virial=True)
    reference = DPEnergyModel.deserialize(model.serialize())
    expected = reference(coord.cpu().numpy(), atype.cpu().numpy())
    torch.testing.assert_close(
        result["atom_energy"],
        torch.as_tensor(expected["atom_energy"], device=env.DEVICE),
    )
    torch.testing.assert_close(result["atom_virial"].sum(1), result["virial"])

    # The nitrogen has no local neighbors when C-N pairs are excluded.
    # Its molecular contribution still changes with its position.
    valid = atype[1] >= 0
    xyz, types = coord[1:, valid], atype[1:, valid]
    eps = 1e-5
    delta = torch.zeros_like(xyz)
    delta[0, 1, 2] = eps
    plus = forward_graph(model, xyz + delta, types)["energy"]
    minus = forward_graph(model, xyz - delta, types)["energy"]
    force = ((minus - plus) / (2 * eps)).squeeze()
    torch.testing.assert_close(result["force"][1, 1, 2], force, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    ("mode", "smooth", "layers"),
    [("concat", True, 0), ("concat", True, 2), ("strip", False, 0), ("strip", True, 0)],
)
def test_hybrid_child_cutoff_matches_isolated_dpa1(
    mode: str, smooth: bool, layers: int
) -> None:
    """Neighbors beyond a shorter child cutoff become vacant padding slots."""
    child = DPDescrptDPA1(
        3.0,
        1.0,
        2,
        2,
        neuron=[4, 8],
        axis_neuron=2,
        attn=4,
        attn_layer=layers,
        tebd_input_mode=mode,
        smooth_type_embedding=smooth,
        precision="float64",
        seed=24,
    )
    child.select_ranked_neighbors()
    mean, stddev = child.get_stat_mean_and_stddev()
    mean[..., 0] = 0.25
    child.set_stat_mean_and_stddev(mean, stddev)
    hybrid = DPDescrptHybrid(
        list=[
            child,
            DPDescrptSeR(5.0, 2.0, [1, 1], neuron=[4, 8], precision="float64", seed=68),
        ]
    )

    def evaluate(
        descriptor: DPDescrptDPA1 | DPDescrptHybrid, dist: float
    ) -> np.ndarray:
        coord = np.array([[[0.0, 0.0, 0.0], [dist, 0.0, 0.0]]])
        atype = np.array([[0, 1]], dtype=np.int64)
        graph = build_bounded_graph(
            coord,
            atype,
            None,
            descriptor.get_rcut(),
            descriptor.get_nsel(),
            edge_dtype=coord.dtype,
        )
        graph_out = descriptor.call_graph(graph, atype.ravel()).invariant[
            0, : child.get_dim_out()
        ]
        nlist = (
            np.array([[[1, -1], [0, -1]]])
            if dist <= descriptor.get_rcut()
            else np.full((1, 2, 2), -1)
        )
        explicit_out = descriptor.call(coord, atype, nlist)[0][
            0, 0, : child.get_dim_out()
        ]
        np.testing.assert_allclose(
            graph_out, explicit_out, atol=2e-14, rtol=0, equal_nan=False
        )
        return graph_out

    for dist in (2.0, 4.0, 3.0 - 1e-6, 3.0 + 1e-6):
        np.testing.assert_allclose(
            evaluate(hybrid, dist),
            evaluate(child, dist),
            atol=2e-14,
            rtol=0,
            equal_nan=False,
        )
    # Crossing the wider sibling's cutoff cannot affect the shorter child.
    np.testing.assert_allclose(
        evaluate(hybrid, 5.0 - 1e-6),
        evaluate(hybrid, 5.0 + 1e-6),
        atol=2e-14,
        rtol=0,
        equal_nan=False,
    )
    if mode == "strip" and smooth:
        np.testing.assert_allclose(
            evaluate(hybrid, 3.0 - 1e-6),
            evaluate(hybrid, 3.0 + 1e-6),
            atol=1e-12,
            rtol=0,
            equal_nan=False,
        )


def test_hybrid_slot_policy_round_trip() -> None:
    """A type-bearing slot beyond a child cutoff differs from a vacant slot."""
    child = DescrptDPA1(
        3.0,
        1.0,
        1,
        2,
        neuron=[4],
        axis_neuron=2,
        attn_layer=0,
        precision="float32",
        seed=24,
    )
    child.se_atten.mean[..., 0].fill_(0.25)
    wider = DescrptSeR(5.0, 2.0, [1, 1], neuron=[4], precision="float64", seed=68)
    model = DescrptHybrid(list=[child, wider]).to(env.DEVICE)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]],
        dtype=env.GLOBAL_PT_FLOAT_PRECISION,
        device=env.DEVICE,
    )
    atype = torch.tensor([[0, 1]], device=env.DEVICE)
    graph = build_bounded_graph(
        coord,
        atype,
        None,
        model.get_rcut(),
        model.get_nsel(),
        edge_dtype=PRECISION_DICT.get(model.ranked_edge_precision()),
    )
    occupied = atype.new_tensor([[[1], [0]]])
    retained = child(coord, atype, occupied)[0]
    vacant = child(coord, atype, torch.full_like(occupied, -1))[0]
    assert not torch.allclose(retained, vacant)

    record = model.serialize()
    for data, expected in (({**record, "@version": 1}, retained), (record, vacant)):
        model.load_state_dict(DescrptHybrid.deserialize(data).state_dict())
        # Updating only the parameters preserves the loaded slot layout.
        model.load_state_dict(dict(model.named_parameters()), strict=False)
        actual = model.call_graph(graph, atype.flatten()).invariant
        torch.testing.assert_close(actual[:, : child.get_dim_out()], expected[0])

    reference = DPDescrptHybrid.deserialize(record)
    dense = reference.call(
        coord.cpu().numpy(), atype.cpu().numpy(), np.array([[[1, -1], [0, -1]]])
    )[0][0]
    np.testing.assert_allclose(
        actual.detach().cpu().numpy(), dense, rtol=1e-7, atol=1e-6, equal_nan=False
    )


def test_hybrid_child_cutoff_exclusions_and_three_body() -> None:
    """Child cutoffs apply uniformly across SE-A, SE-T-Tebd and holes."""
    # Species-specific SE-A with exclusions treats beyond-cutoff atoms as vacant.
    sea = DPDescrptSeA(
        3.0,
        1.0,
        [2, 2],
        neuron=[4, 8],
        axis_neuron=2,
        exclude_types=[[0, 0]],
        precision="float64",
        seed=14,
    )
    mean, stddev = sea.get_stat_mean_and_stddev()
    mean[..., 0] = 0.3
    sea.set_stat_mean_and_stddev(mean, stddev)
    three_body = DPDescrptSeTTebd(
        3.0,
        1.0,
        3,
        2,
        neuron=[4, 8],
        tebd_input_mode="concat",
        precision="float64",
        seed=15,
    )
    t_mean, t_std = three_body.get_stat_mean_and_stddev()
    t_mean[..., 1:] = 0.25
    three_body.set_stat_mean_and_stddev(t_mean, t_std)
    wider = DPDescrptSeR(5.0, 2.0, [3, 2], neuron=[4, 8], precision="float64", seed=16)
    hybrid = DPDescrptHybrid(list=[sea, three_body, wider])

    coord = np.array(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]]
    )
    # The first atom supplies the vacant-slot type and is excluded from
    # the two type-zero endpoints separated by more than the child cutoff.
    coord = coord[:, [1, 0, 2, 3]]
    atype = np.array([[1, 0, 0, 0]], dtype=np.int64)
    excl = PairExclusions(2, [(0, 1)])
    graph_h = build_bounded_graph(
        coord,
        atype,
        None,
        hybrid.get_rcut(),
        hybrid.get_nsel(),
        edge_dtype=coord.dtype,
        pair_excl=excl,
        preserve_holes=True,
    )
    nlist_h = build_neighbor_list(
        coord,
        atype,
        4,
        hybrid.get_rcut(),
        hybrid.get_sel(),
        distinguish_types=not hybrid.mixed_types(),
        pair_excl=excl,
    )
    inv_graph = hybrid.call_graph(graph_h, atype.ravel()).invariant
    inv_explicit = hybrid.call(coord, atype, nlist_h)[0][0]
    np.testing.assert_allclose(
        inv_graph, inv_explicit, atol=2e-14, rtol=0, equal_nan=False
    )

    offset = 0
    for child in (sea, three_body):
        width = child.get_dim_out()
        graph_c = build_bounded_graph(
            coord,
            atype,
            None,
            child.get_rcut(),
            child.get_nsel(),
            edge_dtype=coord.dtype,
            pair_excl=excl,
            preserve_holes=True,
        )
        expected = child.call_graph(graph_c, atype.ravel()).invariant
        np.testing.assert_allclose(
            inv_graph[:, offset : offset + width],
            expected,
            atol=2e-14,
            rtol=0,
            equal_nan=False,
        )
        offset += width


def test_hybrid_input_stats_uses_parent_budget_and_cache_key(tmp_path) -> None:
    """Species-specific hybrid children calibrate on the parent row budget."""
    from deepmd.dpmodel.neighbor.env_mat import (
        EnvMat,
    )
    from deepmd.dpmodel.stats.env_mat import (
        ParentNeighborhood,
        compute_group_env_stats,
    )
    from deepmd.files.paths import (
        DPPath,
    )

    rcut, rcut_smth = 4.0, 0.5
    coord = np.array(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 0.0, 0.0]]]
    )
    atype = np.array([[0, 0, 0, 1]], dtype=np.int64)
    sample = {"coord": coord, "atype": atype}

    cache = DPPath(str(tmp_path), "a")
    standalone = DPDescrptSeA(rcut, rcut_smth, [1, 1], precision="float64", seed=1)
    standalone.compute_input_stats([sample], cache)

    first = DPDescrptSeA(rcut, rcut_smth, [1, 1], precision="float64", seed=1)
    second = DPDescrptSeA(rcut, rcut_smth, [2, 1], precision="float64", seed=2)
    hybrid = DPDescrptHybrid(list=[first, second])
    hybrid.compute_input_stats([sample], cache)

    # Atom 0 sees A at 1.0, A at 1.5, B at 2.0. Standalone [1, 1] truncates to
    # two neighbors (A, A) and misses B; the hybrid parent budget [2, 1] retains
    # B for the first child's species-1 slot.
    nlist = np.array([[[1, 3], [2, 3], [1, 3], [2, -1]]], dtype=np.int64)
    env, _, _ = EnvMat(rcut, rcut_smth).call(coord, atype, nlist)
    radial_0 = env[atype == 0][..., 0]
    angular_0 = env[atype == 0][..., 1:]
    np.testing.assert_allclose(
        [first.stats["r_0"].sum, first.stats["r_0"].squared_sum],
        [radial_0.sum(), np.square(radial_0).sum()],
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        [first.stats["a_0"].sum, first.stats["a_0"].squared_sum],
        [angular_0.sum(), np.square(angular_0).sum()],
        rtol=1e-14,
        atol=1e-14,
    )
    assert not np.allclose(
        first.get_stat_mean_and_stddev()[0][0, :, 0],
        standalone.get_stat_mean_and_stddev()[0][0, :, 0],
    )

    reloaded = DPDescrptHybrid(
        list=[
            DPDescrptSeA(rcut, rcut_smth, [1, 1], precision="float64", seed=1),
            DPDescrptSeA(rcut, rcut_smth, [2, 1], precision="float64", seed=2),
        ]
    )
    reloaded.compute_input_stats([], DPPath(str(tmp_path), "r"))
    np.testing.assert_array_equal(
        reloaded.descrpt_list[0].get_stat_mean_and_stddev()[0],
        first.get_stat_mean_and_stddev()[0],
    )

    # The root inherits the sample's exclusions. An additional exclusion in
    # a child view changes its statistics even at the same parent capacity.
    selection = ParentNeighborhood(rcut, 3).child_view(
        2, prefix=False, pair_exclude_types=[(0, 1)]
    )
    compute_group_env_stats([(first, selection)], [sample], cache)
    assert first.stats["r_1"].sum == 0.0
