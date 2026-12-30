# SPDX-License-Identifier: LGPL-3.0-or-later

from collections.abc import (
    Callable,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.hybrid import DescrptHybrid as DPDescrptHybrid
from deepmd.dpmodel.model.ener_model import EnergyModel as DPEnergyModel
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    build_bounded_graph,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt_expt.descriptor.hybrid import (
    DescrptHybrid,
)
from deepmd.pt_expt.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.pt_expt.descriptor.se_r import (
    DescrptSeR,
)
from deepmd.pt_expt.execution.graph import (
    forward_graph,
)
from deepmd.pt_expt.model import (
    get_model,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.env import (
    PRECISION_DICT,
)

from ...seed import (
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


def _descriptor(precision: str, seed: int = GLOBAL_SEED) -> DescrptHybrid:
    return DescrptHybrid(
        list=[
            DescrptSeA(RCUT, RCUT_SMTH, SEL, precision=precision, seed=seed),
            DescrptSeR(RCUT, RCUT_SMTH, SEL, precision=precision, seed=seed),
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


def test_share_params() -> None:
    first = _descriptor("float64")
    second = _descriptor("float64", GLOBAL_SEED + 1)
    set_statistics(first)
    second.share_params(first, shared_level=0)
    for original, shared in zip(first.descrpt_list, second.descrpt_list, strict=True):
        for name, module in original.named_children():
            assert getattr(shared, name) is module
        for name, buffer in original.named_buffers(recurse=False):
            assert getattr(shared, name) is buffer
    with pytest.raises(NotImplementedError):
        second.share_params(first, shared_level=1)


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
        2,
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
        pair_excl=PairExcludeMask(3, [(0, 1)]),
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


def _se_e2_a_child() -> dict:
    return {
        "type": "se_e2_a",
        "rcut": 6.0,
        "rcut_smth": 0.5,
        "sel": [20, 20],
        "neuron": [2, 4],
        "axis_neuron": 2,
        "type_one_side": True,
        "precision": "float64",
        "seed": 1,
    }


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
        other = _se_e2_a_child() | {"sel": [1, 1]}
    else:
        other = _se_e2_a_child() | {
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
        # Vacant slots read column zero, whose safe type differs from
        # the first real atom in the packed molecule.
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


def _dpa3_child(use_loc_mapping: bool) -> dict:
    return {
        "type": "dpa3",
        "repflow": {
            "n_dim": 8,
            "e_dim": 6,
            "a_dim": 4,
            "nlayers": 1,
            "e_rcut": 4.0,
            "e_rcut_smth": 0.5,
            "e_sel": 8,
            "a_rcut": 3.5,
            "a_rcut_smth": 0.5,
            "a_sel": 4,
            "axis_neuron": 4,
            "update_angle": False,
        },
        "use_loc_mapping": use_loc_mapping,
    }


@pytest.mark.parametrize(
    "child_factory,expected_hmp,expected_hmp_ar",
    [
        (_se_e2_a_child, False, False),
        (lambda: _dpa3_child(use_loc_mapping=True), True, False),
        (lambda: _dpa3_child(use_loc_mapping=False), True, True),
    ],
    ids=["se_e2_a-only", "dpa3-ulm-true", "dpa3-ulm-false"],
)
def test_has_message_passing_across_ranks(
    child_factory: Callable[[], dict], expected_hmp: bool, expected_hmp_ar: bool
) -> None:
    """The hybrid sends messages across ranks if any child requires them."""
    import copy

    from deepmd.dpmodel.model.model import (
        get_model,
    )

    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "hybrid",
            "list": [child_factory()],
        },
        "fitting_net": {"neuron": [4, 4], "seed": 1},
    }
    desc = get_model(copy.deepcopy(config)).atomic_model.descriptor
    assert desc.has_message_passing() is expected_hmp
    assert desc.has_message_passing_across_ranks() is expected_hmp_ar
