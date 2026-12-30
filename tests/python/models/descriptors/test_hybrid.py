# SPDX-License-Identifier: LGPL-3.0-or-later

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
from deepmd.execution.graph import (
    forward_graph,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.env import (
    PRECISION_DICT,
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

    from ....cases.models.bounded_descriptors import (
        DPA1_CONFIG,
        DPA2_CONFIG,
    )
    from ....cases.training.multitask import (
        _descriptor_dpa3,
    )

    if child.startswith("dpa3"):
        config = _descriptor_dpa3 | {"use_loc_mapping": child == "dpa3_local"}
    elif child == "dpa2":
        config = DPA2_CONFIG["descriptor"]
    elif child == "dpa1":
        config = DPA1_CONFIG["descriptor"] | {"attn_layer": 1}
    else:
        config = _se_e2_a_child()
    model = get_array_model(
        {
            "type_map": ["O", "H"],
            "descriptor": {"type": "hybrid", "list": [_se_e2_a_child(), config]},
            "fitting_net": {"neuron": [4, 4], "seed": GLOBAL_SEED},
        }
    )
    hybrid = model.atomic_model.descriptor
    for descriptor in (hybrid.descrpt_list[1], hybrid):
        assert descriptor.has_message_passing() is messages
        assert descriptor.has_message_passing_across_ranks() is exchange
