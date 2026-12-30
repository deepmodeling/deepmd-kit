# SPDX-License-Identifier: LGPL-3.0-or-later

import numpy as np
import pytest
import torch

from deepmd.pt_expt.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...seed import (
    GLOBAL_SEED,
)
from .descriptor_cases import (
    NSEL,
    NTYPES,
    RCUT,
    RCUT_SMTH,
    check_attention_compression,
    check_consistency,
    check_export,
    check_gradient_trace,
    check_gradients,
    sample_graph,
    set_statistics,
)


def test_strip_virtual_neighbor_matches_unpadded_graph() -> None:
    """A padded center contributes neither a neighbor nor a statistics row."""
    descriptor = DescrptDPA1(
        rcut=4.0,
        rcut_smth=0.5,
        sel=[2, 2],
        ntypes=2,
        attn_layer=0,
        axis_neuron=2,
        neuron=[6, 12],
        tebd_dim=2,
        tebd_input_mode="strip",
        type_one_side=False,
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    set_statistics(descriptor)
    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.1, 0.0]]])
    atype = np.array([[0, 1, -1]])
    padded = sample_graph(descriptor, "float64", coord=coord, atype=atype)
    compact = sample_graph(
        descriptor, "float64", coord=coord[:, :2], atype=atype[:, :2]
    )
    # The two-sided strip gate addresses the padding row for missing types.
    types = padded[1]
    pair_index = descriptor.se_atten.strip_type_index(
        types[[0, 0, 1, 1]], types[[1, 2, 0, 2]], NTYPES + 1
    )
    torch.testing.assert_close(pair_index, types.new_tensor([1, 2, 3, 5]))
    expected = descriptor.call_graph(*compact)
    actual = descriptor.call_graph(*padded)
    torch.testing.assert_close(actual.invariant[:2], expected.invariant)
    torch.testing.assert_close(actual.rot_mat[:2], expected.rot_mat)

    # In an explicit list, a negative type addresses the reserved padding row.
    points = torch.as_tensor(coord, device=env.DEVICE)
    neighbors = types.new_tensor([[[1, 2, -1, -1], [0, 2, -1, -1]]])
    torch.testing.assert_close(
        descriptor(points, types[None], neighbors),
        descriptor(points, types.new_tensor([[0, 1, NTYPES]]), neighbors),
    )


@pytest.mark.parametrize("trainable", [True, False])
def test_degree_gain_preserves_trainable_after_deserialization(trainable: bool) -> None:
    descriptor = DescrptDPA1(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        lmax=4,
        attn_layer=0,
        precision="float64",
        seed=GLOBAL_SEED,
        trainable=trainable,
    )
    restored = DescrptDPA1.deserialize(descriptor.serialize())
    key = "se_atten.adam_degree_gain_raw"
    assert restored.se_atten.trainable is trainable
    assert all(
        parameter.requires_grad is trainable for parameter in restored.parameters()
    )
    torch.testing.assert_close(
        dict(restored.named_parameters())[key], dict(descriptor.named_parameters())[key]
    )


@pytest.mark.parametrize(
    ("resnet_dt", "smooth", "one_side", "mode", "econf"),
    [
        (False, True, False, "concat", False),
        (True, False, True, "concat", True),
        (True, True, False, "concat", True),
        (False, False, True, "concat", False),
        (True, True, True, "strip", False),
        (False, True, False, "strip", True),
        (True, False, False, "strip", False),
        (False, False, True, "strip", True),
    ],
)
def test_consistency(
    resnet_dt: bool,
    smooth: bool,
    one_side: bool,
    mode: str,
    econf: bool,
) -> None:
    descriptor = DescrptDPA1(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        attn_layer=2,
        precision="float64",
        resnet_dt=resnet_dt,
        smooth_type_embedding=smooth,
        type_one_side=one_side,
        tebd_input_mode=mode,
        use_econf_tebd=econf,
        type_map=["O", "H"] if econf else None,
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    check_consistency(descriptor)


@pytest.mark.parametrize(
    ("resnet_dt", "prec", "excl_types"),
    [
        (False, "float64", []),
        (True, "float64", [(0, 1)]),
        (False, "float32", [(0, 1)]),
        (True, "float32", []),
    ],
)
def test_exportable(
    resnet_dt: bool, prec: str, excl_types: list[tuple[int, int]]
) -> None:
    descriptor = DescrptDPA1(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        attn_layer=2,
        precision=prec,
        resnet_dt=resnet_dt,
        exclude_types=excl_types,
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    check_export(descriptor, prec)


def test_type_compression_with_empty_slots() -> None:
    """Half precision must keep the attention direction finite on empty slots."""
    descriptor = DescrptDPA1(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        neuron=[4, 8],
        axis_neuron=2,
        tebd_input_mode="strip",
        attn=4,
        attn_layer=2,
        precision="float16",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    descriptor.disable_graph_lower()
    descriptor.enable_compression(0.5)
    assert not descriptor.uses_graph_lower()
    result = descriptor.call_graph(*sample_graph(descriptor, "float16"))
    assert torch.isfinite(result.invariant).all()


@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_compressed_forward(prec: str) -> None:
    descriptor = DescrptDPA1(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        precision=prec,
        tebd_input_mode="strip",
        attn_layer=0,
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    check_attention_compression(descriptor, prec)


def test_make_fx() -> None:
    descriptor = DescrptDPA1(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        attn_layer=2,
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    set_statistics(descriptor)
    check_gradients(descriptor)


@pytest.mark.parametrize(
    ("attn_layer", "mode", "smooth", "excl_types"),
    [
        (0, "concat", True, []),
        (0, "strip", True, [(0, 1)]),
        (2, "concat", False, [(0, 1)]),
        (2, "concat", True, []),
        (2, "strip", True, [(0, 1)]),
        (2, "strip", False, []),
    ],
)
def test_make_fx_graph(
    attn_layer: int,
    mode: str,
    smooth: bool,
    excl_types: list[tuple[int, int]],
) -> None:
    descriptor = DescrptDPA1(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        attn_layer=attn_layer,
        tebd_input_mode=mode,
        attn_dotr=True,
        smooth_type_embedding=smooth,
        precision="float64",
        exclude_types=excl_types,
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    assert descriptor.get_numb_attn_layer() == attn_layer
    set_statistics(descriptor)
    for full in (False, True):
        check_gradient_trace(descriptor, full=full)


@pytest.mark.parametrize("shared_level", [0, 1])
def test_share_params(shared_level: int) -> None:
    first = DescrptDPA1(
        RCUT, RCUT_SMTH, [NSEL], NTYPES, attn_layer=2, seed=GLOBAL_SEED
    ).to(env.DEVICE)
    second = DescrptDPA1(
        RCUT, RCUT_SMTH, [NSEL], NTYPES, attn_layer=2, seed=GLOBAL_SEED + 1
    ).to(env.DEVICE)
    set_statistics(first)
    second.share_params(first, shared_level=shared_level)
    assert first.type_embedding is second.type_embedding
    assert (first.se_atten is second.se_atten) == (shared_level == 0)
    with pytest.raises(NotImplementedError):
        second.share_params(first, shared_level=2)


def test_has_message_passing_across_ranks() -> None:
    """DPA1 (se_atten) is single-layer attention; no cross-rank
    feature exchange is needed at multi-rank deployment.
    """
    import copy

    from deepmd.dpmodel.model.model import (
        get_model,
    )

    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_atten",
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "sel": 20,
            "neuron": [2, 4],
            "axis_neuron": 2,
            "attn": 5,
            "attn_layer": 1,
            "type_one_side": True,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "neuron": [4, 4],
            "resnet_dt": True,
            "precision": "float64",
            "seed": 1,
        },
    }
    desc = get_model(copy.deepcopy(config)).atomic_model.descriptor
    assert desc.has_message_passing() is False
    assert desc.has_message_passing_across_ranks() is False
