# SPDX-License-Identifier: LGPL-3.0-or-later

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.attention import (
    build_dpa1_moment_basis,
)
from deepmd.execution.descriptors import (
    DescrptSeAttenV2,
)
from deepmd.execution.descriptors.dpa1 import (
    DescrptDPA1,
)
from deepmd.execution.runtime import (
    env,
)

from .....cases.seed import (
    GLOBAL_SEED,
)
from ..descriptor_cases import (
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


@pytest.mark.parametrize(
    ("cls", "trainable"),
    [(DescrptDPA1, True), (DescrptDPA1, False), (DescrptSeAttenV2, False)],
)
def test_degree_gain_preserves_trainable_after_deserialization(
    cls: type, trainable: bool
) -> None:
    descriptor = cls(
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
    with torch.no_grad():
        descriptor.se_atten.adam_degree_gain_raw.add_(0.375)
    restored = cls.deserialize(descriptor.serialize())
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
        (True, True, True, "strip", False),
        (False, True, False, "strip", True),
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


@pytest.mark.parametrize(("resnet_dt", "prec"), [(True, "float64"), (False, "float32")])
def test_exportable(resnet_dt: bool, prec: str) -> None:
    descriptor = DescrptDPA1(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        attn_layer=2,
        precision=prec,
        resnet_dt=resnet_dt,
        exclude_types=[(0, 1)],
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    check_export(descriptor, prec)


def test_half_precision_angular_basis() -> None:
    """A short bond contributes higher moments while zero and padded rows do not."""
    for dtype in (torch.float64, torch.float16):
        diff = torch.tensor(
            [[1e-4, 0, 0], [0, 0, 0], [1e-4, 0, 0]],
            device=env.DEVICE,
            dtype=dtype,
            requires_grad=True,
        )
        rows = diff.new_ones((3, 4))
        basis = build_dpa1_moment_basis(
            rows,
            diff,
            rows[:, :1],
            rows[:, :1] * 1e4,
            torch.tensor([True, True, False], device=env.DEVICE),
            2,
            1e-5,
        )[:, 4:]
        (gradient,) = torch.autograd.grad(basis.square().sum(), diff)
        if dtype == torch.float64:
            reference = basis, gradient
            assert basis[0].count_nonzero() and not basis[1:].count_nonzero()
        else:
            torch.testing.assert_close(
                (basis.double(), gradient.double()), reference, rtol=2e-3, atol=0.0
            )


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
    descriptor.select_ranked_neighbors()
    descriptor.enable_compression(0.5)
    assert not descriptor.uses_full_neighbors()
    result = descriptor.call_graph(*sample_graph(descriptor, "float16"))
    assert torch.isfinite(result.invariant).all()


@pytest.mark.parametrize(
    "cls,prec", [(DescrptDPA1, "float64"), (DescrptSeAttenV2, "float32")]
)
def test_compressed_forward(cls: type, prec: str) -> None:
    options = {"tebd_input_mode": "strip"} if cls is DescrptDPA1 else {}
    descriptor = cls(
        RCUT,
        RCUT_SMTH,
        [NSEL],
        NTYPES,
        precision=prec,
        attn_layer=0,
        seed=GLOBAL_SEED,
        **options,
    ).to(env.DEVICE)
    check_attention_compression(descriptor, prec)


@pytest.mark.parametrize("cls", [DescrptDPA1, DescrptSeAttenV2])
def test_gradient_export(cls: type) -> None:
    descriptor = cls(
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
        (2, "strip", False, []),
    ],
)
def test_gradient_trace(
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
