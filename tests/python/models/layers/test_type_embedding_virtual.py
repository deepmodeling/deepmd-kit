# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for virtual types in dpmodel embedding gathers."""

from collections.abc import (
    Callable,
)

import array_api_strict
import numpy as np
import pytest
import torch

from deepmd.device import (
    to_torch_tensor,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3 import (
    RepFlowArgs,
)
from deepmd.dpmodel.nn.type_embed import (
    take_type_embedding,
)
from deepmd.execution.descriptors import (
    DescrptDPA1,
    DescrptDPA2,
    DescrptDPA3,
    DescrptSeTTebd,
)
from deepmd.execution.descriptors.type_tables import (
    SeZMTypeEmbedding,
)


@pytest.mark.parametrize(
    "asarray",
    [np.asarray, torch.from_numpy, array_api_strict.asarray],
    ids=["numpy", "torch", "strict"],
)
def test_padded_type_embedding_maps_virtual_type(asarray: Callable) -> None:
    """Negative types always gather padding, including values below -1."""
    table = np.array([[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]])
    indices = np.array([[0, -1], [1, -2]], dtype=np.int64)
    expected = table[[[0, 2], [1, 2]]]
    with array_api_strict.ArrayAPIStrictFlags(api_version="2024.12"):
        actual = take_type_embedding(asarray(table), asarray(indices))
    np.testing.assert_array_equal(to_numpy_array(actual), expected)


def test_embedding_gradient_uses_padding_for_virtual_types() -> None:
    embedding = SeZMTypeEmbedding(ntypes=2, embed_dim=2, padding=True, seed=1)
    table = embedding.adam_type_embedding
    indices = torch.tensor([0, -1, 1, -2], device=table.device)
    output = embedding(indices)
    torch.testing.assert_close(output, table[[0, 2, 1, 2]])
    (grad,) = torch.autograd.grad(output.sum(), table)
    torch.testing.assert_close(grad, table.new_tensor([[1, 1], [1, 1], [2, 2]]))


def _neighbors(width: int) -> tuple[np.ndarray, np.ndarray]:
    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    slots = np.full((1, 2, width), -1, dtype=np.int64)
    slots[0, :, :2] = [[1, 2], [0, 2]]
    return coord, slots


def _check_padding(
    descriptor: DescrptDPA1 | DescrptSeTTebd | DescrptDPA2,
    width: int,
    mapping: np.ndarray | None = None,
) -> None:
    positions, slots = _neighbors(width)
    coord, neighbors = to_torch_tensor(positions), to_torch_tensor(slots)
    mapping = to_torch_tensor(mapping)
    virtual = to_torch_tensor(np.array([[0, 1, -2]], dtype=np.int64))
    padding = to_torch_tensor(np.array([[0, 1, 2]], dtype=np.int64))
    actual = descriptor(coord, virtual, neighbors, mapping=mapping)
    expected = descriptor(coord, padding, neighbors, mapping=mapping)
    for value, reference in zip(actual, expected, strict=True):
        assert (value is None) == (reference is None)
        if reference is not None:
            torch.testing.assert_close(value, reference)


@pytest.mark.parametrize(
    ("tebd_input_mode", "type_one_side"),
    [("concat", True), ("strip", True), ("strip", False)],
)
def test_dpa1_virtual_type_matches_explicit_padding(
    tebd_input_mode: str, type_one_side: bool
) -> None:
    """Direct descriptor calls remap virtual types before all gather modes."""
    descriptor = DescrptDPA1(
        rcut=4.0,
        rcut_smth=0.5,
        sel=[2, 2],
        ntypes=2,
        attn_layer=0,
        axis_neuron=2,
        neuron=[6, 12],
        tebd_input_mode=tebd_input_mode,
        type_one_side=type_one_side,
        seed=13,
    )
    _check_padding(descriptor, width=4)


def test_se_t_tebd_strip_virtual_type_matches_explicit_padding() -> None:
    """Strip-mode pair indices remap virtual neighbors to the padding type."""
    descriptor = DescrptSeTTebd(
        rcut=4.0,
        rcut_smth=0.5,
        sel=2,
        ntypes=2,
        neuron=[4, 8],
        tebd_dim=2,
        tebd_input_mode="strip",
        concat_output_tebd=False,
        seed=7,
    )
    _check_padding(descriptor, width=2)


def test_dpa2_virtual_neighbor_matches_explicit_padding() -> None:
    """DPA2 gathers the padding embedding for a virtual extended atom."""
    descriptor = DescrptDPA2(
        ntypes=2,
        repinit=RepinitArgs(
            rcut=4.0,
            rcut_smth=0.5,
            nsel=4,
            neuron=[4, 8],
            axis_neuron=2,
            tebd_dim=2,
            tebd_input_mode="strip",
        ),
        repformer=RepformerArgs(
            rcut=3.0,
            rcut_smth=0.5,
            nsel=2,
            nlayers=1,
            g1_dim=8,
            g2_dim=4,
            axis_neuron=2,
            attn1_hidden=8,
            attn1_nhead=2,
            attn2_hidden=4,
            attn2_nhead=2,
        ),
        concat_output_tebd=False,
        seed=11,
    )
    _check_padding(descriptor, width=4, mapping=np.array([[0, 1, 0]], dtype=np.int64))


def test_dpa3_mapped_images_use_their_local_owner() -> None:
    """Looking up an image by its owner or by its element yields the same features."""
    positions, slots = _neighbors(4)
    inputs = [
        to_torch_tensor(value)
        for value in (positions, np.array([[0, 1, 0]]), slots, np.array([[0, 1, 0]]))
    ]
    outputs = []
    for local in (False, True):
        descriptor = DescrptDPA3(
            ntypes=2,
            repflow=RepFlowArgs(
                n_dim=8,
                e_dim=4,
                a_dim=4,
                nlayers=1,
                e_rcut=4.0,
                e_rcut_smth=0.5,
                e_sel=4,
                a_rcut=4.0,
                a_rcut_smth=0.5,
                a_sel=3,
                axis_neuron=2,
                update_angle=False,
            ),
            use_loc_mapping=local,
            seed=17,
        )
        outputs.append(descriptor(*inputs))
    torch.testing.assert_close(*outputs)
