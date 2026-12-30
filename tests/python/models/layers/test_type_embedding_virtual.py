# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for virtual types in dpmodel embedding gathers."""

from collections.abc import (
    Callable,
)

import array_api_strict
import numpy as np
import pytest

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.dpa2 import (
    DescrptDPA2,
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3 import (
    DescrptDPA3,
    RepFlowArgs,
)
from deepmd.dpmodel.descriptor.se_t_tebd import (
    DescrptSeTTebd,
)
from deepmd.dpmodel.descriptor.type_tables import (
    SeZMTypeEmbedding,
)
from deepmd.dpmodel.nn.type_embed import (
    take_type_embedding,
)

from ...support.strict_arrays import (
    convert_array_api_strict_value,
    strict_array_api,
)


@pytest.mark.parametrize("namespace_name", ["numpy", "torch", "strict"])
def test_padded_type_embedding_maps_virtual_type(namespace_name: str) -> None:
    """A negative type always selects padding, even when -2 would wrap to a real row."""
    table = np.array([[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]])
    atype = np.array([0, -1, 1, -2], dtype=np.int64)
    expected = [[1.0, 2.0], [0.0, 0.0], [3.0, 4.0], [0.0, 0.0]]
    embedding = SeZMTypeEmbedding(ntypes=2, embed_dim=2, padding=True, seed=1)
    embedding.adam_type_embedding = table
    if namespace_name == "torch":
        torch = pytest.importorskip("torch")
        table = torch.from_numpy(table)
        atype = torch.from_numpy(atype)
    elif namespace_name == "strict":
        table = array_api_strict.asarray(table)
        atype = array_api_strict.asarray(atype.reshape(2, 2))
        expected = np.reshape(expected, (2, 2, 2))
        embedding = convert_array_api_strict_value(embedding)
    actual = take_type_embedding(table, atype)
    np.testing.assert_array_equal(to_numpy_array(actual), expected)
    np.testing.assert_array_equal(to_numpy_array(embedding(atype)), expected)


def _neighbors(width: int) -> tuple[np.ndarray, np.ndarray]:
    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    slots = np.full((1, 2, width), -1, dtype=np.int64)
    slots[0, :, :2] = [[1, 2], [0, 2]]
    return coord, slots


def _check_padding(
    descriptor: DescrptDPA1 | DescrptSeTTebd | DescrptDPA2,
    width: int,
    asarray: Callable = np.asarray,
    mapping: np.ndarray | None = None,
) -> None:
    positions, slots = _neighbors(width)
    coord, neighbors = asarray(positions), asarray(slots)
    virtual = asarray(np.array([[0, 1, -2]], dtype=np.int64))
    padding = asarray(np.array([[0, 1, 2]], dtype=np.int64))
    actual = descriptor(coord, virtual, neighbors, mapping=mapping)
    expected = descriptor(coord, padding, neighbors, mapping=mapping)
    for value, reference in zip(actual, expected, strict=True):
        assert (value is None) == (reference is None)
        if reference is not None:
            np.testing.assert_allclose(to_numpy_array(value), to_numpy_array(reference))


@pytest.mark.parametrize(
    ("tebd_input_mode", "type_one_side"),
    [("concat", True), ("strip", True), ("strip", False)],
)
def test_dpa1_strict_virtual_type_matches_explicit_padding(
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
    )
    with strict_array_api():
        _check_padding(
            convert_array_api_strict_value(descriptor), 4, array_api_strict.asarray
        )


def test_se_t_tebd_strip_strict_virtual_type_matches_explicit_padding() -> None:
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
    with strict_array_api():
        _check_padding(
            convert_array_api_strict_value(descriptor), 2, array_api_strict.asarray
        )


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
    with strict_array_api():
        inputs = [
            array_api_strict.asarray(value)
            for value in (
                positions,
                np.array([[0, 1, 0]]),
                slots,
                np.array([[0, 1, 0]]),
            )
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
            outputs.append(convert_array_api_strict_value(descriptor)(*inputs))
        for direct, mapped in zip(*outputs, strict=True):
            if direct is None:
                assert mapped is None
            else:
                np.testing.assert_allclose(
                    to_numpy_array(direct), to_numpy_array(mapped)
                )
