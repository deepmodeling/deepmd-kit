# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare the DPA1 block on dense and graph forms of the same neighbor list."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.neighbor.local.dense import (
    from_dense_quartet,
)
from deepmd.execution.search.dense import (
    extend_input_and_build_neighbor_list,
)
from deepmd.tensors.device import (
    default_device,
)


@pytest.mark.parametrize(
    "mode,one_side,sel,lmax,smooth,layers,exclude",
    [
        ("concat", False, 20, 1, True, 0, False),
        ("concat", True, 2, 2, True, 0, False),
        ("concat", True, 20, 3, True, 0, False),
        ("concat", False, 2, 4, True, 0, False),
        ("concat", False, 30, 1, False, 0, True),
        ("concat", True, 30, 1, False, 2, True),
        ("strip", False, 20, 1, False, 0, False),
        ("strip", True, 20, 2, True, 0, False),
        ("strip", False, 20, 3, True, 0, False),
        ("strip", True, 20, 4, False, 0, False),
        ("strip", False, 20, 1, False, 2, False),
        ("strip", True, 20, 1, False, 2, False),
    ],
)
def test_block_graph_matches_dense(
    mode: str,
    one_side: bool,
    sel: int,
    lmax: int,
    smooth: bool,
    layers: int,
    exclude: bool,
) -> None:
    """Compare both type embedding modes with truncated and padded neighborhoods."""
    dd = DescrptDPA1(
        rcut=4.0,
        rcut_smth=0.5,
        sel=[sel],
        ntypes=2,
        attn_layer=layers,
        axis_neuron=2,
        neuron=[6, 12],
        tebd_input_mode=mode,
        type_one_side=one_side,
        smooth_type_embedding=smooth,
        exclude_types=[(0, 1)] if exclude else [],
        lmax=lmax,
        seed=17,
    )
    coord = torch.as_tensor(
        np.random.default_rng(1).normal(size=(1, 4, 3)) * 1.5, device=default_device()
    )
    atype = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64, device=default_device())
    ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
        coord,
        atype,
        dd.get_rcut(),
        dd.get_sel(),
        mixed_types=dd.mixed_types(),
        box=None,
    )
    tebd = dd.type_embedding()
    dense, *_ = dd.se_atten(
        nlist,
        ext_coord,
        ext_atype,
        atype_embd_ext=tebd[ext_atype],
        mapping=None,
        type_embedding=tebd,
    )
    # Exclusions and attention exercise the padded graph, including masked slots.
    graph = from_dense_quartet(
        ext_coord, nlist, mapping, compact=not exclude and layers == 0
    )
    actual, _ = dd.se_atten.call_graph(graph, atype.ravel(), type_embedding=tebd)
    assert actual.shape[0] == atype.numel()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.reshape(dense.shape), dense, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("lmax", [1, 2])
def test_virtual_center_uses_real_type_for_graph_statistics(lmax: int) -> None:
    """Virtual centers bypass the real-only statistics in both layouts."""
    dd = DescrptDPA1(
        rcut=4.0,
        rcut_smth=0.5,
        sel=[20],
        ntypes=2,
        attn_layer=0,
        axis_neuron=2,
        neuron=[6, 12],
        tebd_input_mode="strip",
        type_one_side=True,
        smooth_type_embedding=False,
        lmax=lmax,
        seed=17,
    )
    dd.se_atten.stddev[1, :, 0] = 2.0
    dd.se_atten.mean[0, :, :] = 0.25
    dd.se_atten.mean[1, :, :] = -0.5
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
    )
    nlist = torch.tensor(
        [[[1, -1], [0, -1]]], dtype=torch.int64, device=default_device()
    )
    mapping = torch.tensor([[0, 1]], dtype=torch.int64, device=default_device())
    graph = from_dense_quartet(coord, nlist, mapping, compact=False)
    type_embedding = dd.type_embedding()

    actual, _ = dd.se_atten.call_graph(
        graph,
        torch.tensor([-1, 1], dtype=torch.int64, device=default_device()),
        type_embedding=type_embedding,
    )
    expected, _ = dd.se_atten.call_graph(
        graph,
        torch.tensor([0, 1], dtype=torch.int64, device=default_device()),
        type_embedding=type_embedding,
    )

    self_value = actual[0]
    assert torch.isfinite(self_value).all()
    torch.testing.assert_close(self_value, expected[0], atol=0, rtol=1e-7)

    # A negative sentinel outside the valid Python index range exposes any
    # direct gather from real-only statistics, even for an empty central row.
    empty = torch.full(
        (1, 2, dd.get_nsel()), -1, dtype=torch.int64, device=default_device()
    )
    dense = dd(coord, nlist.new_tensor([[-3, 1]]), empty)
    assert not torch.count_nonzero(dense[0][0, 0])
