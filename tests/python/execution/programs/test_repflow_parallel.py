# SPDX-License-Identifier: LGPL-3.0-or-later
"""Owned-node features and halo gradients for RepFlow and Repformer."""

from dataclasses import (
    replace,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3 import (
    RepFlowArgs,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    NeighborSelection,
)
from deepmd.execution.descriptors.dpa2 import (
    DescrptDPA2,
)
from deepmd.execution.descriptors.dpa3 import (
    DescrptDPA3,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from ....cases.data.exchange import (
    _self_comm_dict,
)
from ....cases.seed import (
    GLOBAL_SEED,
)


def _descriptor(name: str) -> DescrptDPA2 | DescrptDPA3:
    if name == "repformer":
        return DescrptDPA2(
            2,
            repinit=RepinitArgs(rcut=2.2, rcut_smth=0.4, nsel=4),
            repformer=RepformerArgs(
                rcut=1.8,
                rcut_smth=0.4,
                nsel=3,
                nlayers=2,
                g1_dim=12,
                g2_dim=8,
                attn1_hidden=12,
                attn1_nhead=2,
                attn2_hidden=8,
                attn2_nhead=2,
                use_sqrt_nnei=False,
                g1_out_conv=False,
                g1_out_mlp=False,
            ),
            smooth=True,
            add_tebd_to_repinit_out=False,
            precision="float64",
            seed=GLOBAL_SEED,
        )
    return DescrptDPA3(
        2,
        repflow=RepFlowArgs(
            n_dim=8,
            e_dim=6,
            a_dim=4,
            nlayers=2,
            e_rcut=2.2,
            e_rcut_smth=0.4,
            e_sel=4,
            a_rcut=1.8,
            a_rcut_smth=0.4,
            a_sel=3,
            update_angle=False,
            smooth_edge_update=True,
        ),
        use_loc_mapping=name == "repflow-local",
        precision="float64",
        seed=GLOBAL_SEED,
    )


@pytest.mark.parametrize("name", ["repformer", "repflow", "repflow-local"])
@pytest.mark.parametrize("exchange", ["owner", "border"])
def test_halo_exchange(name: str, exchange: str) -> None:
    """Only features follow the owner, each image keeps its own displacement."""
    desc = _descriptor(name).to(DEVICE)
    means, scales = desc.get_stat_mean_and_stddev()
    for mean, scale in zip(means, scales, strict=True):
        values = torch.linspace(
            0.05, 0.2, mean.numel(), dtype=mean.dtype, device=DEVICE
        )
        mean.copy_(values.reshape_as(mean))
        scale.add_(mean)

    # Each center sees both the neighboring atom and its periodic image.
    # The second frame has different bond lengths and type assignments.
    nf = 2 if exchange == "owner" else 1
    coord = torch.tensor(
        [
            [[0, 0, 0], [1, 0.2, 0], [-1.2, 0.2, 0], [2.2, 0, 0]],
            [[0, 0, 0], [0.8, 0, 0.1], [-1.4, 0, 0.1], [2.2, 0, 0]],
        ],
        dtype=torch.float64,
        device=DEVICE,
    )[:nf].flatten(0, 1)
    atype = torch.tensor([[0, 1, 1, 0], [1, 0, 0, 1]], device=DEVICE)[:nf].flatten()
    start = 4 * torch.arange(nf, device=DEVICE)[:, None]
    owners = (start + atype.new_tensor([0, 1, 1, 0])).flatten()
    local = (start + atype.new_tensor([0, 1])).flatten()
    src = (start + atype.new_tensor([1, 2, 0, 3])).flatten()
    dst = local.repeat_interleave(2)
    graph = NeighborGraph(
        n_node=atype.new_full((nf,), 4),
        n_local=atype.new_full((nf,), 2),
        edge_index=torch.stack((src, dst)),
        edge_vec=(coord[src] - coord[dst]).requires_grad_(),
        edge_mask=torch.ones_like(src, dtype=torch.bool),
        selection=NeighborSelection(limit=4, centers=coord, displacements=None),
        destination_sorted=True,
    )
    if exchange == "border":
        # The host send list must outlive the reverse exchange.
        send = owners[2:].to(device="cpu", dtype=torch.int32)
        comm = _self_comm_dict(send, nlocal=2)
        if name == "repflow-local":
            with pytest.raises(RuntimeError, match="use_loc_mapping=True"):
                desc.call_graph(graph, atype, comm_dict=comm)
            return
    else:
        comm = {"owner_index": owners}

    folded = replace(graph, edge_index=torch.stack((owners[src], dst)))
    expected = desc.call_graph(folded, atype)
    actual = desc.call_graph(graph, atype, comm_dict=comm)
    for field in ("invariant", "rot_mat"):
        ref = getattr(expected, field)[local]
        value = getattr(actual, field)[local]
        torch.testing.assert_close(value, ref, rtol=0, atol=1e-12)
    ref_loss = expected.invariant[local].square().sum()
    loss = actual.invariant[local].square().sum()
    torch.testing.assert_close(
        torch.autograd.grad(loss, graph.edge_vec),
        torch.autograd.grad(ref_loss, graph.edge_vec),
        rtol=0,
        atol=1e-12,
    )


def test_spin_exchange() -> None:
    """Reverse exchange adds each ghost gradient to its own real or virtual site."""
    block = _descriptor("repflow").repflows
    owners = torch.tensor([1, 0, 1], dtype=torch.int32, device="cpu")
    comm = _self_comm_dict(owners, nlocal=2)
    # Owned and ghost blocks each store real rows before virtual rows.
    comm["site_index"] = torch.tensor(
        [[0, 2], [1, 3], [4, 7], [5, 8], [6, 9]], device=DEVICE
    )
    rows = torch.arange(10 * block.n_dim, dtype=torch.float64, device=DEVICE).reshape(
        10, block.n_dim
    )
    rows.requires_grad_()
    actual = block._exchange_ghosts_graph(rows, comm)
    expected = rows[[0, 1, 2, 3, 1, 0, 1, 3, 2, 3]]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), rows),
        torch.autograd.grad(expected.square().sum(), rows),
    )
