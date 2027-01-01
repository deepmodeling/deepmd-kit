# SPDX-License-Identifier: LGPL-3.0-or-later
"""Owned-node features and halo gradients for RepFlow and Repformer."""

from dataclasses import (
    replace,
)

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.descriptor.dpa2.descriptor import (
    DescrptDPA2,
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3.descriptor import (
    DescrptDPA3,
    RepFlowArgs,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    NeighborSelection,
)
from deepmd.execution.exchange.local import (
    HostExchange,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.geometry.spin import (
    build_spin_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.compositions.virtual_spin import (
    SPIN_DPA3_DATA,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.execution.graph_inputs.border_plans import (
    self_exchange,
)
from tests.python.execution.graph_inputs.slots import (
    _set_slot_statistics,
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


@pytest.mark.parametrize(
    ("exchange", "name"),
    [
        ("owner", "repformer"),
        ("owner", "repflow"),
        ("owner", "repflow-local"),
        pytest.param("border", "repformer", marks=pytest.mark.native_ci),
        pytest.param("border", "repflow", marks=pytest.mark.native_ci),
        ("border", "repflow-local"),
    ],
)
def test_halo_exchange(name: str, exchange: str) -> None:
    """Only features follow the owner, each image keeps its own displacement."""
    desc = _descriptor(name).to(default_device())
    _set_slot_statistics(desc)

    # Each center sees both the neighboring atom and its periodic image.
    # The second frame has different bond lengths and type assignments.
    nf = 2 if exchange == "owner" else 1
    coord = torch.tensor(
        [
            [[0, 0, 0], [1, 0.2, 0], [-1.2, 0.2, 0], [2.2, 0, 0]],
            [[0, 0, 0], [0.8, 0, 0.1], [-1.4, 0, 0.1], [2.2, 0, 0]],
        ],
        dtype=torch.float64,
        device=default_device(),
    )[:nf].flatten(0, 1)
    atype = torch.tensor([[0, 1, 1, 0], [1, 0, 0, 1]], device=default_device())[
        :nf
    ].flatten()
    start = 4 * torch.arange(nf, device=default_device())[:, None]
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
        send = owners[2:].to(dtype=torch.int32)
        comm = self_exchange(send, nlocal=2)
        if name == "repflow-local":
            with pytest.raises(RuntimeError, match="use_loc_mapping=True"):
                desc.call_graph(graph, atype, comm_dict=comm)
            return
    else:
        comm = HostExchange({"owner_index": owners})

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


@pytest.mark.native_cpu_ci
def test_spin_dpa3_eager_parity() -> None:
    """A physical halo carries both sites as the spin changes at fixed geometry."""
    model = build(SPIN_DPA3_DATA).cpu().eval()
    box = torch.eye(3, dtype=torch.float64) * 12.32
    coord = box.new_tensor([[1.0, 1.3, 1.3], [2.06, 1.5, 1.4], [9.2, 1.3, 1.3]])
    atype = torch.tensor([0, 1, 0])
    spin = torch.zeros_like(coord)
    spin[0, 0], spin[2, 0] = -2.0, 2.0

    # Across the periodic boundary the two magnetic atoms are 4.12 Å apart.
    # Their virtual sites enter the 4 Å cutoff for only one spin orientation.
    nloc = len(coord)
    owners = torch.tensor([2, 0, 1], dtype=torch.int32)
    mapping = torch.cat((torch.arange(nloc), owners))
    extended = coord[mapping]
    extended[nloc] -= box[0]
    extended[nloc + 1 :] += box[0]
    comm = self_exchange(owners, nloc)
    offset = model.virtual_displacement(spin, atype, model.virtual_scale_mask)
    radius = model.get_rcut() + 2 * torch.linalg.vector_norm(offset, dim=-1).max()
    candidates = torch.cdist(coord, extended).fill_diagonal_(torch.inf) <= radius
    dst, src = torch.where(candidates)
    edges = torch.stack((src, dst))
    mask = torch.ones_like(src, dtype=torch.bool)

    for interacting, moment in ((True, spin), (False, -spin)):
        moments = moment[mapping]
        batch = build_spin_graph(
            model,
            extended,
            atype[mapping],
            moments,
            torch.tensor([len(mapping)]),
            torch.tensor([nloc]),
            edges,
            mask,
        )
        inputs = GraphInputs.from_graph(
            batch.graph, batch.atype, n_local=batch.graph.n_local, spin=moments
        )
        result = inputs.evaluate(model, {}, comm_dict=comm, do_atomic_virial=True)
        mapped = inputs.evaluate(
            model, {}, comm_dict={"owner_index": mapping}, do_atomic_virial=True
        )
        torch.testing.assert_close(result, mapped, atol=1e-12, rtol=0)
        assert bool(result["force_mag"][nloc:].any()) == interacting
        expected = forward_graph(
            model,
            coord[None],
            atype[None],
            spin=moment[None],
            box=box[None],
            do_atomic_virial=True,
        )
        for key in ("force", "force_mag", "atom_virial"):
            local, halo = result[key].split(nloc)
            actual = local.index_add(0, owners, halo)
            torch.testing.assert_close(actual, expected[key][0], atol=1e-12, rtol=0)
        for key in ("atom_energy", "mask_mag"):
            torch.testing.assert_close(
                result[key][:nloc], expected[key][0], atol=1e-12, rtol=0
            )
        for key in ("energy", "virial"):
            torch.testing.assert_close(result[key], expected[key], atol=1e-12, rtol=0)
