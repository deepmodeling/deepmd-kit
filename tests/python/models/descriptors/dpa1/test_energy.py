# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 energy with full cutoff graphs and bounded neighbor lists.

For attention-free models the two routes agree when all neighbors fit in
the selection. A binding selection distinguishes their inference semantics.
"""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.search.dense import (
    DefaultNeighborList,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.support.execution.atomic_energy import (
    atomic_energy_reference,
)


def _make_model(sel: list[int]) -> EnergyModel:
    ds = DescrptDPA1(
        rcut=4.0,
        rcut_smth=0.5,
        sel=sel,
        ntypes=2,
        attn_layer=0,
        axis_neuron=2,
        neuron=[6, 12],
        seed=1,
    )
    ft = EnergyFittingNet(
        2,
        ds.get_dim_out(),
        mixed_types=ds.mixed_types(),
        seed=2,
    )
    return EnergyModel(ds, ft, type_map=["foo", "bar"])


def _compare_energy(
    model: EnergyModel,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    method: str,
) -> dict:
    dense = atomic_energy_reference(model, coord, atype, box)
    graph = forward_graph(model, coord, atype, box, method=method)
    for name, source in (("energy", "energy_redu"), ("atom_energy", "energy")):
        torch.testing.assert_close(graph[name], dense[source], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(graph["mask"], dense["mask"])
    return graph


@pytest.mark.parametrize("method", ["dense", "ase"])
@pytest.mark.parametrize(("periodic", "frames"), [(False, 1), (True, 1), (True, 2)])
def test_energy_parity_non_binding_sel(
    method: str, periodic: bool, frames: int
) -> None:
    """Periodic images and reductions stay within their own frame."""
    if method == "ase":
        pytest.importorskip("ase")
    model = _make_model([200])
    coord = torch.as_tensor(
        np.random.default_rng(3).normal(size=(frames, 6, 3)) * 1.5,
        device=default_device(),
    )
    atype = torch.tensor(
        [[0, 1, 0, 1, 0, 1]] * frames, dtype=torch.int64, device=default_device()
    )
    box = None
    if periodic:
        box = (
            torch.eye(3, device=default_device(), dtype=torch.float64)
            .reshape(1, 9)
            .repeat(frames, 1)
            * 12.0
        )
        coord[:, 0] = coord.new_tensor([0.3, 5.0, 5.0])
        coord[:, 1] = coord.new_tensor([11.2, 5.0, 5.0])
    graph = _compare_energy(model, coord, atype, box, method)
    if periodic:
        opened = atomic_energy_reference(model, coord, atype, None)
        assert torch.all(graph["atom_energy"][:, 0] != opened["energy"][:, 0])
    if frames > 1:
        assert not torch.equal(graph["energy"][0], graph["energy"][1])


def test_virtual_atom_masked() -> None:
    """Padding with type -1 contributes neither energy nor a valid mask."""
    coord = torch.as_tensor(
        np.random.default_rng(7).normal(size=(1, 6, 3)) * 1.5, device=default_device()
    )
    atype = torch.tensor(
        [[0, 1, -1, 1, 0, 1]], dtype=torch.int64, device=default_device()
    )
    graph = _compare_energy(_make_model([200]), coord, atype, None, "dense")
    assert not torch.count_nonzero(graph["atom_energy"][0, 2])
    torch.testing.assert_close(graph["mask"], (atype >= 0).to(graph["mask"].dtype))


def test_binding_sel_preserves_neighbor_selection() -> None:
    """Restoring the ranked neighborhood keeps the four closest neighbors."""
    rng = np.random.default_rng(1)
    nloc = 14
    # a dense cluster: many atoms well within rcut=4.0 of each other
    coord = torch.as_tensor(
        rng.normal(size=(1, nloc, 3)) * 0.8, device=default_device()
    )
    atype = torch.tensor([[0, 1] * 7], dtype=torch.int64, device=default_device())
    box = None
    # Only four neighbors per atom fit into the selected slots.
    model = _make_model([4])

    bounded = atomic_energy_reference(model, coord, atype, box)
    full = forward_graph(model, coord, atype, box, method="dense")
    assert not torch.allclose(full["energy"], bounded["energy_redu"])
    torch.testing.assert_close(
        forward_graph(model, coord, atype)["energy"], full["energy"]
    )
    model.get_descriptor().select_ranked_neighbors()
    supplied = forward_graph(
        model, coord, atype, box, neighbor_list=DefaultNeighborList()
    )
    torch.testing.assert_close(
        supplied["atom_energy"], bounded["energy"], rtol=1e-12, atol=1e-12
    )

    restored = EnergyModel.deserialize(model.serialize())
    ranked = forward_graph(restored, coord, atype)
    torch.testing.assert_close(
        ranked["energy"], bounded["energy_redu"], rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        ranked["atom_energy"], bounded["energy"], rtol=1e-12, atol=1e-12
    )


def test_neighbor_list_conflicts_with_graph_method() -> None:
    """An external provider and an explicit full search are mutually exclusive."""
    rng = np.random.default_rng(2)
    nloc = 6
    coord = torch.as_tensor(
        rng.normal(size=(1, nloc, 3)) * 1.5, device=default_device()
    )
    atype = torch.tensor(
        [[0, 1, 0, 1, 0, 1]], dtype=torch.int64, device=default_device()
    )
    model = _make_model([200])

    with pytest.raises(ValueError, match=r"neighbor_list.*graph search"):
        forward_graph(
            model,
            coord,
            atype,
            None,
            neighbor_list=DefaultNeighborList(),
            method="dense",
        )


def test_graph_lower_invariant_to_charge_spin() -> None:
    """DPA1 has no charge or spin embedding and ignores both conditions."""
    from deepmd.execution.search.dense import (
        build_neighbor_graph,
    )

    rng = np.random.default_rng(4)
    nloc = 6
    coord = torch.as_tensor(
        rng.normal(size=(1, nloc, 3)) * 1.5, device=default_device()
    )
    atype = torch.tensor(
        [[0, 1, 0, 1, 0, 1]], dtype=torch.int64, device=default_device()
    )
    box = (
        torch.eye(3, dtype=torch.float64, device=default_device()).reshape(1, 9) * 20.0
    )
    model = _make_model([200])
    assert model.get_descriptor().get_dim_chg_spin() == 0  # dpa1: no chg/spin

    ng = build_neighbor_graph(coord, atype, box, model.get_rcut())
    inputs = GraphInputs(ng, atype.flatten())
    base = evaluate_graph_outputs(model, inputs)
    with_cs = evaluate_graph_outputs(
        model, inputs._replace(charge_spin=coord.new_tensor([[1.0, 2.0]]))
    )
    torch.testing.assert_close(with_cs, base, rtol=0, atol=0)
