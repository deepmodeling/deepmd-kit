# SPDX-License-Identifier: LGPL-3.0-or-later
from copy import (
    deepcopy,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.dpmodel.neighbor.local.dense import (
    from_dense_quartet,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
    apply_pair_exclusion_nlist,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
    extend_input_and_build_neighbor_list,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from tests.cases.data.graphs import (
    FixedNeighbors,
)
from tests.support.execution.atomic_energy import (
    atomic_energy_reference,
)


def _energy_model(
    *,
    type_one_side: bool = False,
    numb_fparam: int = 0,
    exclude_atoms: tuple[int, ...] = (),
) -> EnergyModel:
    descriptor = DescrptDPA1(
        rcut=4.0,
        rcut_smth=0.5,
        sel=[30],
        ntypes=2,
        attn_layer=0,
        type_one_side=type_one_side,
        seed=7,
    )
    fitting = InvarFitting(
        "energy",
        2,
        descriptor.get_dim_out(),
        1,
        mixed_types=True,
        numb_fparam=numb_fparam,
        seed=8,
    )
    return EnergyModel(
        descriptor, fitting, type_map=["a", "b"], atom_exclude_types=list(exclude_atoms)
    )


def _check_slots(
    model: EnergyModel,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor,
    fparam: torch.Tensor | None = None,
) -> dict:
    """Compare graph results against explicit neighbor slots and a direct sum."""
    result = forward_graph(model, coord, atype, box, fparam=fparam, method="dense")
    expected = atomic_energy_reference(model, coord, atype, box, fparam=fparam)
    for key, source in (
        ("energy", "energy_redu"),
        ("atom_energy", "energy"),
        ("mask", "mask"),
    ):
        torch.testing.assert_close(
            result[key], expected[source], rtol=1e-12, atol=1e-12, msg=key
        )
    return result


@pytest.mark.parametrize("virtual,type_one_side", [(False, True), (True, False)])
def test_virtual_atoms(virtual: bool, type_one_side: bool) -> None:
    coord = np.random.default_rng(2).normal(size=(2, 6, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]] * 2, dtype=np.int64)
    if virtual:
        atype[:, -1] = -1
    box = np.tile(np.eye(3).reshape(1, 9) * 20.0, (2, 1))
    coord, atype, box = map(to_torch_tensor, (coord, atype, box))
    model = _energy_model(type_one_side=type_one_side)
    result = _check_slots(model, coord, atype, box)
    torch.testing.assert_close(result["mask"].bool(), atype >= 0)


def test_pair_exclusions() -> None:
    """The graph and external slots must apply each pair exclusion before evaluation."""
    coord = np.random.default_rng(4).normal(size=(1, 6, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
    box = np.eye(3).reshape(1, 9) * 20.0
    coord, atype, box = map(to_torch_tensor, (coord, atype, box))
    model = _energy_model()
    model.atomic_model.reinit_pair_exclude([(0, 1)])
    ranked = deepcopy(model)
    ranked.restore_neighborhood(True)
    exclusion = model.atomic_model.pair_excl
    assert exclusion is not None
    reference = _check_slots(model, coord, atype, box)["energy"]

    positions, types, owners, slots = extend_input_and_build_neighbor_list(
        coord, atype, model.get_rcut(), model.get_sel(), mixed_types=True, box=box
    )
    raw = FixedNeighbors(
        *(item.cpu().numpy() for item in (positions, types, slots, owners))
    )
    external = forward_graph(ranked, coord, atype, box, neighbor_list=raw)
    torch.testing.assert_close(external["energy"], reference, rtol=1e-12, atol=1e-12)

    def lower(mask: PairExclusions | None) -> torch.Tensor:
        graph = build_neighbor_graph(
            coord, atype, box, model.get_rcut(), pair_excl=mask
        )
        src, dst = graph.edge_index[:, graph.edge_mask]
        crosses_types = atype.ravel()[src] != atype.ravel()[dst]
        assert bool(crosses_types.any()) == (mask is None)
        result = evaluate_graph_outputs(model, GraphInputs(graph, atype.ravel()))
        return result["energy_redu"]

    selected = apply_pair_exclusion_nlist(slots, types, exclusion)
    filtered = FixedNeighbors(
        raw.positions, raw.types, selected.cpu().numpy(), raw.owners
    )
    external = forward_graph(ranked, coord, atype, box, neighbor_list=filtered)
    torch.testing.assert_close(external["energy"], reference, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(lower(exclusion), reference, rtol=1e-12, atol=1e-12)

    model.atomic_model.reinit_pair_exclude([])
    ranked.atomic_model.reinit_pair_exclude([])
    unfiltered = _check_slots(model, coord, atype, box)["energy"]
    assert not torch.allclose(reference, unfiltered, rtol=1e-9, atol=1e-9)
    external = forward_graph(ranked, coord, atype, box, neighbor_list=raw)
    torch.testing.assert_close(external["energy"], unfiltered, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(lower(None), unfiltered, rtol=1e-12, atol=1e-12)


def test_frame_parameters() -> None:
    """Only the frame parameter differs, so a broadcast would give equal energies."""
    rng = np.random.default_rng(7)
    coord = rng.normal(size=(1, 5, 3)).repeat(2, axis=0) * 1.5
    atype = np.array([[0, 1, 0, 1, 0]] * 2, dtype=np.int64)
    box = np.tile(np.eye(3).reshape(1, 9) * 20.0, (2, 1))
    coord, atype, box = map(to_torch_tensor, (coord, atype, box))
    model = _energy_model(numb_fparam=3)
    frame = to_torch_tensor(rng.normal(size=(2, 3)))
    energies = _check_slots(model, coord, atype, box, frame)["energy"]
    assert not torch.allclose(energies[0], energies[1])
    shared = forward_graph(model, coord, atype, box, fparam=frame[:1])
    torch.testing.assert_close(shared["energy"], energies[:1].repeat(2, 1))

    graph = build_neighbor_graph(coord, atype, box, model.get_rcut())
    packed = forward_graph(model, coord, atype, box, fparam=frame.ravel())
    torch.testing.assert_close(packed["energy"], energies, rtol=1e-12, atol=1e-12)
    flat = evaluate_graph_outputs(
        model, GraphInputs(graph, atype.ravel(), fparam=frame)
    )
    torch.testing.assert_close(flat["energy_redu"], energies, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="fparam"):
        forward_graph(model, coord, atype, box, fparam=torch.vstack((frame, -frame)))


def test_atomic_bias_and_exclusion() -> None:
    """Only included atoms receive their per-type bias, exactly once."""
    coord = np.random.default_rng(11).normal(size=(1, 6, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
    box = np.eye(3).reshape(1, 9) * 20.0
    coord, atype, box = map(to_torch_tensor, (coord, atype, box))
    model = _energy_model(exclude_atoms=(0,))
    atomic = model.atomic_model
    bias = atomic.out_bias.new_tensor([0.3, -0.7])
    atomic.out_bias[0, :, 0] = bias
    positions, types, mapping, slots = extend_input_and_build_neighbor_list(
        coord, atype, model.get_rcut(), model.get_sel(), mixed_types=True, box=box
    )
    graph = from_dense_quartet(positions, slots, mapping)
    raw = atomic.forward_atomic(positions, types, slots, mapping=mapping)
    flat = atomic.forward_atomic_graph(graph, atype.ravel())
    assert raw.keys() == flat.keys() == {"energy"}
    assert raw["energy"].shape == (*atype.shape, 1)
    assert torch.any(raw["energy"][atype == 1] != 0.0)
    torch.testing.assert_close(flat["energy"], raw["energy"][0], rtol=1e-12, atol=1e-12)

    mask = atype != 0
    expected = torch.where(mask, raw["energy"][..., 0] + bias[atype], 0.0)[..., None]
    dense = atomic.forward_common_atomic(positions, types, slots, mapping=mapping)
    final = atomic.forward_common_atomic_graph(graph, atype.ravel())
    assert dense.keys() == final.keys() == {"energy", "mask"}
    torch.testing.assert_close(dense["mask"].bool(), mask)
    torch.testing.assert_close(final["mask"].bool(), mask[0])
    torch.testing.assert_close(dense["energy"], expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(final["energy"], expected[0], rtol=1e-12, atol=1e-12)
    lower = evaluate_graph_outputs(model, GraphInputs(graph, atype.ravel()))
    torch.testing.assert_close(lower["energy"], expected[0], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        lower["energy_redu"],
        expected.sum(dim=1, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )


def test_singleton_frames() -> None:
    """Singleton frames retain separate atom and frame axes and per-type biases."""
    coord = np.random.default_rng(42).normal(size=(2, 1, 3)) * 1.5
    atype = np.array([[0], [1]], dtype=np.int64)
    box = np.tile(np.eye(3).reshape(1, 9) * 20.0, (2, 1))
    coord, atype, box = map(to_torch_tensor, (coord, atype, box))
    model = _energy_model()
    before = _check_slots(model, coord, atype, box)
    assert before["atom_energy"].shape == (2, 1, 1)
    assert before["energy"].shape == (2, 1)
    assert before["mask"].shape == (2, 1)
    model.atomic_model.out_bias[0, :, 0] = coord.new_tensor([0.3, -0.7])
    after = _check_slots(model, coord, atype, box)
    torch.testing.assert_close(
        after["energy"] - before["energy"],
        coord.new_tensor([[0.3], [-0.7]]),
        rtol=1e-12,
        atol=1e-12,
    )
