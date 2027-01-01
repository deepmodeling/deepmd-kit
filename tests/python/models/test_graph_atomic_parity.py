# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyModel,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
    from_dense_quartet,
)
from deepmd.dpmodel.neighbor.nlist import (
    apply_pair_exclusion_nlist,
    extend_input_and_build_neighbor_list,
)

from ...cases.data.graphs import (
    FixedNeighbors,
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
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray,
    fparam: np.ndarray | None = None,
) -> dict:
    """Compare graph results against explicit neighbor slots and a direct sum."""
    result = model.call_common(
        coord, atype, box, fparam=fparam, neighbor_graph_method="dense"
    )
    expected = atomic_energy_reference(model, coord, atype, box, fparam=fparam)
    for key in ("energy", "energy_redu", "mask"):
        np.testing.assert_allclose(
            result[key], expected[key], rtol=1e-12, atol=1e-12, err_msg=key
        )
    return result


@pytest.mark.parametrize("virtual,type_one_side", [(False, True), (True, False)])
def test_virtual_atoms(virtual: bool, type_one_side: bool) -> None:
    coord = np.random.default_rng(2).normal(size=(2, 6, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]] * 2, dtype=np.int64)
    if virtual:
        atype[:, -1] = -1
    box = np.tile(np.eye(3).reshape(1, 9) * 20.0, (2, 1))
    model = _energy_model(type_one_side=type_one_side)
    result = _check_slots(model, coord, atype, box)
    np.testing.assert_array_equal(result["mask"], atype >= 0)


def test_pair_exclusions() -> None:
    """The graph and external slots must apply each pair exclusion before evaluation."""
    coord = np.random.default_rng(4).normal(size=(1, 6, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
    box = np.eye(3).reshape(1, 9) * 20.0
    model = _energy_model()
    model.atomic_model.reinit_pair_exclude([(0, 1)])
    exclusion = model.atomic_model.pair_excl
    assert exclusion is not None
    reference = _check_slots(model, coord, atype, box)["energy_redu"]

    positions, types, owners, slots = extend_input_and_build_neighbor_list(
        coord, atype, model.get_rcut(), model.get_sel(), mixed_types=True, box=box
    )
    raw = FixedNeighbors(positions, types, slots, owners)
    external = model(coord, atype, box, neighbor_list=raw)
    np.testing.assert_allclose(external["energy"], reference, rtol=1e-12, atol=1e-12)

    def lower(mask: PairExclusions | None) -> np.ndarray:
        graph = build_neighbor_graph(
            coord, atype, box, model.get_rcut(), pair_excl=mask
        )
        result = model.call_lower_graph(
            atype=atype.ravel(),
            n_node=graph.n_node,
            edge_index=graph.edge_index,
            edge_vec=graph.edge_vec,
            edge_mask=graph.edge_mask,
        )
        return result["energy_redu"]

    with pytest.raises(AssertionError, match="excluded"):
        lower(None)
    selected = apply_pair_exclusion_nlist(slots, types, exclusion)
    filtered = FixedNeighbors(positions, types, selected, owners)
    external = model(coord, atype, box, neighbor_list=filtered)
    np.testing.assert_allclose(external["energy"], reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lower(exclusion), reference, rtol=1e-12, atol=1e-12)

    model.atomic_model.reinit_pair_exclude([])
    unfiltered = _check_slots(model, coord, atype, box)["energy_redu"]
    assert not np.allclose(reference, unfiltered, rtol=1e-9, atol=1e-9)
    external = model(coord, atype, box, neighbor_list=raw)
    np.testing.assert_allclose(external["energy"], unfiltered, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lower(None), unfiltered, rtol=1e-12, atol=1e-12)


def test_frame_parameters() -> None:
    """Only the frame parameter differs, so a broadcast would give equal energies."""
    rng = np.random.default_rng(7)
    coord = rng.normal(size=(1, 5, 3)).repeat(2, axis=0) * 1.5
    atype = np.array([[0, 1, 0, 1, 0]] * 2, dtype=np.int64)
    box = np.tile(np.eye(3).reshape(1, 9) * 20.0, (2, 1))
    model = _energy_model(numb_fparam=3)
    frame = rng.normal(size=(2, 3))
    energies = _check_slots(model, coord, atype, box, frame)["energy_redu"]
    assert not np.allclose(energies[0], energies[1])
    shared = model(coord, atype, box, fparam=frame[:1])
    np.testing.assert_allclose(shared["energy"], energies[:1].repeat(2, axis=0))

    graph = build_neighbor_graph(coord, atype, box, model.get_rcut())
    args = (
        atype.ravel(),
        graph.n_node,
        graph.edge_index,
        graph.edge_vec,
        graph.edge_mask,
    )
    flat = model.call_lower_graph(*args, fparam=frame.ravel())
    np.testing.assert_allclose(flat["energy_redu"], energies, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="fparam"):
        model.call_lower_graph(*args, fparam=np.vstack((frame, -frame)))


def test_atomic_bias_and_exclusion() -> None:
    """Only included atoms receive their per-type bias, exactly once."""
    coord = np.random.default_rng(11).normal(size=(1, 6, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
    box = np.eye(3).reshape(1, 9) * 20.0
    model = _energy_model(exclude_atoms=(0,))
    atomic = model.atomic_model
    bias = np.array([0.3, -0.7], dtype=model.global_np_float_precision)
    atomic.out_bias[0, :, 0] = bias
    positions, types, mapping, slots = extend_input_and_build_neighbor_list(
        coord, atype, model.get_rcut(), model.get_sel(), mixed_types=True, box=box
    )
    graph = from_dense_quartet(positions, slots, mapping)
    raw = atomic.forward_atomic(positions, types, slots, mapping=mapping)
    flat = atomic.forward_atomic_graph(graph, atype.ravel())
    assert raw.keys() == flat.keys() == {"energy"}
    assert raw["energy"].shape == (*atype.shape, 1)
    assert not np.allclose(raw["energy"][atype == 1], 0.0)
    np.testing.assert_allclose(flat["energy"], raw["energy"][0], rtol=1e-12, atol=1e-12)

    mask = atype != 0
    expected = np.where(mask, raw["energy"][..., 0] + bias[atype], 0.0)[..., None]
    dense = atomic.forward_common_atomic(positions, types, slots, mapping=mapping)
    final = atomic.forward_common_atomic_graph(graph, atype.ravel())
    assert dense.keys() == final.keys() == {"energy", "mask"}
    np.testing.assert_array_equal(dense["mask"], mask)
    np.testing.assert_array_equal(final["mask"], mask[0])
    np.testing.assert_allclose(dense["energy"], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(final["energy"], expected[0], rtol=1e-12, atol=1e-12)
    lower = model.call_lower_graph(
        atype=atype.ravel(),
        n_node=graph.n_node,
        edge_index=graph.edge_index,
        edge_vec=graph.edge_vec,
        edge_mask=graph.edge_mask,
    )
    np.testing.assert_allclose(lower["energy"], expected[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        lower["energy_redu"],
        expected.sum(axis=1, dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
    )


def test_singleton_frames() -> None:
    """Singleton frames retain separate atom and frame axes and per-type biases."""
    coord = np.random.default_rng(42).normal(size=(2, 1, 3)) * 1.5
    atype = np.array([[0], [1]], dtype=np.int64)
    box = np.tile(np.eye(3).reshape(1, 9) * 20.0, (2, 1))
    model = _energy_model()
    before = _check_slots(model, coord, atype, box)
    assert before["energy"].shape == (2, 1, 1)
    assert before["energy_redu"].shape == (2, 1)
    assert before["mask"].shape == (2, 1)
    model.atomic_model.out_bias[0, :, 0] = [0.3, -0.7]
    after = _check_slots(model, coord, atype, box)
    np.testing.assert_allclose(
        after["energy_redu"] - before["energy_redu"],
        [[0.3], [-0.7]],
        rtol=1e-12,
        atol=1e-12,
    )
