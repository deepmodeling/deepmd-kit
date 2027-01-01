# SPDX-License-Identifier: LGPL-3.0-or-later
import dataclasses

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.fitting.heads.dpa4_energy import (
    SeZMEnergyFittingNet,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.search.dense import (
    extend_input_and_build_neighbor_list,
)
from tests.cases.data.cluster import (
    build_neighbor_list_np,
    make_inputs,
)
from tests.cases.model_inputs.dpa4 import (
    jitter_zero_arrays,
    message_sensitive_descriptor,
    nio_model_config,
)
from tests.python.models.descriptors.dpa4.representation.dense_features import (
    _GOLDEN_CALL_DENSE_A,
    _GOLDEN_CALL_DENSE_B,
)


def make_descriptor(**overrides: object) -> DescrptDPA4:
    config = {
        "ntypes": 3,
        "sel": 8,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "precision": "float64",
        "seed": 7,
        "random_gamma": False,
    }
    config.update(overrides)
    return DescrptDPA4(**config).cpu().eval()


def make_graph_from_nlist(coord: torch.Tensor, nlist: torch.Tensor) -> NeighborGraph:
    """Pack real neighbors in frame, center and slot order with local node offsets."""
    nf, nloc, _ = coord.shape
    frame, center, slot = torch.where(nlist >= 0)
    neighbor = nlist[frame, center, slot]
    offset = frame * nloc
    return NeighborGraph(
        n_node=nlist.new_full((nf,), nloc),
        edge_index=torch.stack((neighbor + offset, center + offset)),
        edge_vec=coord[frame, neighbor] - coord[frame, center],
        edge_mask=torch.ones_like(frame, dtype=torch.bool),
    )


def cluster() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    coord, atype, nlist = make_inputs(seed=7)
    return torch.from_numpy(coord), torch.from_numpy(atype), torch.from_numpy(nlist)


@pytest.mark.parametrize("condition", ["spin", "charge_spin"])
def test_conditioned_features_match_dense(condition: str) -> None:
    """Per-atom spin and per-frame charge/spin retain their respective axes."""
    coord, atype, nlist = cluster()
    nf, nloc = atype.shape
    graph = make_graph_from_nlist(coord, nlist)
    if condition == "spin":
        descriptor = message_sensitive_descriptor(
            make_descriptor(use_spin=[True, False, False])
        )
        values = torch.from_numpy(np.random.default_rng(3).normal(size=(nf, nloc, 3)))
        flat = values.reshape(-1, 3)
        control = {}
    else:
        descriptor = message_sensitive_descriptor(
            make_descriptor(add_chg_spin_ebd=True)
        )
        values = coord.new_tensor([[0.0, 1.0], [1.0, 2.0]])
        flat = values
        control = {"charge_spin": values + values.new_tensor([1.0, 0.0])}
    expected = torch.cat(
        [
            descriptor(
                coord[i : i + 1],
                atype[i : i + 1],
                nlist[i : i + 1],
                **{condition: values[i : i + 1]},
            )[0]
            for i in range(nf)
        ]
    )
    actual = descriptor.call_graph(
        graph, atype.reshape(-1), **{condition: flat}
    ).invariant
    plain = descriptor.call_graph(graph, atype.reshape(-1), **control).invariant
    assert not torch.allclose(actual, plain)
    torch.testing.assert_close(
        actual.reshape_as(expected), expected, rtol=1e-12, atol=1e-12
    )


def test_call_graph_matches_dense() -> None:
    """The flat graph reproduces the historical features in either edge order."""
    dd = message_sensitive_descriptor(make_descriptor())
    coord, atype, nlist = cluster()
    expected = dd(coord, atype, nlist)[0]
    torch.testing.assert_close(
        expected, expected.new_tensor(_GOLDEN_CALL_DENSE_A), rtol=1e-10, atol=1e-12
    )
    graph = make_graph_from_nlist(coord, nlist)
    perm = torch.randperm(
        len(graph.edge_vec), generator=torch.Generator().manual_seed(31)
    )
    shuffled = dataclasses.replace(
        graph,
        edge_index=graph.edge_index[:, perm],
        edge_vec=graph.edge_vec[perm],
        edge_mask=graph.edge_mask[perm],
    )
    for edges in (graph, shuffled):
        features = dd.call_graph(edges, atype.flatten())
        assert features.rot_mat is None
        torch.testing.assert_close(
            features.invariant, expected.flatten(0, 1), rtol=1e-10, atol=1e-12
        )
    masked = dataclasses.replace(graph, edge_mask=torch.zeros_like(graph.edge_mask))
    isolated = dd.call_graph(masked, atype.flatten()).invariant
    assert (expected.flatten(0, 1) - isolated).abs().max() > 1e-6


def test_dense_displacements_preserve_translation_in_mixed_precision() -> None:
    """A large common offset cannot erase bonds before the FP32 projection."""
    descriptor = message_sensitive_descriptor(make_descriptor(precision="float32"))
    coord, atype, nlist = cluster()
    # The coordinate grid remains exactly representable after translation.
    coord = (coord * 2**20).round() / 2**20

    def evaluate(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x.requires_grad_()
        features = descriptor(x, atype, nlist)[0]
        return features, torch.autograd.grad(features.sum(), x)[0]

    reference = evaluate(coord)
    assert reference[1].abs().max() > 0
    torch.testing.assert_close(evaluate(coord + 2**25), reference, rtol=0, atol=0)


def test_call_graph_excludes_both_directions() -> None:
    """An excluded pair has the same effect as removing both directed edges."""
    dd = message_sensitive_descriptor(make_descriptor())
    dd.reinit_exclude([(0, 1)])
    coord, atype, nlist = cluster()
    graph = make_graph_from_nlist(coord, nlist)
    actual = dd.call_graph(graph, atype.flatten()).invariant
    dense = dd(coord, atype, nlist)[0].flatten(0, 1)
    torch.testing.assert_close(actual, dense, rtol=1e-10, atol=1e-12)
    dd.reinit_exclude([])
    center = atype[:, :, None]
    neighbor = atype[torch.arange(len(atype))[:, None, None], nlist]
    excluded = ((center == 0) & (neighbor == 1)) | ((center == 1) & (neighbor == 0))
    filtered = make_graph_from_nlist(coord, nlist.masked_fill(excluded, -1))
    expected = dd.call_graph(filtered, atype.flatten()).invariant
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    assert not torch.allclose(dense, dd(coord, atype, nlist)[0].flatten(0, 1))


def test_capability_flags() -> None:
    dd = make_descriptor()
    assert dd.requires_full_neighbors()
    assert dd.uses_full_neighbors() is True
    assert dd.graph_type_embedding_table() is None
    with pytest.raises(NotImplementedError, match="full neighbor list"):
        dd.select_ranked_neighbors()
    assert dd.uses_full_neighbors()
    for count, seed, exchange in (
        (0, True, False),
        (1, False, False),
        (1, True, True),
        (2, False, True),
    ):
        descriptor = make_descriptor(n_blocks=count, use_env_seed=seed)
        assert descriptor.has_message_passing() is exchange
        assert descriptor.has_message_passing_across_ranks() is exchange


def test_unnamed_types_use_the_hybrid_element_order() -> None:
    order = ["O", "H", "C"]
    hybrid = DescrptHybrid(list=[make_descriptor(), make_descriptor(type_map=order)])
    assert hybrid.get_type_map() == order
    with pytest.raises(ValueError, match="type_map"):
        make_descriptor(type_map=[])


@pytest.mark.parametrize("magnetic", [False, True])
@pytest.mark.parametrize("charged", [False, True])
def test_descriptor_conditions(magnetic: bool, charged: bool) -> None:
    """Per-node moments and frame conditions are independent model inputs."""
    dd = make_descriptor(
        use_spin=[True, False, True] if magnetic else None,
        add_chg_spin_ebd=charged,
    )
    assert dd.accepts_native_spin
    assert dd.supports_native_spin() is magnetic
    assert dd.supports_charge_spin() is charged
    ft = SeZMEnergyFittingNet(
        ntypes=3,
        dim_descrpt=dd.get_dim_out(),
        neuron=[16],
        precision="float64",
        seed=5,
    )
    dpa4_model = DPAtomicModel(dd, ft, type_map=["A", "B", "C"])
    assert dpa4_model.supports_native_spin() is magnetic
    assert dpa4_model.add_spin_ebd is magnetic
    assert dpa4_model.supports_charge_spin is charged


def make_bridging_descriptor() -> DescrptDPA4:
    return message_sensitive_descriptor(
        make_descriptor(ntypes=2, type_map=["Ni", "O"], contact_clamp=0.75)
    )


def _closing_pair_descriptor_outputs(
    dd: DescrptDPA4, separations: np.ndarray
) -> torch.Tensor:
    """3-atom probe (A, B, C) with the A-B pair closing along a fixed axis.

    A sits at the origin, B on the x axis at each separation, and C is an
    ordinary neighbor of both. Returns the flat call_graph descriptor reshaped
    to ``(len(separations), 3, channels)``.
    """
    n_points = separations.shape[0]
    coord = np.zeros((n_points, 3, 3), dtype=np.float64)
    coord[:, 1, 0] = separations
    coord[:, 2, :] = np.array([0.3, 2.4, 0.2])
    atype = np.tile(np.array([[0, 1, 0]], dtype=np.int64), (n_points, 1))
    nlist = build_neighbor_list_np(coord, dd.get_rcut(), nnei=4)
    graph = make_graph_from_nlist(torch.from_numpy(coord), torch.from_numpy(nlist))
    out = dd.call_graph(graph, torch.from_numpy(atype.reshape(-1))).invariant
    return out.reshape(n_points, 3, -1)


def test_call_graph_clamp_freezes_every_descriptor_below_the_freeze() -> None:
    """Below the frozen read separation, no descriptor depends on the pair.

    Only the two edges of the A-B pair are shortened, along their own
    directions, while every other edge of the graph stays as it is. The clamp
    freezes what every message reads of that separation, so the descriptors of
    the pair and of the third atom, which hears of it only through messages,
    stop changing with it; above the freeze they still follow it.
    """
    dd = make_bridging_descriptor()
    edge = dd.contact_clamp.edges[0, 1].item()
    coord = np.array([[[0.0, 0.0, 0.0], [edge, 0.0, 0.0], [0.3, 2.4, 0.2]]])
    atype = torch.tensor([0, 1, 0])
    nlist = build_neighbor_list_np(coord, dd.get_rcut(), nnei=4)
    graph = make_graph_from_nlist(torch.from_numpy(coord), torch.from_numpy(nlist))
    src, dst = graph.edge_index
    pair = ((src == 0) & (dst == 1)) | ((src == 1) & (dst == 0))
    assert pair.sum() == 2

    def descriptor_at(separation: float) -> torch.Tensor:
        edge_vec = graph.edge_vec.clone()
        edge_vec[pair] *= separation / edge
        out = dd.call_graph(
            dataclasses.replace(graph, edge_vec=edge_vec), atype
        ).invariant
        return out

    frozen = [descriptor_at(f * edge) for f in (0.2, 0.4, 0.6, 0.75)]
    span = max((out - frozen[0]).abs().max() for out in frozen)
    assert span < 1e-12, span
    assert (descriptor_at(0.9 * edge) - frozen[0]).abs().max() > 1e-8


def test_call_graph_clamp_is_the_identity_above_the_edge() -> None:
    """At and above the data edge the bridged descriptor is the unbridged one."""
    bridged = make_bridging_descriptor()
    plain_data = bridged.serialize()
    plain_data["config"]["contact_clamp"] = None
    plain_data["@variables"].pop("contact_clamp.edges")
    plain = DescrptDPA4.deserialize(plain_data).cpu().eval()
    edge = bridged.contact_clamp.edges[0, 1].item()
    separations = edge * np.array([1.0, 1.2, 1.6])
    assert torch.equal(
        _closing_pair_descriptor_outputs(bridged, separations),
        _closing_pair_descriptor_outputs(plain, separations),
    )
    # Inside the ramp the two differ.
    inside = edge * np.array([0.85])
    assert not torch.allclose(
        _closing_pair_descriptor_outputs(bridged, inside),
        _closing_pair_descriptor_outputs(plain, inside),
    )


def test_charge_spin_model_routes_through_graph_lower() -> None:
    """The graph lower evaluates DPA4 once and responds to the frame charge."""
    from unittest.mock import (
        patch,
    )

    from deepmd.dpmodel import (
        build,
    )
    from deepmd.execution.search.dense import (
        DefaultNeighborList,
    )

    config = nio_model_config()
    config["descriptor"]["add_chg_spin_ebd"] = True
    del config["fitting_net"]["precision"], config["fitting_net"]["seed"]
    model = build(config)
    data = model.serialize()
    data = jitter_zero_arrays(data, np.random.default_rng(17))
    model = type(model).deserialize(data).cpu().eval()

    rng = np.random.default_rng(23)
    nf, nloc = 1, 6
    coord = torch.from_numpy(rng.uniform(0.5, 3.5, size=(nf, nloc, 3)))
    atype = torch.from_numpy(rng.integers(0, 2, size=(nf, nloc)))
    box = 8.0 * torch.eye(3, dtype=coord.dtype)[None]
    cs0 = coord.new_tensor([[0.0, 1.0]])
    cs1 = coord.new_tensor([[1.0, 1.0]])
    reference = forward_graph(model, coord, atype, box, charge_spin=cs0, method="dense")
    data["descriptor"]["config"]["sel"] = [1]
    model = type(model).deserialize(data).cpu().eval()
    assert model.get_sel() == [1]

    descriptor = model.atomic_model.descriptor
    with patch.object(
        descriptor,
        "call_graph",
        wraps=descriptor.call_graph,
    ) as spy:
        out0 = forward_graph(model, coord, atype, box, charge_spin=cs0)
        spy.assert_called_once()
    torch.testing.assert_close(
        out0["atom_energy"], reference["atom_energy"], rtol=1e-12, atol=1e-12
    )
    out1 = forward_graph(model, coord, atype, box, charge_spin=cs1)
    assert not torch.allclose(out0["energy"], out1["energy"])
    with pytest.raises(NotImplementedError, match="neighbor_list"):
        forward_graph(model, coord, atype, box, neighbor_list=DefaultNeighborList())


def test_periodic_dense_call() -> None:
    """Check dense periodic predictions and the masking of invalid owners."""
    descriptor = message_sensitive_descriptor(make_descriptor())
    box = torch.eye(3, dtype=torch.float64)[None] * 6.0
    rng = np.random.default_rng(3)
    coord_b = torch.from_numpy(rng.uniform(0.0, 6.0, size=(1, 4, 3)))
    atype_b = torch.tensor([[0, 1, 2, 0]])
    ext_coord, ext_atype, mapping, nlist_b = extend_input_and_build_neighbor_list(
        coord_b,
        atype_b,
        descriptor.get_rcut(),
        descriptor.get_sel(),
        mixed_types=descriptor.mixed_types(),
        box=box,
    )
    nloc = nlist_b.shape[1]
    ghost = nlist_b >= nloc
    assert ghost.any()
    actual = descriptor(ext_coord, ext_atype, nlist_b, mapping=mapping)[0]
    torch.testing.assert_close(
        actual, actual.new_tensor(_GOLDEN_CALL_DENSE_B), rtol=1e-10, atol=1e-12
    )

    wrong = mapping.clone()
    wrong[:, nloc:] = (mapping[:, nloc:] + 1) % nloc
    swapped = descriptor(ext_coord, ext_atype, nlist_b, mapping=wrong)[0]
    assert (swapped - actual).abs().max() > 1e-6

    # Invalid owners have the same effect as padding the image slots.
    padded = nlist_b.masked_fill(ghost, -1)
    reference = descriptor(ext_coord, ext_atype, padded, mapping=mapping)[0]
    assert (reference - actual).abs().max() > 1e-6
    for owner in (-1, nloc):
        broken = mapping.clone()
        broken[:, nloc:] = owner
        result = descriptor(ext_coord, ext_atype, nlist_b, mapping=broken)[0]
        assert torch.equal(result, reference)
    assert torch.equal(descriptor(coord_b, atype_b, padded)[0], reference)


def test_dense_call_comm_dict_raises() -> None:
    """Only a graph with explicit halo ownership can exchange features."""
    dd = make_descriptor()
    with pytest.raises(NotImplementedError, match="halo features"):
        dd(*cluster(), comm_dict={"dummy": None})
