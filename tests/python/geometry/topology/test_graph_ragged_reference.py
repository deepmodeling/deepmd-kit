# SPDX-License-Identifier: LGPL-3.0-or-later
"""Node compaction, derivatives and frame reductions on ragged graphs."""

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
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    attach_edge_csr,
    compact_nodes,
    edge_force_virial,
    expand_node_values,
    frame_id_from_n_node,
    node_ownership_mask,
    node_validity_mask,
    pack_molecules,
)

_RAGGED_IDS = [0] * 3 + [1] * 5 + [2] * 2


@pytest.mark.parametrize(
    ("counts", "total", "expected"),
    [
        ([3, 5, 2], None, _RAGGED_IDS),
        ([3, 5, 2], 10, _RAGGED_IDS),
        ([3, 5, 2], 12, [*_RAGGED_IDS, 2, 2]),
        ([4, 4], None, [0] * 4 + [1] * 4),
    ],
)
def test_frame_ids(counts: list[int], total: int | None, expected: list[int]) -> None:
    """Static padding belongs to the last frame."""
    actual = frame_id_from_n_node(np.array(counts), n_total=total)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_frame_offsets_exceed_the_count_dtype(dtype: type) -> None:
    """A per-frame count need not represent the entire padded node axis."""
    counts = np.full(3, 100, dtype=dtype)
    types = np.zeros(300, dtype=np.int64)
    graph, _, _ = pack_molecules(
        np.zeros((300, 3)), types, None, counts, min_frame_size=1
    )
    np.testing.assert_array_equal(
        frame_id_from_n_node(graph.n_node), np.repeat(np.arange(3), 100)
    )
    index = np.arange(302)
    valid = index < 300
    np.testing.assert_array_equal(
        frame_id_from_n_node(counts, 302), np.minimum(index // 100, 2)
    )
    np.testing.assert_array_equal(node_validity_mask(counts, 302), valid)
    np.testing.assert_array_equal(
        node_ownership_mask(counts, counts - 2, 302), valid & (index % 100 < 98)
    )


def test_molecular_counts_match_the_packed_atom_axis() -> None:
    coord = np.zeros((3, 3))
    types = np.zeros(3, dtype=np.int64)
    counts = np.array([1, 2])
    graph, _, _ = pack_molecules(coord, types, None, counts, min_frame_size=1)
    np.testing.assert_array_equal(graph.token_mask[:, 1:-1].sum(1), counts)
    for invalid in (np.array([2, 2]), np.array([3, -1, 1])):
        with pytest.raises(ValueError, match="molecular"):
            pack_molecules(coord, types, None, invalid, min_frame_size=1)
    types[-1] = -1
    with pytest.raises(ValueError, match="real atoms"):
        pack_molecules(coord, types, None, counts, min_frame_size=1)


def test_compact_nodes_recounts_frames_and_renumbers_edges() -> None:
    """A padded graph compacts onto its real nodes, frame blocks intact.

    Two frames padded to a width of four: frame 0 holds three real atoms and
    frame 1 holds two, so the flat axis carries phantoms at 3, 6 and 7.
    """
    node_mask = np.array([1, 1, 1, 0, 1, 1, 0, 0], dtype=bool)
    graph = NeighborGraph(
        n_node=np.array([4, 4], dtype=np.int64),
        edge_index=np.array([[0, 1, 4], [1, 2, 5]], dtype=np.int64),
        edge_vec=np.arange(9, dtype=np.float64).reshape(3, 3),
        edge_mask=np.ones(3, dtype=bool),
    )
    graph = attach_edge_csr(graph, len(node_mask), destination_sorted=True)
    compacted, keep_index = compact_nodes(graph, node_mask)

    np.testing.assert_array_equal(compacted.n_node, [3, 2])
    np.testing.assert_array_equal(keep_index, [0, 1, 2, 4, 5])
    # Frame 1's nodes 4 and 5 sit at 3 and 4 once frame 0's phantom is gone.
    np.testing.assert_array_equal(compacted.edge_index, [[0, 1, 3], [1, 2, 4]])
    np.testing.assert_array_equal(
        frame_id_from_n_node(compacted.n_node), [0, 0, 0, 1, 1]
    )
    # The edge payload is untouched: no edge is dropped, only renumbered.
    np.testing.assert_array_equal(compacted.edge_vec, graph.edge_vec)
    np.testing.assert_array_equal(compacted.edge_mask, graph.edge_mask)

    assert compacted.destination_sorted
    np.testing.assert_array_equal(compacted.destination_row_ptr, [0, 0, 1, 2, 2, 3])
    np.testing.assert_array_equal(compacted.source_row_ptr, [0, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(compacted.destination_order, graph.destination_order)
    np.testing.assert_array_equal(compacted.source_order, graph.source_order)

    # Gathering onto the compact axis and expanding back is the identity on
    # the real nodes and zero on the phantoms.
    values = np.arange(8, dtype=np.float64)[:, None]
    restored = expand_node_values(values[keep_index], keep_index, 8)
    np.testing.assert_array_equal(
        restored.ravel(), [0.0, 1.0, 2.0, 0.0, 4.0, 5.0, 0.0, 0.0]
    )


def test_compact_nodes_refuses_to_drop_a_node_that_carries_an_edge() -> None:
    """Renumbering a node with an edge would silently redirect that edge."""
    graph = NeighborGraph(
        n_node=np.array([3], dtype=np.int64),
        edge_index=np.array([[0], [1]], dtype=np.int64),
        edge_vec=np.zeros((1, 3), dtype=np.float64),
        edge_mask=np.ones(1, dtype=bool),
    )
    with pytest.raises(ValueError, match="still carries an edge"):
        compact_nodes(graph, np.array([1, 0, 1], dtype=bool))


def _ener_model_ragged(sel: list[int]) -> EnergyModel:
    ds = DescrptDPA1(rcut=4.0, rcut_smth=0.5, sel=sel, ntypes=2, attn_layer=0, seed=1)
    ft = InvarFitting("energy", 2, ds.get_dim_out(), 1, mixed_types=True, seed=2)
    return EnergyModel(ds, ft, type_map=["a", "b"])


def test_ragged_energy_reduction() -> None:
    """The isolated third atom belongs to the first frame."""
    out = _ener_model_ragged([30]).call_lower_graph(
        atype=np.array([0, 1, 0, 1, 0]),
        n_node=np.array([3, 2]),
        edge_index=np.array([[1, 0, 4], [0, 1, 3]]),
        edge_vec=np.array([[1.0, 0, 0], [-1.0, 0, 0], [0.5, 0, 0]]),
        edge_mask=np.ones(3, dtype=bool),
    )
    assert out["energy"].shape == (5, 1)
    assert out["energy_redu"].shape == (2, 1)
    np.testing.assert_array_equal(out["mask"], [1] * 5)
    assert np.isfinite(out["energy"]).all()
    expected = [out["energy"][:3].sum(), out["energy"][3:].sum()]
    np.testing.assert_allclose(
        out["energy_redu"][:, 0], expected, rtol=1e-12, atol=1e-12
    )


def test_ragged_frames_independent() -> None:
    """Each frame has the same energy alone and in a ragged batch."""
    model = _ener_model_ragged([200])
    types = [np.array([0, 1, 0]), np.array([1, 0])]
    edges = [np.array([[0, 1, 1, 2], [1, 0, 2, 1]]), np.array([[0, 1], [1, 0]])]
    vectors = [
        np.array([[1.0, 0, 0], [-1.0, 0, 0], [1.5, 0, 0], [-1.5, 0, 0]]),
        np.array([[0.5, 0, 0], [-0.5, 0, 0]]),
    ]

    def energies(
        atype: np.ndarray, counts: list[int], index: np.ndarray, vec: np.ndarray
    ) -> np.ndarray:
        return model.call_lower_graph(
            atype=atype,
            n_node=np.array(counts),
            edge_index=index,
            edge_vec=vec,
            edge_mask=np.ones(len(vec), dtype=bool),
        )["energy_redu"]

    expected = np.concatenate(
        [
            energies(atype, [len(atype)], index, vec)
            for atype, index, vec in zip(types, edges, vectors, strict=True)
        ]
    )
    batch = energies(
        np.concatenate(types),
        [3, 2],
        np.concatenate([edges[0], edges[1] + 3], axis=1),
        np.concatenate(vectors),
    )
    np.testing.assert_allclose(batch, expected, rtol=1e-12, atol=1e-12)


def test_ragged_force_and_source_virial() -> None:
    """The empty middle frame and both padded axes contribute exactly zero."""
    # The last real edge reaches the last physical node. Invalid endpoints
    # on the guard must be masked before accumulation.
    src = np.array([1, 0, 4, 5, 7, 7, 99])
    dst = np.array([0, 1, 3, 4, 6, 7, 77])
    displacement = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0], [0, 4, 0], [9, 9, 9]],
        dtype=np.float64,
    )
    grad = np.array(
        [
            [0.5, 0.2, 0],
            [0.3, 0, 0.1],
            [0, 0, 0.7],
            [0.1, 0, 0],
            [0, 0.2, 0],
            [0, 2.0**60, 0],
            [np.nan, 7, 7],
        ]
    )
    force, atomic, frame = edge_force_virial(
        grad,
        displacement,
        np.stack((src, dst)),
        np.array([True] * 6 + [False]),
        np.array([3, 0, 5]),
        node_capacity=10,
    )
    expected_force = np.zeros((10, 3))
    expected_atomic = np.zeros((10, 3, 3))
    for edge in range(6):
        # A self-image strains with the cell but translates with its owner.
        if src[edge] != dst[edge]:
            expected_force[dst[edge]] += grad[edge]
            expected_force[src[edge]] -= grad[edge]
        expected_atomic[src[edge]] -= np.outer(grad[edge], displacement[edge])
    np.testing.assert_allclose(force, expected_force)
    np.testing.assert_allclose(atomic, expected_atomic)
    expected_frame = np.stack(
        [expected_atomic[:3].sum(0), np.zeros((3, 3)), expected_atomic[3:8].sum(0)]
    )
    np.testing.assert_allclose(frame, expected_frame)


@pytest.mark.parametrize("counts", [[0], [3], [2, 3]])
def test_only_masked_edges(counts: list[int]) -> None:
    """An empty rank and isolated nodes have no response to guard gradients."""
    force, atomic, frame = edge_force_virial(
        np.full((2, 3), 7.0),
        np.full((2, 3), 9.0),
        np.zeros((2, 2), dtype=np.int64),
        np.zeros(2, dtype=np.bool_),
        np.array(counts),
    )
    np.testing.assert_array_equal(force, np.zeros((sum(counts), 3)))
    np.testing.assert_array_equal(atomic, np.zeros((sum(counts), 3, 3)))
    np.testing.assert_array_equal(frame, np.zeros((len(counts), 3, 3)))
