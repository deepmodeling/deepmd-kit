# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from contextlib import (
    AbstractContextManager,
)
from typing import (
    Any,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.local import (
    exclusions,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    AtomExclusions,
    PairExclusions,
    apply_pair_exclusion_nlist,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    apply_pair_exclusion,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)


def _no_tensor_numpy() -> AbstractContextManager:
    return patch.object(
        torch.Tensor, "numpy", side_effect=TypeError("direct conversion is unavailable")
    )


def test_type_map_change_preserves_device() -> None:
    """A type remap keeps registered masks on the device chosen by the parent."""
    atoms = AtomExclusions(2, [0]).to("meta")
    pairs = PairExclusions(2, [(0, 1)], like=atoms.type_mask)
    atoms.reinit(3, [1])
    pairs.reinit(3, [(1, 2)])
    for mask, size in ((atoms, 3), (pairs, 16)):
        table = mask.state_dict()["type_mask"]
        assert table.shape == (size,)
        assert table.device.type == "meta"


def test_padding_cannot_be_an_excluded_type() -> None:
    atoms = AtomExclusions(2, [0])
    pairs = PairExclusions(2, [(0, 1)])
    for index in (-1, 2):
        with pytest.raises(ValueError, match="Excluded type"):
            atoms.reinit(2, [index])
        with pytest.raises(ValueError, match="Excluded type"):
            pairs.reinit(2, [(0, index)])
    assert atoms.get_exclude_types() == [0]
    assert pairs.ordered_pairs == [(0, 1)]
    assert atoms.type_mask.tolist() == [0, 1]
    assert pairs.table.tolist() == [[1, 0, 1], [0, 1, 1], [1, 1, 1]]

    for row, col in ((0, 1), (2, 2)):
        table = pairs.table.clone()
        table[row, col] = 1 - table[row, col]
        with pytest.raises(ValueError, match="type_mask"):
            pairs.load_state_dict({"type_mask": table.flatten()})


class TestAtomExclusions(unittest.TestCase):
    def test_exclusion_mask(self) -> None:
        nf = 2
        nt = 3
        exclude_types = [0, 2]
        atype = np.array(
            [
                [0, 2, 1, 2, 0, 1, 0],
                [1, 2, 0, 0, 2, 2, 1],
            ],
            dtype=np.int32,
        ).reshape([nf, -1])
        expected_mask = np.array(
            [
                [0, 0, 1, 0, 0, 1, 0],
                [1, 0, 0, 0, 0, 0, 1],
            ]
        ).reshape([nf, -1])
        np.testing.assert_equal(
            exclusions.AtomExclusions(nt, exclude_types)(atype), expected_mask
        )
        des = AtomExclusions(nt, exclude_types=exclude_types)
        assert "type_mask" in des.state_dict()
        mask = des(torch.as_tensor(atype, device=default_device(), dtype=torch.int8))
        np.testing.assert_equal(mask.detach().cpu().numpy(), expected_mask)
        with _no_tensor_numpy():
            numpy_mask = des(atype)
        np.testing.assert_equal(numpy_mask, expected_mask)


class TestPairExclusions(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

    def test_exclusion_mask(self) -> None:
        exclude_types = [[0, 1]]
        expected_mask = np.array(
            [
                [1, 1, 1, 1, 1, 0, 1],
                [1, 1, 1, 1, 1, 0, 1],
                [0, 0, 1, 1, 1, 1, 1],
                [0, 0, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 0, 1],
                [1, 1, 1, 1, 1, 0, 1],
            ]
        ).reshape(self.nf, self.nloc, sum(self.sel))
        reference = exclusions.PairExclusions(self.nt, exclude_types)
        np.testing.assert_equal(reference(self.nlist, self.atype_ext), expected_mask)
        des = PairExclusions(self.nt, exclude_types=exclude_types)
        assert "type_mask" in des.state_dict()
        mask = des(
            torch.as_tensor(self.nlist, device=default_device()),
            torch.as_tensor(self.atype_ext, device=default_device()),
        )
        np.testing.assert_equal(mask.detach().cpu().numpy(), expected_mask)
        with _no_tensor_numpy():
            numpy_mask = des(self.nlist, self.atype_ext)
        np.testing.assert_equal(
            numpy_mask,
            expected_mask,
        )


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_pair_lookup_uses_wide_indices(dtype: type) -> None:
    """Type IDs fit in one byte, but their flattened pair index does not."""
    types = np.array([116, 117], dtype=dtype)
    edges = np.array([[1, 0], [0, 1]])
    mask = exclusions.PairExclusions(118, [(116, 117), (117, 116)])
    assert mask.excluded_pair_count == 2
    np.testing.assert_array_equal(mask.edge_keep_mask(edges, types), [0, 0])
    np.testing.assert_array_equal(mask(edges[:1, :, None], types[None]), [[[0], [0]]])


def test_edge_keep_mask_with_numpy_inputs() -> None:
    des = PairExclusions(2)
    des.load_state_dict(PairExclusions(2, [[1, 0]]).state_dict())
    edge_index = np.array([[0, 1, 2, 3], [1, 0, 2, 1]], dtype=np.int64)
    atype = np.array([0, 1, 0, -4], dtype=np.int32)

    with _no_tensor_numpy():
        numpy_mask = des.edge_keep_mask(edge_index, atype)
    np.testing.assert_equal(numpy_mask, np.array([0, 0, 1, 1], dtype=np.int32))


def _graph(xp: Any) -> NeighborGraph:
    # Edges 0 and 3 are opposite directions of an excluded pair. Edge 4
    # is a guard. Distinct vectors expose incorrect payload permutations.
    return NeighborGraph(
        n_node=xp.asarray([4]),
        edge_index=xp.asarray([[1, 2, 3, 0, 0], [0, 0, 0, 1, 0]]),
        edge_vec=xp.arange(15, dtype=xp.float64).reshape(5, 3),
        edge_mask=xp.asarray([True, True, True, True, False]),
    )


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_edge_mask_and_compaction(backend: str) -> None:
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    graph = attach_edge_csr(_graph(xp), 4)
    types = xp.asarray([0, 1, 0, 0])
    exclusion = PairExclusions(2, [(0, 1)])
    assert apply_pair_exclusion(graph, types, None) is graph
    assert apply_pair_exclusion(graph, types, PairExclusions(2, [])) is graph
    masked = apply_pair_exclusion(graph, types, exclusion)
    np.testing.assert_array_equal(masked.edge_mask, [0, 1, 1, 0, 0])
    repeated = apply_pair_exclusion(masked, types, exclusion)
    np.testing.assert_array_equal(repeated.edge_mask, [0, 1, 1, 0, 0])
    np.testing.assert_array_equal(graph.edge_mask, [1, 1, 1, 1, 0])
    assert masked.edge_index is graph.edge_index
    assert masked.edge_vec is graph.edge_vec
    assert masked.destination_order is masked.destination_row_ptr is None
    assert masked.source_order is masked.source_row_ptr is None
    assert not masked.destination_sorted
    compact = apply_pair_exclusion(graph, types, exclusion, compact=True)
    np.testing.assert_array_equal(compact.edge_index, [[2, 3], [0, 0]])
    np.testing.assert_array_equal(compact.edge_vec, graph.edge_vec[1:3])
    np.testing.assert_array_equal(compact.edge_mask, [1, 1])

    compact = apply_pair_exclusion(graph, xp.zeros_like(types), exclusion, compact=True)
    np.testing.assert_array_equal(compact.edge_mask, [1, 1, 1, 1])


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_exclusion_keeps_slot_and_image_indices(backend: str) -> None:
    """Image 3 changes type between frames. Empty slots keep their position."""
    xp = np if backend == "numpy" else pytest.importorskip("torch")
    rows = xp.asarray([[[1, 2, 3, -1], [0, 3, -1, -1]]] * 2)
    types = xp.asarray([[0, 1, 0, 1], [0, 1, 0, 0]])
    exclude = PairExclusions(2, [(0, 1)])
    assert apply_pair_exclusion_nlist(rows, types, None) is rows
    assert apply_pair_exclusion_nlist(rows, types, PairExclusions(2, [])) is rows
    padded = exclude.call(xp.asarray([[[1], [0], [-1]]]), xp.asarray([[0, 1, -4]]))
    np.testing.assert_array_equal(padded, [[[0], [0], [1]]])
    kept = apply_pair_exclusion_nlist(rows, types, exclude)
    np.testing.assert_array_equal(
        kept,
        [
            [[-1, 2, -1, -1], [-1, 3, -1, -1]],
            [[-1, 2, 3, -1], [-1, -1, -1, -1]],
        ],
    )
    np.testing.assert_array_equal(
        apply_pair_exclusion_nlist(kept, types, exclude), kept
    )
    np.testing.assert_array_equal(
        apply_pair_exclusion_nlist(rows, types, PairExclusions(4, [(2, 3)])), rows
    )
