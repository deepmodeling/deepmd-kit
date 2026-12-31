# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from contextlib import (
    AbstractContextManager,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor import (
    exclusions,
)
from deepmd.execution.neighbor.exclude_mask import (
    AtomExcludeMask,
    PairExcludeMask,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)


def _no_tensor_numpy() -> AbstractContextManager:
    return patch.object(
        torch.Tensor, "numpy", side_effect=TypeError("direct conversion is unavailable")
    )


def test_type_map_change_preserves_device() -> None:
    """A type remap keeps registered masks on the device chosen by the parent."""
    atoms = AtomExcludeMask(2, [0]).to("meta")
    pairs = PairExcludeMask(2, [(0, 1)], like=atoms.type_mask)
    atoms.reinit(3, [1])
    pairs.reinit(3, [(1, 2)])
    for mask, size in ((atoms, 3), (pairs, 16)):
        table = mask.state_dict()["type_mask"]
        assert table.shape == (size,)
        assert table.device.type == "meta"


def test_padding_cannot_be_an_excluded_type() -> None:
    atoms = AtomExcludeMask(2, [0])
    pairs = PairExcludeMask(2, [(0, 1)])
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


class TestAtomExcludeMask(unittest.TestCase):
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
            exclusions.AtomExcludeMask(nt, exclude_types)(atype), expected_mask
        )
        des = AtomExcludeMask(nt, exclude_types=exclude_types)
        assert "type_mask" in des.state_dict()
        mask = des(torch.as_tensor(atype, device=env.DEVICE))
        np.testing.assert_equal(mask.detach().cpu().numpy(), expected_mask)
        with _no_tensor_numpy():
            numpy_mask = des(atype)
        np.testing.assert_equal(numpy_mask, expected_mask)


class TestPairExcludeMask(unittest.TestCase, TestCaseSingleFrameWithNlist):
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
        reference = exclusions.PairExcludeMask(self.nt, exclude_types)
        np.testing.assert_equal(reference(self.nlist, self.atype_ext), expected_mask)
        des = PairExcludeMask(self.nt, exclude_types=exclude_types)
        assert "type_mask" in des.state_dict()
        mask = des(
            torch.as_tensor(self.nlist, device=env.DEVICE),
            torch.as_tensor(self.atype_ext, device=env.DEVICE),
        )
        np.testing.assert_equal(mask.detach().cpu().numpy(), expected_mask)
        with _no_tensor_numpy():
            numpy_mask = des(self.nlist, self.atype_ext)
        np.testing.assert_equal(
            numpy_mask,
            expected_mask,
        )


def test_build_edge_exclude_mask_with_numpy_inputs() -> None:
    des = PairExcludeMask(2)
    des.load_state_dict(PairExcludeMask(2, [[1, 0]]).state_dict())
    edge_index = np.array([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=np.int64)
    atype = np.array([0, 1, 0, 0], dtype=np.int32)

    with _no_tensor_numpy():
        numpy_mask = des.build_edge_exclude_mask(edge_index, atype)
    np.testing.assert_equal(numpy_mask, np.array([0, 0, 1, 1], dtype=np.int32))
