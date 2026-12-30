# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)

from .....common.dpmodel.graph_cases import (
    FixedNeighbors,
)
from .....seed import (
    GLOBAL_SEED,
)


class AtomicModelTestCase:
    """Common test case for atomic model."""

    expected_type_map: list[str]
    """Expected type map."""
    expected_rcut: float
    """Expected cut-off radius."""
    expected_dim_fparam: int
    """Expected number (dimension) of frame parameters."""
    expected_dim_aparam: int
    """Expected number (dimension) of atomic parameters."""
    expected_sel_type: list[int]
    """Expected selected atom types."""
    expected_aparam_nall: bool
    """Expected shape of atomic parameters."""
    expected_sel: list[int]
    """Expected number of neighbors."""
    expected_has_message_passing: bool
    """Expected whether having message passing."""
    forward_wrapper: Callable[[Any], Any]
    """Class wrapper for forward method."""

    def test_metadata(self) -> None:
        """Model metadata survives serialization."""
        for module in self.modules_to_test:
            self.assertEqual(module.get_type_map(), self.expected_type_map)
            self.assertAlmostEqual(module.get_rcut(), self.expected_rcut)
            self.assertEqual(module.get_dim_fparam(), self.expected_dim_fparam)
            self.assertEqual(module.get_dim_aparam(), self.expected_dim_aparam)
            self.assertEqual(module.get_sel_type(), self.expected_sel_type)
            self.assertEqual(module.is_aparam_nall(), self.expected_aparam_nall)
            self.assertEqual(module.get_nnei(), sum(self.expected_sel))
            self.assertEqual(module.get_ntypes(), len(self.expected_type_map))
            self.assertEqual(
                module.has_message_passing(), self.expected_has_message_passing
            )

    def test_forward(self) -> None:
        """Test forward."""
        nf = 1
        rng = np.random.default_rng(GLOBAL_SEED)
        coord = np.array(
            [
                [0, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.float64,
        ).reshape([nf, -1])
        atype = np.array([0, 0, 1], dtype=int).reshape([nf, -1])
        cell = 6.0 * np.eye(3).reshape([nf, 9])
        coord_ext, atype_ext, mapping, nlist = extend_input_and_build_neighbor_list(
            coord,
            atype,
            self.expected_rcut,
            self.expected_sel,
            mixed_types=self.module.mixed_types(),
            box=cell,
        )
        conditions = {}
        if self.module.get_dim_aparam() > 0:
            conditions["aparam"] = self.convert_from_numpy(
                rng.random([atype.size, self.module.get_dim_aparam()])
            )
        if self.module.get_dim_fparam() > 0:
            conditions["fparam"] = self.convert_from_numpy(
                rng.random([nf, self.module.get_dim_fparam()])
            )
        neighbors = FixedNeighbors(coord_ext, atype_ext, nlist, mapping)
        graph, types = neighbors.graph(self.module, self.convert_from_numpy)
        result, restored = (
            {
                key: self.convert_to_numpy(value)
                for key, value in module.forward_common_atomic_graph(
                    graph, types, **conditions
                ).items()
            }
            for module in self.modules_to_test
        )
        self._assert_predictions(result, restored)
        selected = self.expected_sel_type or range(len(self.expected_type_map))
        mask = np.isin(atype.ravel(), selected)
        np.testing.assert_array_equal(result["mask"], mask)
        for value in result.values():
            self.assertEqual(value.shape[0], atype.size)
            np.testing.assert_array_equal(value[~mask], 0)
