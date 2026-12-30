# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np

from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)

from ...cases.data.graphs import (
    FixedNeighbors,
)
from ...cases.seed import (
    GLOBAL_SEED,
)
from .module import (
    ModelMetadata,
)


class AtomicModelTestCase(ModelMetadata):
    """Check the atomic outputs before and after serialization."""

    def test_metadata(self) -> None:
        for module in (self.module, self.restored):
            self.assert_metadata(module)

    def test_forward(self) -> None:
        """Restore all graph outputs and mask the excluded atoms exactly."""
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
        result = self.assert_round_trip(
            graph, types, restored=self.restored, **conditions
        )
        selected = self.expected_sel_type or range(len(self.expected_type_map))
        mask = np.isin(atype.ravel(), selected)
        np.testing.assert_array_equal(result["mask"], mask)
        for value in result.values():
            self.assertEqual(value.shape[0], atype.size)
            np.testing.assert_array_equal(value[~mask], 0)
