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
        """Model metadata survives serialization and supported JIT conversion."""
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
        ret_lower = []
        aparam = None
        fparam = None
        if self.module.get_dim_aparam() > 0:
            aparam = rng.random([nf, 3, self.module.get_dim_aparam()])
        if self.module.get_dim_fparam() > 0:
            fparam = rng.random([nf, self.module.get_dim_fparam()])
        for module in self.modules_to_test:
            module = self.forward_wrapper(module)
            ret_lower.append(
                module(
                    coord_ext,
                    atype_ext,
                    nlist,
                    mapping=mapping,
                    fparam=fparam,
                    aparam=aparam,
                )
            )
        for kk in ret_lower[0].keys():
            subret = []
            for rr in ret_lower:
                if rr is not None:
                    subret.append(rr[kk])
            if len(subret):
                for ii, rr in enumerate(subret[1:]):
                    if subret[0] is None:
                        assert rr is None
                    else:
                        np.testing.assert_allclose(
                            subret[0], rr, err_msg=f"compare {kk} between 0 and {ii}"
                        )


#  other properties are tested in the model level
