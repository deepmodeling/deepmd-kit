# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare dense RepFlow halo exchange against local image gathering."""

from __future__ import (
    annotations,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa3 import (
    RepFlowArgs,
)
from deepmd.pt_expt.descriptor.dpa3 import (
    DescrptDPA3,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...common.test_mixins import (
    TestCaseSingleFrameWithNlist,
    get_tols,
)
from ...seed import (
    GLOBAL_SEED,
)
from ..model.test_export_with_comm import (
    _self_comm_dict,
)


class TestRepflowParallel(TestCaseSingleFrameWithNlist):
    def setup_method(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)
        self.device = env.DEVICE

    def _descriptor(self, use_loc_mapping: bool = False) -> DescrptDPA3:
        nnei = self.nlist.shape[2]
        repflow = RepFlowArgs(
            n_dim=8,
            e_dim=6,
            a_dim=4,
            nlayers=2,
            e_rcut=self.rcut,
            e_rcut_smth=self.rcut_smth,
            e_sel=nnei,
            a_rcut=self.rcut - 0.1,
            a_rcut_smth=self.rcut_smth,
            a_sel=nnei - 1,
            axis_neuron=4,
            update_angle=False,
            update_style="res_residual",
            update_residual_init="const",
            smooth_edge_update=True,
        )

        return DescrptDPA3(
            self.nt,
            repflow=repflow,
            precision="float64",
            seed=GLOBAL_SEED,
            use_loc_mapping=use_loc_mapping,
        ).to(self.device)

    def _inputs(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        coord = torch.tensor(
            self.coord_ext[:1], dtype=torch.float64, device=self.device
        )
        atype = torch.tensor(self.atype_ext[:1], dtype=torch.int64, device=self.device)
        nlist = torch.tensor(self.nlist[:1], dtype=torch.int64, device=self.device)
        mapping = torch.tensor(self.mapping[:1], dtype=torch.int64, device=self.device)
        return coord, atype, nlist, mapping

    @pytest.mark.parametrize("mapping_at_parallel", ["with-mapping", "none-mapping"])
    def test_parallel_matches_default(self, mapping_at_parallel: str) -> None:
        """The owner list suffices even when the local mapping is absent."""
        rng = np.random.default_rng(GLOBAL_SEED)
        _, nloc, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(rng.normal(size=(self.nt, nnei, 4)))
        rtol, atol = get_tols("float64")
        descriptor = self._descriptor()
        descriptor.repflows.mean = torch.tensor(davg, device=self.device)
        descriptor.repflows.stddev = torch.tensor(dstd, device=self.device)

        coord, atype, nlist, mapping = self._inputs()
        expected = descriptor(coord, atype, nlist, mapping)[0]
        owners = torch.tensor(self.mapping[0, nloc:], dtype=torch.int32, device="cpu")
        actual = descriptor(
            coord,
            atype,
            nlist,
            mapping if mapping_at_parallel == "with-mapping" else None,
            comm_dict=_self_comm_dict(owners, nloc),
        )[0]
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

    def test_use_loc_mapping_with_comm_dict_raises(self) -> None:
        """Local indexing must not silently skip the requested exchange."""
        descriptor = self._descriptor(use_loc_mapping=True)
        nloc = self.nlist.shape[1]
        owners = torch.tensor(self.mapping[0, nloc:], dtype=torch.int32, device="cpu")
        with pytest.raises(RuntimeError, match="use_loc_mapping=True"):
            descriptor(*self._inputs(), comm_dict=_self_comm_dict(owners, nloc))

    def test_spin_exchange(self) -> None:
        """Real and virtual ghosts return gradients to their respective owners."""
        block = self._descriptor().repflows
        owners = torch.tensor([1, 0, 1], dtype=torch.int32, device="cpu")
        comm = _self_comm_dict(owners, nlocal=2)
        comm["has_spin"] = torch.ones(1, dtype=torch.int32, device=self.device)
        rows = torch.arange(
            4 * block.n_dim, dtype=torch.float64, device=self.device
        ).reshape(1, 4, block.n_dim)
        rows.requires_grad_()
        actual = block._exchange_ghosts(
            rows, feature_mapping=None, comm_dict=comm, nall=10, nloc=4
        )
        # Two owned real and two owned virtual rows precede the ghost blocks.
        expected = rows[:, [0, 1, 2, 3, 1, 0, 1, 3, 2, 3]]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), rows),
            torch.autograd.grad(expected.square().sum(), rows),
        )
