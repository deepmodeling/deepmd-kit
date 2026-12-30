# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare dense Repformer halo exchange against local image gathering."""

from __future__ import (
    annotations,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.pt_expt.descriptor.dpa2 import (
    DescrptDPA2,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...common.test_mixins import (
    TestCaseSingleFrameWithNlist,
)
from ...seed import (
    GLOBAL_SEED,
)
from ..model.test_export_with_comm import (
    _self_comm_dict,
)


class TestRepformerParallel(TestCaseSingleFrameWithNlist):
    def setup_method(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)
        self.device = env.DEVICE

    @pytest.mark.parametrize("mapping_at_parallel", ["with-mapping", "none-mapping"])
    def test_parallel_matches_default(self, mapping_at_parallel: str) -> None:
        """The owner list suffices even when the local mapping is absent."""
        rng = np.random.default_rng(GLOBAL_SEED)
        _, nloc, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(rng.normal(size=(self.nt, nnei, 4)))
        davg_2 = rng.normal(size=(self.nt, nnei // 2, 4))
        dstd_2 = 0.1 + np.abs(rng.normal(size=(self.nt, nnei // 2, 4)))

        repinit = RepinitArgs(
            rcut=self.rcut,
            rcut_smth=self.rcut_smth,
            nsel=self.sel_mix,
            tebd_input_mode="concat",
            set_davg_zero=True,
        )
        repformer = RepformerArgs(
            rcut=self.rcut / 2,
            rcut_smth=self.rcut_smth,
            nsel=nnei // 2,
            nlayers=2,
            g1_dim=12,
            g2_dim=8,
            axis_neuron=4,
            update_g1_has_conv=True,
            update_g1_has_drrd=True,
            update_g1_has_grrg=True,
            update_g1_has_attn=True,
            update_g2_has_g1g1=True,
            update_g2_has_attn=True,
            update_h2=False,
            attn1_hidden=12,
            attn1_nhead=2,
            attn2_hidden=8,
            attn2_nhead=2,
            attn2_has_gate=False,
            update_style="res_avg",
            set_davg_zero=True,
            use_sqrt_nnei=False,
            g1_out_conv=False,
            g1_out_mlp=False,
        )

        descriptor = DescrptDPA2(
            self.nt,
            repinit=repinit,
            repformer=repformer,
            smooth=True,
            exclude_types=[],
            add_tebd_to_repinit_out=False,
            precision="float64",
            use_econf_tebd=False,
            type_map=None,
            seed=GLOBAL_SEED,
        ).to(self.device)
        # Both runs must use the same dense padding and slot statistics.
        descriptor.disable_graph_lower()
        descriptor.repinit.mean = torch.tensor(davg, device=self.device)
        descriptor.repinit.stddev = torch.tensor(dstd, device=self.device)
        descriptor.repformers.mean = torch.tensor(davg_2, device=self.device)
        descriptor.repformers.stddev = torch.tensor(dstd_2, device=self.device)

        coord = torch.tensor(
            self.coord_ext[:1], dtype=torch.float64, device=self.device
        )
        atype = torch.tensor(self.atype_ext[:1], dtype=torch.int64, device=self.device)
        nlist = torch.tensor(self.nlist[:1], dtype=torch.int64, device=self.device)
        mapping = torch.tensor(self.mapping[:1], dtype=torch.int64, device=self.device)
        expected = descriptor(coord, atype, nlist, mapping)[0]
        owners = torch.tensor(self.mapping[0, nloc:], dtype=torch.int32, device="cpu")
        actual = descriptor(
            coord,
            atype,
            nlist,
            mapping if mapping_at_parallel == "with-mapping" else None,
            comm_dict=_self_comm_dict(owners, nloc),
        )[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-8)
