# SPDX-License-Identifier: LGPL-3.0-or-later
import itertools
import unittest

import numpy as np
import torch

from deepmd.dpmodel.descriptor.dpa2 import DescrptDPA2 as DPDescrptDPA2
from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.pt.model.descriptor.dpa2 import (
    DescrptDPA2,
)
from deepmd.pt.utils import (
    env,
)

from ...common.test_mixins import (
    TestCaseSingleFrameWithNlist,
)
from ...seed import (
    GLOBAL_SEED,
)


class TestDescrptDPA2(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)
        self.inputs = tuple(
            torch.as_tensor(value, device=env.DEVICE)
            for value in (self.coord_ext, self.atype_ext, self.nlist, self.mapping)
        )

    def _descriptor(
        self,
        mode: str,
        econf: bool,
        style: str,
        **updates: bool,
    ) -> DescrptDPA2:
        nnei = self.nlist.shape[-1]
        repinit = RepinitArgs(
            rcut=self.rcut,
            rcut_smth=self.rcut_smth,
            nsel=self.sel_mix,
            tebd_input_mode=mode,
            set_davg_zero=True,
        )
        repformer = RepformerArgs(
            rcut=self.rcut / 2,
            rcut_smth=self.rcut_smth,
            nsel=nnei // 2,
            nlayers=3,
            g1_dim=20,
            g2_dim=10,
            axis_neuron=4,
            attn1_hidden=20,
            attn1_nhead=2,
            attn2_hidden=10,
            attn2_nhead=2,
            attn2_has_gate=True,
            update_style=style,
            **updates,
        )
        descriptor = DescrptDPA2(
            self.nt,
            repinit=repinit,
            repformer=repformer,
            precision="float64",
            use_econf_tebd=econf,
            type_map=["O", "H"] if econf else None,
            seed=GLOBAL_SEED,
        ).to(env.DEVICE)
        rng = np.random.default_rng(100)
        for block, width in (
            (descriptor.repinit, nnei),
            (descriptor.repformers, nnei // 2),
        ):
            shape = (self.nt, width, 4)
            block.mean = torch.as_tensor(rng.normal(size=shape), device=env.DEVICE)
            block.stddev = torch.as_tensor(
                0.1 + np.abs(rng.normal(size=shape)), device=env.DEVICE
            )
        return descriptor

    def test_consistency(self) -> None:
        # Cover all combinations of the three g1 inputs. Separate output
        # projections require at least one of the two contractions.
        cases = (
            (True, True, True, True, True),
            (True, True, False, False, False),
            (True, False, True, False, True),
            (True, False, False, True, False),
            (False, True, True, False, False),
            (False, True, False, True, True),
            (False, False, True, True, False),
            (False, False, False, False, False),
        )
        embeddings = (("concat", False, "res_avg"), ("strip", True, "res_residual"))
        for inputs, (mode, econf, style) in itertools.product(cases, embeddings):
            conv, drrd, grrg, attn, separate = inputs
            with self.subTest(mode=mode, conv=conv, drrd=drrd, grrg=grrg):
                descriptor = self._descriptor(
                    mode,
                    econf,
                    style,
                    update_g1_has_conv=conv,
                    update_g1_has_drrd=drrd,
                    update_g1_has_grrg=grrg,
                    update_g1_has_attn=False,
                    update_g2_has_g1g1=False,
                    update_g2_has_attn=attn,
                    use_sqrt_nnei=separate,
                    g1_out_conv=separate,
                    g1_out_mlp=separate,
                )
                output = descriptor(*self.inputs)[0].detach().cpu().numpy()
                restored = DescrptDPA2.deserialize(descriptor.serialize())
                reference = DPDescrptDPA2.deserialize(descriptor.serialize())
                np.testing.assert_allclose(
                    output,
                    restored(*self.inputs)[0].detach().cpu().numpy(),
                    rtol=0,
                    atol=1e-8,
                )
                np.testing.assert_allclose(
                    output,
                    reference.call(
                        self.coord_ext, self.atype_ext, self.nlist, self.mapping
                    )[0],
                    rtol=0,
                    atol=1e-8,
                )

    def test_jit(self) -> None:
        for mode, econf, style in itertools.product(
            ("concat", "strip"), (False, True), ("res_avg", "res_residual")
        ):
            torch.jit.script(self._descriptor(mode, econf, style))
