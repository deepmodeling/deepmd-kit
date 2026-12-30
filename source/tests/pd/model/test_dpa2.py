# SPDX-License-Identifier: LGPL-3.0-or-later
import itertools
import unittest

import numpy as np
import paddle

from deepmd.dpmodel.descriptor.dpa2 import DescrptDPA2 as DPDescrptDPA2
from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.pd.model.descriptor.dpa2 import (
    DescrptDPA2,
)
from deepmd.pd.utils import (
    env,
)
from deepmd.pd.utils.env import (
    PRECISION_DICT,
)

from ...seed import (
    GLOBAL_SEED,
)
from .test_env_mat import (
    TestCaseSingleFrameWithNlist,
)

dtype = env.GLOBAL_PD_FLOAT_PRECISION


class TestDescrptDPA2(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

    def test_consistency(
        self,
    ) -> None:
        rng = np.random.default_rng(100)
        nf, nloc, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = rng.normal(size=(self.nt, nnei, 4))
        davg_2 = rng.normal(size=(self.nt, nnei // 2, 4))
        dstd_2 = rng.normal(size=(self.nt, nnei // 2, 4))
        dstd = 0.1 + np.abs(dstd)
        dstd_2 = 0.1 + np.abs(dstd_2)

        # Vary the G1 input channels independently of type embedding and
        # attention. A separate output MLP needs a DRRD or GRRG input.
        g1_cases = (
            # convolution, DRRD, GRRG, separate output layers
            (True, True, True, True),
            (True, True, True, False),
            (True, False, True, False),
            (True, True, False, True),
            (False, True, False, False),
            (False, False, True, True),
            (True, False, False, False),
            (False, False, False, False),
        )
        embedding_cases = (
            # input mode, electronic configuration, update style, G2 attention
            ("concat", False, "res_avg", True),
            ("concat", True, "res_residual", False),
            ("strip", False, "res_residual", True),
            ("strip", True, "res_avg", False),
            ("concat", True, "res_avg", True),
            ("strip", False, "res_residual", False),
        )
        prec = "float64"
        dtype = PRECISION_DICT[prec]
        rtol, atol = 0.0, 1e-8
        for g1, embedding in itertools.product(g1_cases, embedding_cases):
            conv, drrd, grrg, separate = g1
            mode, econf, style, attention = embedding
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
                update_g1_has_conv=conv,
                update_g1_has_drrd=drrd,
                update_g1_has_grrg=grrg,
                update_g1_has_attn=False,
                update_g2_has_g1g1=False,
                update_g2_has_attn=attention,
                update_h2=False,
                attn1_hidden=20,
                attn1_nhead=2,
                attn2_hidden=10,
                attn2_nhead=2,
                attn2_has_gate=True,
                update_style=style,
                set_davg_zero=True,
                use_sqrt_nnei=separate,
                g1_out_conv=separate,
                g1_out_mlp=separate,
            )

            dd0 = DescrptDPA2(
                self.nt,
                repinit=repinit,
                repformer=repformer,
                smooth=True,
                exclude_types=[],
                add_tebd_to_repinit_out=False,
                precision=prec,
                use_econf_tebd=econf,
                type_map=["O", "H"] if econf else None,
                seed=GLOBAL_SEED,
            ).to(env.DEVICE)

            dd0.repinit.mean = paddle.to_tensor(davg, dtype=dtype).to(device=env.DEVICE)
            dd0.repinit.stddev = paddle.to_tensor(dstd, dtype=dtype).to(
                device=env.DEVICE
            )
            dd0.repformers.mean = paddle.to_tensor(davg_2, dtype=dtype).to(
                device=env.DEVICE
            )
            dd0.repformers.stddev = paddle.to_tensor(dstd_2, dtype=dtype).to(
                device=env.DEVICE
            )
            rd0, _, _, _, _ = dd0(
                paddle.to_tensor(self.coord_ext, dtype=dtype).to(device=env.DEVICE),
                paddle.to_tensor(self.atype_ext, dtype="int64").to(device=env.DEVICE),
                paddle.to_tensor(self.nlist, dtype="int64").to(device=env.DEVICE),
                paddle.to_tensor(self.mapping, dtype="int64").to(device=env.DEVICE),
            )
            # serialization
            dd1 = DescrptDPA2.deserialize(dd0.serialize())
            rd1, _, _, _, _ = dd1(
                paddle.to_tensor(self.coord_ext, dtype=dtype).to(device=env.DEVICE),
                paddle.to_tensor(self.atype_ext, dtype="int64").to(device=env.DEVICE),
                paddle.to_tensor(self.nlist, dtype="int64").to(device=env.DEVICE),
                paddle.to_tensor(self.mapping, dtype="int64").to(device=env.DEVICE),
            )
            np.testing.assert_allclose(
                rd0.detach().cpu().numpy(),
                rd1.detach().cpu().numpy(),
                rtol=rtol,
                atol=atol,
            )
            # dp impl
            dd2 = DPDescrptDPA2.deserialize(dd0.serialize())
            rd2, _, _, _, _ = dd2.call(
                self.coord_ext, self.atype_ext, self.nlist, self.mapping
            )
            np.testing.assert_allclose(
                rd0.detach().cpu().numpy(),
                rd2,
                rtol=rtol,
                atol=atol,
            )

    def test_jit(self) -> None:
        self._run_compiled(backend=None)

    @unittest.skipIf(
        not paddle.device.is_compiled_with_cinn() or not env.CINN,
        "CINN requires an enabled Paddle build with compiler support.",
    )
    def test_cinn_compiler(self) -> None:
        env.enable_prim(True)
        try:
            self._run_compiled(backend="CINN")
        finally:
            env.enable_prim(False)

    def _run_compiled(self, backend: str | None) -> None:
        rng = np.random.default_rng(100)
        nf, nloc, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = rng.normal(size=(self.nt, nnei, 4))
        davg_2 = rng.normal(size=(self.nt, nnei // 2, 4))
        dstd_2 = rng.normal(size=(self.nt, nnei // 2, 4))
        dstd = 0.1 + np.abs(dstd)

        prec = "float32"
        dtype = PRECISION_DICT[prec]
        for mode, style, econf in itertools.product(
            ["concat", "strip"], ["res_avg", "res_residual"], [False, True]
        ):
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
                update_g1_has_conv=True,
                update_g1_has_drrd=True,
                update_g1_has_grrg=True,
                update_g1_has_attn=True,
                update_g2_has_g1g1=True,
                update_g2_has_attn=True,
                update_h2=False,
                attn1_hidden=20,
                attn1_nhead=2,
                attn2_hidden=10,
                attn2_nhead=2,
                attn2_has_gate=True,
                update_style=style,
                set_davg_zero=True,
                use_sqrt_nnei=True,
                g1_out_conv=True,
                g1_out_mlp=True,
            )

            dd0 = DescrptDPA2(
                self.nt,
                repinit=repinit,
                repformer=repformer,
                smooth=True,
                exclude_types=[],
                add_tebd_to_repinit_out=False,
                precision=prec,
                use_econf_tebd=econf,
                type_map=["O", "H"] if econf else None,
                seed=GLOBAL_SEED,
            ).to(env.DEVICE)

            dd0.repinit.mean = paddle.to_tensor(davg, dtype=dtype).to(device=env.DEVICE)
            dd0.repinit.stddev = paddle.to_tensor(dstd, dtype=dtype).to(
                device=env.DEVICE
            )
            dd0.repformers.mean = paddle.to_tensor(davg_2, dtype=dtype).to(
                device=env.DEVICE
            )
            dd0.repformers.stddev = paddle.to_tensor(dstd_2, dtype=dtype).to(
                device=env.DEVICE
            )
            dd0.forward = paddle.jit.to_static(
                dd0.forward, full_graph=True, backend=backend
            )
            dd0(
                paddle.to_tensor(self.coord_ext, dtype=dtype).to(device=env.DEVICE),
                paddle.to_tensor(self.atype_ext, dtype="int64").to(device=env.DEVICE),
                paddle.to_tensor(self.nlist, dtype="int64").to(device=env.DEVICE),
                paddle.to_tensor(self.mapping, dtype="int64").to(device=env.DEVICE),
            )
