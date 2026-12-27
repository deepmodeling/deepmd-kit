# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest
from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1DP
from deepmd.dpmodel.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2DP
from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.se_e2_a import DescrptSeA as DescrptSeADP
from deepmd.dpmodel.descriptor.se_r import DescrptSeR as DescrptSeRDP
from deepmd.pt.cxx_op import (
    ENABLE_CUSTOMIZED_OP,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt_expt.descriptor.dpa2 import (
    DescrptDPA2,
)
from deepmd.pt_expt.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.pt_expt.descriptor.se_r import (
    DescrptSeR,
)
from deepmd.pt_expt.fitting import (
    EnergyFittingNet,
)
from deepmd.pt_expt.model import (
    EnergyModel,
)
from deepmd.pt_expt.utils import (
    env,
)

from ...common.dpmodel.test_model_compression import (
    eval_dp_descriptor,
    eval_one_sided_tabulated_embedding,
)
from ...seed import (
    GLOBAL_SEED,
)


class TestPTExptCompressedDescriptorResnetDt(unittest.TestCase):
    def setUp(self) -> None:
        self.device = env.DEVICE
        self.natoms = 5
        self.rcut = 4.0
        self.rcut_smth = 0.5
        self.nt = 2
        self.type_map = ["foo", "bar"]

        generator = torch.Generator(device=self.device).manual_seed(GLOBAL_SEED)
        cell = torch.rand(
            [3, 3],
            dtype=torch.float64,
            device=self.device,
            generator=generator,
        )
        cell = (cell + cell.T) + 5.0 * torch.eye(
            3,
            dtype=torch.float64,
            device=self.device,
        )
        self.cell = cell.unsqueeze(0)
        coord = torch.rand(
            [self.natoms, 3],
            dtype=torch.float64,
            device=self.device,
            generator=generator,
        )
        coord = torch.matmul(coord, cell)
        self.coord = coord.unsqueeze(0).to(self.device)
        self.atype = torch.tensor(
            [[0, 0, 0, 1, 1]],
            dtype=torch.int64,
            device=self.device,
        )

    def _eval_model(self, model: EnergyModel) -> dict[str, np.ndarray]:
        model.eval()
        coord = self.coord.clone().requires_grad_(True)
        cell = self.cell.reshape(1, 9)
        ret = model(coord, self.atype, cell)
        return {k: v.detach().cpu().numpy() for k, v in ret.items()}

    def _assert_model_compression(
        self,
        ds: Any,
        dp_cls: Any,
        embedding_nets: list[Any],
        *,
        dpmodel_tabulated: bool = True,
        precision: str = "float64",
    ) -> None:
        ft = EnergyFittingNet(
            self.nt,
            ds.get_dim_out(),
            mixed_types=ds.mixed_types(),
            precision=precision,
            seed=GLOBAL_SEED,
        ).to(self.device)
        md = EnergyModel(ds, ft, type_map=self.type_map).to(self.device)
        md.min_nbor_dist = 0.5

        coord_np = self.coord.detach().cpu().numpy()
        atype_np = self.atype.detach().cpu().numpy()
        box_np = self.cell.reshape(1, 9).detach().cpu().numpy()
        desc_atol = 1e-10 if precision == "float64" else 1e-4
        model_atol = 1e-8 if precision == "float64" else 1e-3

        if ENABLE_CUSTOMIZED_OP:
            ret_ref = self._eval_model(md)
        if dpmodel_tabulated:
            dp_uncompressed = dp_cls.deserialize(copy.deepcopy(ds.serialize()))
            desc_ref = eval_dp_descriptor(dp_uncompressed, coord_np, atype_np, box_np)

        md.enable_compression(5, 0.001, 0.01, -1)
        self.assertTrue(ds.compress)

        # Directly verify stored spline tables against the live embedding nets
        # (non-vacuous even when dpmodel does not execute tabulated call or
        # when custom C++ ops are unavailable).
        self.assertGreater(len(ds.compress_data), 0)
        for net, table_t, info_t in zip(
            embedding_nets, ds.compress_data, ds.compress_info, strict=True
        ):
            table = table_t.detach().cpu().numpy()
            info = info_t.detach().cpu().numpy()
            if table.size == 0:
                continue
            lower, upper = float(info[0]), float(info[1])
            xx = np.linspace(
                lower + 0.1 * (upper - lower),
                upper - 0.1 * (upper - lower),
                7,
                dtype=table.dtype,
            )
            tab_val = eval_one_sided_tabulated_embedding(table, info, xx)
            with torch.no_grad():
                xx_t = torch.as_tensor(
                    xx[:, None],
                    dtype=table_t.dtype,
                    device=table_t.device,
                )
                net_val = net(xx_t).detach().cpu().numpy()
            np.testing.assert_allclose(tab_val, net_val, rtol=0.0, atol=desc_atol)

        if dpmodel_tabulated:
            serialized_ds = copy.deepcopy(ds.serialize())
            dp_compressed = dp_cls.deserialize(serialized_ds)
            self.assertTrue(dp_compressed.compress)
            desc_cmp = eval_dp_descriptor(dp_compressed, coord_np, atype_np, box_np)
            np.testing.assert_allclose(desc_cmp, desc_ref, rtol=0.0, atol=desc_atol)

        if ENABLE_CUSTOMIZED_OP:
            ret_cmp = self._eval_model(md)
            for key in ("energy", "force", "virial"):
                np.testing.assert_allclose(
                    ret_ref[key],
                    ret_cmp[key],
                    rtol=0.0,
                    atol=model_atol,
                    err_msg=key,
                )

    def test_se_e2_a_resnet_dt_compression(self) -> None:
        for precision in ("float64", "float32"):
            with self.subTest(precision=precision):
                ds = DescrptSeA(
                    rcut=self.rcut,
                    rcut_smth=self.rcut_smth,
                    sel=[8, 6],
                    neuron=[4, 4, 8],
                    axis_neuron=2,
                    resnet_dt=True,
                    precision=precision,
                    seed=GLOBAL_SEED,
                ).to(self.device)
                self._assert_model_compression(
                    ds,
                    DescrptSeADP,
                    [ds.embeddings[i] for i in range(self.nt)],
                    dpmodel_tabulated=True,
                    precision=precision,
                )

    def test_se_r_resnet_dt_compression(self) -> None:
        ds = DescrptSeR(
            rcut=self.rcut,
            rcut_smth=self.rcut_smth,
            sel=[8, 6],
            neuron=[4, 4, 8],
            resnet_dt=True,
            precision="float64",
            seed=GLOBAL_SEED,
        ).to(self.device)
        self._assert_model_compression(
            ds,
            DescrptSeRDP,
            [ds.embeddings[i] for i in range(self.nt)],
            dpmodel_tabulated=True,
        )

    def test_dpa1_resnet_dt_compression(self) -> None:
        ds = DescrptDPA1(
            rcut=self.rcut,
            rcut_smth=self.rcut_smth,
            sel=14,
            ntypes=self.nt,
            neuron=[4, 4, 8],
            axis_neuron=2,
            tebd_dim=4,
            tebd_input_mode="strip",
            resnet_dt=True,
            attn=8,
            attn_layer=0,
            precision="float64",
            seed=GLOBAL_SEED,
        ).to(self.device)
        self._assert_model_compression(
            ds,
            DescrptDPA1DP,
            [ds.se_atten.embeddings[0]],
            dpmodel_tabulated=True,
        )

    def test_dpa2_resnet_dt_compression(self) -> None:
        repinit = RepinitArgs(
            rcut=self.rcut,
            rcut_smth=self.rcut_smth,
            nsel=14,
            neuron=[4, 4, 8],
            axis_neuron=2,
            tebd_dim=4,
            tebd_input_mode="strip",
            resnet_dt=True,
        )
        repformer = RepformerArgs(
            rcut=self.rcut - 0.5,
            rcut_smth=self.rcut_smth,
            nsel=10,
            nlayers=2,
            g1_dim=8,
            g2_dim=4,
            axis_neuron=2,
        )
        ds = DescrptDPA2(
            ntypes=self.nt,
            repinit=repinit,
            repformer=repformer,
            precision="float64",
            seed=GLOBAL_SEED,
        ).to(self.device)
        self._assert_model_compression(
            ds,
            DescrptDPA2DP,
            [ds.repinit.embeddings[0]],
            dpmodel_tabulated=False,
        )


if __name__ == "__main__":
    unittest.main()
