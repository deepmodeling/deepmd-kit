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
from deepmd.dpmodel.utils.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.pt.cxx_op import (
    ENABLE_CUSTOMIZED_OP,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt_expt.descriptor.dpa2 import (
    DescrptDPA2,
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
        ret = model(coord, self.atype, self.cell.reshape(1, 9))
        return {k: v.detach().cpu().numpy() for k, v in ret.items()}

    def _eval_dp_descriptor(self, dp_obj: Any) -> np.ndarray:
        coord_np = self.coord.detach().cpu().numpy()
        atype_np = self.atype.detach().cpu().numpy()
        box_np = self.cell.reshape(1, 9).detach().cpu().numpy()
        ext_coords, ext_atype, mapping = extend_coord_with_ghosts(
            coord_np,
            atype_np,
            box_np,
            dp_obj.get_rcut(),
        )
        nlist = build_neighbor_list(
            ext_coords,
            ext_atype,
            self.natoms,
            dp_obj.get_rcut(),
            dp_obj.get_sel(),
            distinguish_types=(not dp_obj.mixed_types()),
        )
        return dp_obj.call(ext_coords, ext_atype, nlist, mapping=mapping)[0]

    def _assert_model_compression(self, ds: Any, dp_cls: Any) -> None:
        ft = EnergyFittingNet(
            self.nt,
            ds.get_dim_out(),
            mixed_types=ds.mixed_types(),
            seed=GLOBAL_SEED,
        ).to(self.device)
        md = EnergyModel(ds, ft, type_map=self.type_map).to(self.device)
        md.min_nbor_dist = 0.5
        ret_ref = self._eval_model(md)
        dp_uncompressed = dp_cls.deserialize(copy.deepcopy(ds.serialize()))
        desc_ref = self._eval_dp_descriptor(dp_uncompressed)

        md.enable_compression(5, 0.001, 0.01, -1)
        self.assertTrue(ds.compress)
        serialized_ds = copy.deepcopy(ds.serialize())
        dp_compressed = dp_cls.deserialize(serialized_ds)
        self.assertTrue(dp_compressed.compress)
        desc_cmp = self._eval_dp_descriptor(dp_compressed)
        np.testing.assert_allclose(desc_cmp, desc_ref, rtol=0.0, atol=1e-10)

        if ENABLE_CUSTOMIZED_OP:
            ret_cmp = self._eval_model(md)
            for key in ("energy", "force", "virial"):
                np.testing.assert_allclose(
                    ret_ref[key],
                    ret_cmp[key],
                    rtol=0.0,
                    atol=1e-8,
                    err_msg=key,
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
        self._assert_model_compression(ds, DescrptDPA1DP)
        self.assertTrue(ds.compress)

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
        self._assert_model_compression(ds, DescrptDPA2DP)
        self.assertTrue(ds.compress)


if __name__ == "__main__":
    unittest.main()
