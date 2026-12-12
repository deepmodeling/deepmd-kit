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
from deepmd.dpmodel.descriptor.se_t_tebd import DescrptSeTTebd as DescrptSeTTebdDP
from deepmd.dpmodel.utils.nlist import build_neighbor_list as build_neighbor_list_dp
from deepmd.dpmodel.utils.nlist import (
    extend_coord_with_ghosts as extend_coord_with_ghosts_dp,
)
from deepmd.pt.cxx_op import (
    ENABLE_CUSTOMIZED_OP,
)
from deepmd.pt.model.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt.model.descriptor.dpa2 import (
    DescrptDPA2,
)
from deepmd.pt.model.descriptor.se_t_tebd import (
    DescrptSeTTebd,
)
from deepmd.pt.utils.env import DEVICE as PT_DEVICE
from deepmd.pt.utils.nlist import build_neighbor_list as build_neighbor_list_pt
from deepmd.pt.utils.nlist import (
    extend_coord_with_ghosts as extend_coord_with_ghosts_pt,
)


def _eval_pt_descriptor(
    pt_obj: Any,
    natoms: np.ndarray,
    coords: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray,
) -> torch.Tensor:
    ext_coords, ext_atype, mapping = extend_coord_with_ghosts_pt(
        torch.from_numpy(coords).to(PT_DEVICE).reshape(1, -1, 3),
        torch.from_numpy(atype).to(PT_DEVICE).reshape(1, -1),
        torch.from_numpy(box).to(PT_DEVICE).reshape(1, 3, 3),
        pt_obj.get_rcut(),
    )
    nlist = build_neighbor_list_pt(
        ext_coords,
        ext_atype,
        int(natoms[0]),
        pt_obj.get_rcut(),
        pt_obj.get_sel(),
        distinguish_types=(not pt_obj.mixed_types()),
    )
    result, _, _, _, _ = pt_obj(ext_coords, ext_atype, nlist, mapping=mapping)
    return result


def _eval_pt_descriptor_with_grad(
    pt_obj: Any,
    natoms: np.ndarray,
    coords: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    coord = (
        torch.from_numpy(coords).to(PT_DEVICE).reshape(1, -1, 3).requires_grad_(True)
    )
    ext_coords, ext_atype, mapping = extend_coord_with_ghosts_pt(
        coord,
        torch.from_numpy(atype).to(PT_DEVICE).reshape(1, -1),
        torch.from_numpy(box).to(PT_DEVICE).reshape(1, 3, 3),
        pt_obj.get_rcut(),
    )
    nlist = build_neighbor_list_pt(
        ext_coords,
        ext_atype,
        int(natoms[0]),
        pt_obj.get_rcut(),
        pt_obj.get_sel(),
        distinguish_types=(not pt_obj.mixed_types()),
    )
    result = pt_obj(ext_coords, ext_atype, nlist, mapping=mapping)[0]
    (grad,) = torch.autograd.grad(result.sum(), coord)
    return result, grad


def _eval_dp_descriptor(
    dp_obj: Any,
    coords: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray,
) -> np.ndarray:
    ext_coords, ext_atype, mapping = extend_coord_with_ghosts_dp(
        coords.reshape(1, -1, 3),
        atype.reshape(1, -1),
        box.reshape(1, 9),
        dp_obj.get_rcut(),
    )
    nlist = build_neighbor_list_dp(
        ext_coords,
        ext_atype,
        coords.size // 3,
        dp_obj.get_rcut(),
        dp_obj.get_sel(),
        distinguish_types=(not dp_obj.mixed_types()),
    )
    return dp_obj.call(ext_coords, ext_atype, nlist, mapping=mapping)[0]


class TestPTCompressedDescriptorResnetDt(unittest.TestCase):
    def setUp(self) -> None:
        self.rcut = 6.0
        self.rcut_smth = 5.5
        self.ntypes = 2
        self.coords = np.array(
            [
                12.83,
                2.56,
                2.18,
                12.09,
                2.87,
                2.74,
                0.25,
                3.32,
                1.68,
                3.36,
                3.00,
                1.81,
                3.51,
                2.51,
                2.60,
                4.27,
                3.22,
                1.56,
            ],
            dtype=np.float64,
        )
        self.atype = np.array([0, 1, 1, 0, 1, 1], dtype=np.int64)
        self.box = np.array(
            [13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0],
            dtype=np.float64,
        )
        self.natoms = np.array([6, 6, 2, 4], dtype=np.int32)

    def _assert_compressed_parity(self, pt_descrpt: Any, dp_cls: Any) -> None:
        dense_out = _eval_pt_descriptor(
            pt_descrpt,
            self.natoms,
            self.coords,
            self.atype,
            self.box,
        )
        if ENABLE_CUSTOMIZED_OP:
            dense_val, dense_grad = _eval_pt_descriptor_with_grad(
                pt_descrpt,
                self.natoms,
                self.coords,
                self.atype,
                self.box,
            )

        pt_descrpt.enable_compression(0.5, 5, 0.001, 0.01, -1)
        serialized = copy.deepcopy(pt_descrpt.serialize())
        dp_compressed = dp_cls.deserialize(serialized)
        dp_out = _eval_dp_descriptor(
            dp_compressed,
            self.coords,
            self.atype,
            self.box,
        )
        np.testing.assert_allclose(
            dp_out,
            dense_out.detach().cpu().numpy(),
            rtol=0.0,
            atol=1e-10,
        )

        if ENABLE_CUSTOMIZED_OP:
            comp_val, comp_grad = _eval_pt_descriptor_with_grad(
                pt_descrpt,
                self.natoms,
                self.coords,
                self.atype,
                self.box,
            )
            torch.testing.assert_close(comp_val, dense_val, rtol=1e-10, atol=1e-10)
            torch.testing.assert_close(comp_grad, dense_grad, rtol=1e-9, atol=1e-9)

    def test_dpa1_resnet_dt_compression(self) -> None:
        descrpt = DescrptDPA1(
            rcut=self.rcut,
            rcut_smth=self.rcut_smth,
            sel=[10],
            ntypes=self.ntypes,
            neuron=[4, 4, 8],
            axis_neuron=2,
            tebd_dim=4,
            tebd_input_mode="strip",
            resnet_dt=True,
            attn=8,
            attn_layer=0,
            precision="float64",
            seed=21,
        )
        self._assert_compressed_parity(descrpt, DescrptDPA1DP)
        self.assertTrue(descrpt.se_atten.geo_compress)
        self.assertGreater(len(descrpt.se_atten.compress_data), 0)

    def test_dpa2_resnet_dt_compression(self) -> None:
        repinit = RepinitArgs(
            rcut=self.rcut,
            rcut_smth=self.rcut_smth,
            nsel=10,
            neuron=[4, 4, 8],
            axis_neuron=2,
            tebd_dim=4,
            tebd_input_mode="strip",
            resnet_dt=True,
        )
        repformer = RepformerArgs(
            rcut=self.rcut - 1.0,
            rcut_smth=self.rcut_smth - 1.0,
            nsel=8,
            nlayers=2,
            g1_dim=8,
            g2_dim=4,
            axis_neuron=2,
        )
        descrpt = DescrptDPA2(
            ntypes=self.ntypes,
            repinit=repinit,
            repformer=repformer,
            precision="float64",
            seed=21,
        )
        self._assert_compressed_parity(descrpt, DescrptDPA2DP)
        self.assertTrue(descrpt.compress)
        self.assertGreater(len(descrpt.repinit.compress_data), 0)

    def test_se_t_tebd_resnet_dt_compression(self) -> None:
        descrpt = DescrptSeTTebd(
            rcut=self.rcut,
            rcut_smth=self.rcut_smth,
            sel=10,
            ntypes=self.ntypes,
            neuron=[4, 4, 8],
            tebd_dim=4,
            tebd_input_mode="strip",
            resnet_dt=True,
            precision="float64",
            seed=21,
        )
        self._assert_compressed_parity(descrpt, DescrptSeTTebdDP)
        self.assertTrue(descrpt.se_ttebd.compress)


if __name__ == "__main__":
    unittest.main()
