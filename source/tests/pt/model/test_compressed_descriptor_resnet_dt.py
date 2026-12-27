# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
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
from deepmd.pt.model.descriptor.se_a import (
    DescrptSeA,
)
from deepmd.pt.model.descriptor.se_r import (
    DescrptSeR,
)
from deepmd.pt.model.descriptor.se_t_tebd import (
    DescrptSeTTebd,
)
from deepmd.pt.utils.env import DEVICE as PT_DEVICE
from deepmd.pt.utils.nlist import build_neighbor_list as build_neighbor_list_pt
from deepmd.pt.utils.nlist import (
    extend_coord_with_ghosts as extend_coord_with_ghosts_pt,
)

from ...common.dpmodel.test_model_compression import (
    eval_one_sided_tabulated_embedding,
)


def _eval_pt_descriptor(
    pt_obj: Any,
    natoms: np.ndarray,
    coords: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray,
    *,
    with_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate a PT descriptor once, optionally returning coordinate gradients."""
    coord = (
        torch.from_numpy(coords)
        .to(PT_DEVICE)
        .reshape(1, -1, 3)
        .requires_grad_(with_grad)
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
    if not with_grad:
        return result, None
    (grad,) = torch.autograd.grad(result.sum(), coord)
    return result, grad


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

    def _assert_compressed_parity(
        self,
        pt_descrpt: Any,
        compress_block: Any,
        *,
        two_sided: bool = False,
        precision: str = "float64",
    ) -> None:
        val_atol = 1e-10 if precision == "float64" else 1e-4
        grad_atol = 1e-9 if precision == "float64" else 1e-4

        if ENABLE_CUSTOMIZED_OP:
            dense_val, dense_grad = _eval_pt_descriptor(
                pt_descrpt,
                self.natoms,
                self.coords,
                self.atype,
                self.box,
                with_grad=True,
            )

        pt_descrpt.enable_compression(0.5, 5, 0.001, 0.01, -1)

        # Verify the stored spline tables directly against the live embedding
        # networks so the test remains non-vacuous even without custom C++ ops.
        self.assertGreater(len(compress_block.compress_data), 0)
        for net, table_t, info_t in zip(
            compress_block.filter_layers.networks,
            compress_block.compress_data,
            compress_block.compress_info,
            strict=True,
        ):
            table = table_t.detach().cpu().numpy()
            info = info_t.detach().cpu().numpy()
            if table.size == 0:
                continue
            lower, upper, tmax, stride0, stride1 = (float(info[k]) for k in range(5))
            if two_sided:
                # Evaluate interior fine-grid midpoints via quintic Horner so
                # value, first-derivative, and second-derivative coefficients
                # (c0..c5) are all exercised even without custom C++ ops.
                n_neg_coarse = round((lower + tmax) / stride1)
                sample_rows = np.array(
                    [n_neg_coarse + 5, n_neg_coarse + 15, n_neg_coarse + 25],
                    dtype=np.int64,
                )
                dx = 0.5 * stride0
                xx = lower + (sample_rows - n_neg_coarse) * stride0 + dx
                coeff = table.reshape(table.shape[0], -1, 6)[sample_rows]
                tab_val = coeff[:, :, 0] + dx * (
                    coeff[:, :, 1]
                    + dx
                    * (
                        coeff[:, :, 2]
                        + dx
                        * (coeff[:, :, 3] + dx * (coeff[:, :, 4] + dx * coeff[:, :, 5]))
                    )
                )
            else:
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
            np.testing.assert_allclose(tab_val, net_val, rtol=0.0, atol=val_atol)

        if ENABLE_CUSTOMIZED_OP:
            comp_val, comp_grad = _eval_pt_descriptor(
                pt_descrpt,
                self.natoms,
                self.coords,
                self.atype,
                self.box,
                with_grad=True,
            )
            assert dense_grad is not None and comp_grad is not None
            torch.testing.assert_close(
                comp_val, dense_val, rtol=val_atol, atol=val_atol
            )
            torch.testing.assert_close(
                comp_grad, dense_grad, rtol=grad_atol, atol=grad_atol
            )

    def test_se_e2_a_resnet_dt_compression(self) -> None:
        for precision in ("float64", "float32"):
            with self.subTest(precision=precision):
                descrpt = DescrptSeA(
                    rcut=self.rcut,
                    rcut_smth=self.rcut_smth,
                    sel=[10, 10],
                    neuron=[4, 4, 8],
                    axis_neuron=2,
                    resnet_dt=True,
                    precision=precision,
                    seed=21,
                )
                self._assert_compressed_parity(
                    descrpt, descrpt.sea, precision=precision
                )
                self.assertTrue(descrpt.compress)

    def test_se_r_resnet_dt_compression(self) -> None:
        descrpt = DescrptSeR(
            rcut=self.rcut,
            rcut_smth=self.rcut_smth,
            sel=[10, 10],
            neuron=[4, 4, 8],
            resnet_dt=True,
            precision="float64",
            seed=21,
        )
        self._assert_compressed_parity(descrpt, descrpt)
        self.assertTrue(descrpt.compress)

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
        self._assert_compressed_parity(descrpt, descrpt.se_atten)
        self.assertTrue(descrpt.se_atten.geo_compress)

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
        self._assert_compressed_parity(descrpt, descrpt.repinit)
        self.assertTrue(descrpt.compress)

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
        self._assert_compressed_parity(descrpt, descrpt.se_ttebd, two_sided=True)
        self.assertTrue(descrpt.se_ttebd.compress)


if __name__ == "__main__":
    unittest.main()
