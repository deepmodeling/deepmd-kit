# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest

import numpy as np
import torch

from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.utils import (
    env,
)
from deepmd.pt.utils.utils import (
    to_numpy_array,
)

from ...seed import (
    GLOBAL_SEED,
)
from .test_permutation import (
    model_dpa2,
    model_dpa3,
)

dtype = torch.float64


class TestDPAHessianFinite(unittest.TestCase):
    def _build_inputs(self):
        natoms = 5
        cell = 4.0 * torch.eye(3, dtype=dtype, device=env.DEVICE)
        generator = torch.Generator(device=env.DEVICE).manual_seed(GLOBAL_SEED)
        coord = 3.0 * torch.rand(
            [1, natoms, 3], dtype=dtype, device=env.DEVICE, generator=generator
        )
        atype = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.int64, device=env.DEVICE)
        return coord.view(1, natoms * 3), atype, cell.view(1, 9)

    def _assert_hessian_finite(self, model_params):
        model = get_model(copy.deepcopy(model_params)).to(env.DEVICE)
        model.enable_hessian()
        model.requires_hessian("energy")
        coord, atype, cell = self._build_inputs()
        ret = model.forward_common(coord, atype, box=cell)
        hessian = to_numpy_array(ret["energy_derv_r_derv_r"])
        self.assertTrue(np.isfinite(hessian).all())

    def test_dpa2_direct_dist_hessian_is_finite(self):
        model_params = copy.deepcopy(model_dpa2)
        model_params["descriptor"]["repformer"]["direct_dist"] = True
        self._assert_hessian_finite(model_params)

    def test_dpa3_hessian_is_finite(self):
        model_params = copy.deepcopy(model_dpa3)
        model_params["descriptor"]["precision"] = "float64"
        model_params["fitting_net"]["precision"] = "float64"
        self._assert_hessian_finite(model_params)

    def test_dpa3_hessian_uses_frame_charge_spin(self):
        # Identical positions isolate the effect of the electronic state.
        coord = torch.tensor(
            [[[0.0, 0.0, 0.0], [0.96, 0.01, 0.0], [-0.24, 0.93, 0.0]]],
            dtype=dtype,
            device=env.DEVICE,
        ).repeat(2, 1, 1)
        atype = torch.tensor([[0, 1, 1]], device=env.DEVICE).repeat(2, 1)
        charge_spin = torch.tensor(
            [[0.0, 0.0], [1.0, 1.0]], dtype=dtype, device=env.DEVICE
        )
        step = 1.0e-5
        delta = torch.zeros_like(coord)
        delta[:, 1, 0] = step

        for default in (None, [0.0, 0.0]):
            with self.subTest(default=default):
                params = copy.deepcopy(model_dpa3)
                params["descriptor"].update(
                    precision="float64",
                    seed=17,
                    add_chg_spin_ebd=True,
                    default_chg_spin=default,
                )
                params["descriptor"]["repflow"].update(
                    nlayers=1,
                    update_angle=False,
                    n_dim=8,
                    e_dim=6,
                    a_dim=4,
                    e_sel=8,
                    a_sel=4,
                )
                params["fitting_net"].update(precision="float64", neuron=[8, 8])
                model = get_model(params).to(env.DEVICE).eval()
                f_plus = model(coord + delta, atype, charge_spin=charge_spin)["force"]
                f_minus = model(coord - delta, atype, charge_spin=charge_spin)["force"]
                column = -(f_plus - f_minus).reshape(2, -1) / (2 * step)
                self.assertFalse(torch.allclose(column[0], column[1]))

                model.enable_hessian()
                hessian = model(coord, atype, charge_spin=charge_spin)["hessian"]
                torch.testing.assert_close(
                    hessian[:, :, 3], column, rtol=1.0e-6, atol=1.0e-8
                )


if __name__ == "__main__":
    unittest.main()
