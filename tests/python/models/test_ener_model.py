# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import torch

from deepmd.dpmodel.model import EnergyModel as DPEnergyModel
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.descriptors import (
    DescrptSeA,
)
from deepmd.execution.heads import (
    EnergyFittingNet,
)
from deepmd.execution.runtime import (
    env,
)

from ...cases.seed import (
    GLOBAL_SEED,
)
from ..export.export_helpers import (
    check_graph_export,
)


class TestEnergyModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = env.DEVICE
        self.natoms = 5
        self.rcut = 4.0
        self.rcut_smth = 0.5
        self.sel = [8, 6]
        self.nt = 2
        self.type_map = ["foo", "bar"]

        generator = torch.Generator(device=self.device).manual_seed(GLOBAL_SEED)
        cell = torch.rand(
            [3, 3], dtype=torch.float64, device=self.device, generator=generator
        )
        cell = (cell + cell.T) + 5.0 * torch.eye(3, device=self.device)
        self.cell = cell.unsqueeze(0)  # [1, 3, 3]
        coord = torch.rand(
            [self.natoms, 3],
            dtype=torch.float64,
            device=self.device,
            generator=generator,
        )
        coord = torch.matmul(coord, cell)
        self.coord = coord.unsqueeze(0).to(self.device)  # [1, natoms, 3]
        self.atype = torch.tensor(
            [[0, 0, 0, 1, 1]], dtype=torch.int64, device=self.device
        )

    def _make_model(
        self,
        numb_fparam: int = 0,
        numb_aparam: int = 0,
    ) -> EnergyModel:
        ds = DescrptSeA(
            self.rcut,
            self.rcut_smth,
            self.sel,
            seed=GLOBAL_SEED,
        ).to(self.device)
        ft = EnergyFittingNet(
            self.nt,
            ds.get_dim_out(),
            numb_fparam=numb_fparam,
            numb_aparam=numb_aparam,
            mixed_types=ds.mixed_types(),
            seed=GLOBAL_SEED,
        ).to(self.device)
        return EnergyModel(ds, ft, type_map=self.type_map).to(self.device)

    def test_coordinate_and_strain_gradients(self) -> None:
        """Keep energy connected to the caller's coordinates and cell."""
        md = self._make_model()
        md.eval()
        coord = self.coord.clone().requires_grad_(True)
        cell = self.cell.clone().requires_grad_(True)
        ret = md(coord, self.atype, cell.reshape(1, 9), do_atomic_virial=True)
        self.assertEqual(ret["energy"].shape, (1, 1))
        self.assertEqual(ret["atom_energy"].shape, (1, self.natoms, 1))
        self.assertEqual(ret["force"].shape, (1, self.natoms, 3))
        self.assertEqual(ret["virial"].shape, (1, 9))
        dx, dh = torch.autograd.grad(
            ret["energy"].sum(), (coord, cell), retain_graph=True
        )
        torch.testing.assert_close(-dx, ret["force"])
        strain = -dx.mT @ coord - dh.mT @ cell
        torch.testing.assert_close(strain.reshape(1, 9), ret["virial"])
        weights = torch.arange(self.natoms, device=self.device, dtype=coord.dtype)[
            None, :, None
        ]
        moment = (ret["atom_virial"] * weights).sum()
        (gradient,) = torch.autograd.grad(moment, coord)
        expected = (ret["force"].sum(-1, keepdim=True) * weights).expand_as(coord)
        torch.testing.assert_close(gradient, expected)

    def test_graph_export(self) -> None:
        """Frame and atom parameters vary independently on identical geometries."""
        model = self._make_model(numb_fparam=2, numb_aparam=3).eval()
        coord = self.coord.repeat(4, 1, 1)
        atype = self.atype.repeat(4, 1)
        box = self.cell.reshape(1, 9).repeat(4, 1)
        fparam = coord.new_zeros((4, 2))
        aparam = coord.new_zeros((4, self.natoms, 3))
        fparam[1::2] = 1.0
        aparam[2:] = 1.0
        program, inputs = check_graph_export(
            model,
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=True,
            output_keys=("energy", "atom_energy", "force", "virial", "atom_virial"),
        )
        reference = DPEnergyModel.deserialize(model.serialize())
        expected = reference(
            coord.cpu().numpy(),
            atype.cpu().numpy(),
            box.cpu().numpy(),
            fparam=fparam.cpu().numpy(),
            aparam=aparam.cpu().numpy(),
        )
        result = program(*inputs.args)
        for key in ("energy", "atom_energy"):
            value = torch.as_tensor(expected[key], device=self.device)
            torch.testing.assert_close(
                result[key].reshape_as(value), value, rtol=1e-10, atol=1e-10
            )
        for energy in result["energy"][1:]:
            self.assertFalse(torch.allclose(result["energy"][0], energy))


if __name__ == "__main__":
    unittest.main()
