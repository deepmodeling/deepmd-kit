# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import torch

from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)
from deepmd.pt_expt.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.pt_expt.fitting import (
    InvarFitting,
)
from deepmd.pt_expt.model import (
    EnergyModel,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...seed import (
    GLOBAL_SEED,
)
from ..export_helpers import (
    check_nlist_export,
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
        ).to(self.device)
        ft = InvarFitting(
            "energy",
            self.nt,
            ds.get_dim_out(),
            1,
            numb_fparam=numb_fparam,
            numb_aparam=numb_aparam,
            mixed_types=ds.mixed_types(),
            seed=GLOBAL_SEED,
        ).to(self.device)
        return EnergyModel(ds, ft, type_map=self.type_map).to(self.device)

    def test_output_shapes(self) -> None:
        """Test that output shapes are correct."""
        md = self._make_model()
        md.eval()
        coord = self.coord.clone().requires_grad_(True)
        ret = md(coord, self.atype, self.cell.reshape(1, 9))
        self.assertEqual(ret["energy"].shape, (1, 1))
        self.assertEqual(ret["atom_energy"].shape, (1, self.natoms, 1))
        self.assertEqual(ret["force"].shape, (1, self.natoms, 3))
        self.assertEqual(ret["virial"].shape, (1, 9))

    def _prepare_lower_inputs(self):
        """Build extended coords, atype, nlist, mapping as torch tensors."""
        coord_np = self.coord.detach().cpu().numpy()
        atype_np = self.atype.detach().cpu().numpy()
        cell_np = self.cell.reshape(1, 9).detach().cpu().numpy()
        coord_normalized = normalize_coord(
            coord_np.reshape(1, self.natoms, 3),
            cell_np.reshape(1, 3, 3),
        )
        extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
            coord_normalized,
            atype_np,
            cell_np,
            self.rcut,
        )
        nlist = build_neighbor_list(
            extended_coord,
            extended_atype,
            self.natoms,
            self.rcut,
            self.sel,
            distinguish_types=True,
        )
        extended_coord = extended_coord.reshape(1, -1, 3)
        ext_coord = torch.tensor(
            extended_coord,
            dtype=torch.float64,
            device=self.device,
        )
        ext_atype = torch.tensor(
            extended_atype,
            dtype=torch.int64,
            device=self.device,
        )
        nlist_t = torch.tensor(nlist, dtype=torch.int64, device=self.device)
        mapping_t = torch.tensor(mapping, dtype=torch.int64, device=self.device)
        return ext_coord, ext_atype, nlist_t, mapping_t

    def test_nlist_export(self) -> None:
        """Frame and atom parameters remain independent inputs to the dense lower."""
        model = self._make_model(numb_fparam=2, numb_aparam=3).eval()
        inputs = self._prepare_lower_inputs()
        coord = inputs[0].requires_grad_()
        fparam = coord.new_zeros((1, 2))
        aparam = coord.new_zeros((1, self.natoms, 3))
        charge_spin = coord.new_zeros((1, 2))
        modules = check_nlist_export(
            model,
            *inputs,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=True,
            output_keys=(
                "energy_redu",
                "energy_derv_r",
                "energy_derv_c_redu",
                "energy_derv_c",
            ),
        )
        baseline = modules[0](*inputs, fparam, aparam, charge_spin)["energy_redu"]
        for frame, atom in (
            (torch.ones_like(fparam), aparam),
            (fparam, torch.ones_like(aparam)),
            (torch.ones_like(fparam), torch.ones_like(aparam)),
        ):
            eager = model.forward_common_lower(
                *inputs,
                fparam=frame,
                aparam=atom,
                charge_spin=charge_spin,
                do_atomic_virial=True,
            )
            self.assertFalse(torch.allclose(baseline, eager["energy_redu"]))
            for module in modules:
                actual = module(*inputs, frame, atom, charge_spin)
                torch.testing.assert_close(actual, eager, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
