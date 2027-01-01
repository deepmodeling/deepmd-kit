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

from ...cases.data.periodic import (
    periodic_geometry,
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

        self.coord, self.atype, self.cell = periodic_geometry(
            [0, 0, 0, 1, 1], self.device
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
        """Keep energy, force and virials connected to caller coordinates and cell."""
        md = self._make_model()
        md.eval()
        coord = self.coord.clone().requires_grad_(True)
        cell = self.cell.clone().requires_grad_(True)
        ret = md(coord, self.atype, cell.reshape(1, 9), do_atomic_virial=True)
        self.assertEqual(ret["energy"].shape, (1, 1))
        self.assertEqual(ret["atom_energy"].shape, (1, self.natoms, 1))
        self.assertEqual(ret["force"].shape, (1, self.natoms, 3))
        self.assertEqual(ret["virial"].shape, (1, 9))
        self.assertEqual(ret["atom_virial"].shape, (1, self.natoms, 9))
        dx, dh = torch.autograd.grad(
            ret["energy"].sum(), (coord, cell), retain_graph=True
        )
        torch.testing.assert_close(-dx, ret["force"])
        strain = -dx.mT @ coord - dh.mT @ cell
        torch.testing.assert_close(strain.reshape(1, 9), ret["virial"])
        torch.testing.assert_close(ret["atom_virial"].sum(dim=1), ret["virial"])

        # Differentiable geometry retains exact second-order force, frame-virial
        # and single-hop atomic-virial derivatives without origin dependence.
        atom_w = torch.arange(
            1, self.natoms + 1, device=self.device, dtype=coord.dtype
        )[None, :, None]
        comp_w = torch.arange(1, 10, device=self.device, dtype=coord.dtype)[None, :]
        av_w = atom_w * comp_w[:, None, :]
        gf_c, gf_h = torch.autograd.grad(
            (ret["force"] * atom_w).sum(), (coord, cell), retain_graph=True
        )
        gv_c, gv_h = torch.autograd.grad(
            (ret["virial"] * comp_w).sum(), (coord, cell), retain_graph=True
        )
        gav_c, gav_h = torch.autograd.grad(
            (ret["atom_virial"] * av_w).sum(), (coord, cell), retain_graph=True
        )
        gsum_c, gsum_h = torch.autograd.grad(
            (ret["atom_virial"].sum(dim=1) * comp_w).sum(), (coord, cell)
        )
        torch.testing.assert_close(gsum_c, gv_c)
        torch.testing.assert_close(gsum_h, gv_h)
        torch.testing.assert_close(
            gav_c.sum(dim=1), torch.zeros_like(gav_c[:, 0]), atol=1e-12, rtol=0.0
        )

        # Directional centered finite differences probe every coordinate and
        # cell entry without loosening the physical derivative tolerance.
        gen = torch.Generator(device=self.device).manual_seed(GLOBAL_SEED)
        dc = torch.randn(
            self.coord.shape, dtype=coord.dtype, device=self.device, generator=gen
        )
        dh_dir = torch.randn(
            self.cell.shape, dtype=cell.dtype, device=self.device, generator=gen
        )
        eps = 1e-5
        with torch.no_grad():
            rc_p = md(
                self.coord + eps * dc,
                self.atype,
                self.cell.reshape(1, 9),
                do_atomic_virial=True,
            )
            rc_m = md(
                self.coord - eps * dc,
                self.atype,
                self.cell.reshape(1, 9),
                do_atomic_virial=True,
            )
            rh_p = md(
                self.coord,
                self.atype,
                (self.cell + eps * dh_dir).reshape(1, 9),
                do_atomic_virial=True,
            )
            rh_m = md(
                self.coord,
                self.atype,
                (self.cell - eps * dh_dir).reshape(1, 9),
                do_atomic_virial=True,
            )
        for grad_c, grad_h, key, weight in (
            (gf_c, gf_h, "force", atom_w),
            (gv_c, gv_h, "virial", comp_w),
            (gav_c, gav_h, "atom_virial", av_w),
        ):
            fd_c = ((rc_p[key] - rc_m[key]) * weight).sum() / (2 * eps)
            fd_h = ((rh_p[key] - rh_m[key]) * weight).sum() / (2 * eps)
            torch.testing.assert_close((grad_c * dc).sum(), fd_c, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(
                (grad_h * dh_dir).sum(), fd_h, rtol=1e-6, atol=1e-7
            )

        # In free space, shifting the coordinate origin preserves forward
        # atomic virials as well as their coordinate and parameter gradients.
        shift = torch.tensor(
            [[[100.0, -50.0, 25.0]]], device=self.device, dtype=coord.dtype
        )
        free_c0 = self.coord.clone().requires_grad_(True)
        free_c1 = (self.coord + shift).requires_grad_(True)
        free0 = md(free_c0, self.atype, None, do_atomic_virial=True)
        free1 = md(free_c1, self.atype, None, do_atomic_virial=True)
        torch.testing.assert_close(free1["atom_virial"], free0["atom_virial"])
        (fg0,) = torch.autograd.grad((free0["atom_virial"] * av_w).sum(), free_c0)
        (fg1,) = torch.autograd.grad((free1["atom_virial"] * av_w).sum(), free_c1)
        torch.testing.assert_close(fg1, fg0)
        torch.testing.assert_close(
            fg0.sum(dim=1), torch.zeros_like(fg0[:, 0]), atol=1e-12, rtol=0.0
        )

        md.train()
        params = tuple(p for p in md.parameters() if p.requires_grad)
        tr0 = md(self.coord, self.atype, None, do_atomic_virial=True)
        tr1 = md(self.coord + shift, self.atype, None, do_atomic_virial=True)
        pg0 = torch.autograd.grad(
            (tr0["atom_virial"] * av_w).sum(), params, allow_unused=True
        )
        pg1 = torch.autograd.grad(
            (tr1["atom_virial"] * av_w).sum(), params, allow_unused=True
        )
        self.assertTrue(any(g is not None and g.abs().max() > 0 for g in pg0))
        torch.testing.assert_close(pg1, pg0)
        idx, target_p = max(
            ((i, p) for i, p in enumerate(params) if pg0[i] is not None),
            key=lambda item: item[1].numel(),
        )
        dp = torch.randn(
            target_p.shape, dtype=target_p.dtype, device=self.device, generator=gen
        )
        dp = dp / dp.norm().clamp_min(1.0)
        saved = target_p.detach().clone()
        try:
            with torch.no_grad():
                target_p.copy_(saved + eps * dp)
                pp = md(self.coord, self.atype, None, do_atomic_virial=True)
                target_p.copy_(saved - eps * dp)
                pm = md(self.coord, self.atype, None, do_atomic_virial=True)
        finally:
            with torch.no_grad():
                target_p.copy_(saved)
        fd_p = ((pp["atom_virial"] - pm["atom_virial"]) * av_w).sum() / (2 * eps)
        torch.testing.assert_close((pg0[idx] * dp).sum(), fd_p, rtol=1e-6, atol=1e-7)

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
