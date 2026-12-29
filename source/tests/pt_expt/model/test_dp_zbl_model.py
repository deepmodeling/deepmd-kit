# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import tempfile
import unittest

import numpy as np
import torch

from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.descriptor import DescrptDPA1 as DPDescrptDPA1
from deepmd.dpmodel.fitting import InvarFitting as DPInvarFitting
from deepmd.dpmodel.model.dp_zbl_model import DPZBLModel as DPDPZBLModel
from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)
from deepmd.pt_expt.model import (
    DPZBLModel,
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

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
TAB_FILE = os.path.join(
    TESTS_DIR,
    "pt",
    "model",
    "water",
    "data",
    "zbl_tab_potential",
    "H2O_tab_potential.txt",
)


class TestDPZBLModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = env.DEVICE
        self.natoms = 5
        self.rcut = 4.0
        self.rcut_smth = 0.5
        self.sel = 20
        self.nt = 3
        self.type_map = ["O", "H", "B"]

        generator = torch.Generator(device=self.device).manual_seed(GLOBAL_SEED)
        cell = torch.rand(
            [3, 3], dtype=torch.float64, device=self.device, generator=generator
        )
        cell = (cell + cell.T) + 5.0 * torch.eye(3, device=self.device)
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
            [[0, 0, 1, 1, 2]], dtype=torch.int64, device=self.device
        )

    def _make_dp_model(self):
        ds = DPDescrptDPA1(
            rcut_smth=self.rcut_smth,
            rcut=self.rcut,
            sel=self.sel,
            ntypes=self.nt,
            neuron=[3, 6],
            axis_neuron=2,
            attn=4,
            attn_layer=2,
            attn_dotr=True,
            attn_mask=False,
            activation_function="tanh",
            set_davg_zero=True,
            type_one_side=True,
            seed=GLOBAL_SEED,
        )
        ft = DPInvarFitting(
            "energy",
            self.nt,
            ds.get_dim_out(),
            1,
            mixed_types=ds.mixed_types(),
            seed=GLOBAL_SEED,
        )
        dp_model = DPAtomicModel(ds, ft, type_map=self.type_map)
        zbl_model = PairTabAtomicModel(
            tab_file=TAB_FILE,
            rcut=self.rcut,
            sel=self.sel,
            type_map=self.type_map,
        )
        return DPDPZBLModel(
            dp_model,
            zbl_model,
            sw_rmin=0.2,
            sw_rmax=4.0,
            type_map=self.type_map,
        )

    def _prepare_lower_inputs(self):
        coord_np = self.coord.detach().cpu().numpy()
        atype_np = self.atype.detach().cpu().numpy()
        cell_np = self.cell.reshape(1, 9).detach().cpu().numpy()
        coord_normalized = normalize_coord(
            coord_np.reshape(1, self.natoms, 3),
            cell_np.reshape(1, 3, 3),
        )
        extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
            coord_normalized, atype_np, cell_np, self.rcut
        )
        nlist = build_neighbor_list(
            extended_coord,
            extended_atype,
            self.natoms,
            self.rcut,
            [self.sel],
            distinguish_types=False,
        )
        extended_coord = extended_coord.reshape(1, -1, 3)
        return (
            torch.tensor(extended_coord, dtype=torch.float64, device=self.device),
            torch.tensor(extended_atype, dtype=torch.int64, device=self.device),
            torch.tensor(nlist, dtype=torch.int64, device=self.device),
            torch.tensor(mapping, dtype=torch.int64, device=self.device),
        )

    def test_switch_force_with_one_neighbor(self) -> None:
        """A single neighbor fixes the soft minimum even for a small decay scale."""
        data = self._make_dp_model().serialize()
        data.update(sw_rmin=0.625, sw_rmax=1.625, smin_alpha=0.001)
        model = DPZBLModel.deserialize(data).to(self.device).eval()
        learned, table = model.atomic_model.models
        # At equal widths the table determines the switch. The learned term
        # has no neighbors and the third atom is isolated in both terms.
        learned.reinit_pair_exclude([(0, 1)])
        coord = self.coord.new_zeros((1, 3, 3))
        coord[0, :, 0] = coord.new_tensor([0.0, 1.125, 6.0])
        coord.requires_grad_(True)
        atype = self.atype.new_tensor([[0, 1, 2]])
        dp, tab = (
            EnergyModel(atomic_model_=child).eval()(
                coord, atype, neighbor_list=DefaultNeighborList()
            )
            for child in (learned, table)
        )
        # At the midpoint the switch is 1/2 and its slope is -15/(8 Δr).
        expected = dp["atom_energy"].to(tab["atom_energy"]).clone()
        delta = tab["atom_energy"][:, :2] - expected[:, :2]
        expected[:, :2] += 0.5 * delta
        force = 0.5 * (dp["force"] + tab["force"])
        correction = -15.0 / 8.0 * delta.sum()
        force[0, 0, 0] += correction
        force[0, 1, 0] -= correction
        actual = model(coord, atype)
        torch.testing.assert_close(actual["atom_energy"], expected)
        torch.testing.assert_close(actual["force"], force)

        # A narrow switch in float32 leaves no ZBL contribution above rmax.
        model.atomic_model.sw_rmin = 1.0
        model.atomic_model.sw_rmax = 1.000001
        nlist = atype.new_tensor([[[1], [0], [-1]]])
        atomic = model.atomic_model.forward_common_atomic(coord.float(), atype, nlist)
        torch.testing.assert_close(atomic["energy"], dp["atom_energy"].to(expected))

    def test_frozen_with_and_without_ghosts(self) -> None:
        from deepmd.infer import (
            DeepPot,
        )
        from deepmd.pt_expt.export.serialization import (
            deserialize_to_file,
        )

        model = self._make_dp_model()
        eager = DPZBLModel.deserialize(model.serialize()).to(self.device).eval()
        coord = self.coord.clone().requires_grad_(True)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "zbl.pt2")
            deserialize_to_file(path, {"model": model.serialize()}, lower_kind="nlist")
            frozen = DeepPot(path, auto_batch_size=False)
            extended, _, _, _ = self._prepare_lower_inputs()
            self.assertGreater(extended.shape[1], self.natoms)
            for cell in (None, self.cell.reshape(1, 9)):
                with self.subTest(periodic=cell is not None):
                    expected = eager(coord, self.atype, cell)
                    result = frozen.eval(
                        coord.detach().cpu().numpy(),
                        cell.cpu().numpy() if cell is not None else None,
                        self.atype[0].cpu().numpy(),
                    )
                    for value, key in zip(
                        result, ("energy", "force", "virial"), strict=True
                    ):
                        reference = (
                            expected[key].detach().cpu().numpy().reshape(value.shape)
                        )
                        np.testing.assert_allclose(
                            value, reference, rtol=1e-7, atol=1e-8
                        )

    def test_nlist_export(self) -> None:
        md_dp = self._make_dp_model()
        md_pt = DPZBLModel.deserialize(md_dp.serialize()).to(self.device)
        md_pt.eval()

        check_nlist_export(
            md_pt,
            *self._prepare_lower_inputs(),
            output_keys=("energy", "energy_redu"),
        )


if __name__ == "__main__":
    unittest.main()
