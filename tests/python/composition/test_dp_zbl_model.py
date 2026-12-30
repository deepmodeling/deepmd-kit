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
from deepmd.execution.bindings.models import (
    DPZBLModel,
    EnergyModel,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.runtime import (
    env,
)

from ...cases.data_files import (
    WATER_TABLE,
)
from ...cases.seed import (
    GLOBAL_SEED,
)
from ..export.export_helpers import (
    check_graph_export,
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

    def _make_dp_model(self) -> DPDPZBLModel:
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
            tab_file=WATER_TABLE,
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

    def test_switch_force_with_one_neighbor(self) -> None:
        """A single neighbor fixes the soft minimum even for a small decay scale."""
        data = self._make_dp_model().serialize()
        data.update(sw_rmin=0.625, sw_rmax=1.625, smin_alpha=0.001)
        model = DPZBLModel.deserialize(data).to(self.device).eval()
        learned, table = model.atomic_model.models
        # At equal widths the table determines the switch. The learned term
        # has no neighbors and the third atom is isolated in both terms.
        learned.reinit_pair_exclude([(0, 1)])
        coord = self.coord.new_zeros((1, 3, 3), dtype=env.GLOBAL_PT_FLOAT_PRECISION)
        coord[0, :, 0] = coord.new_tensor([0.0, 1.125, 6.0])
        atype = self.atype.new_tensor([[0, 1, 2]])
        dp, tab = (
            EnergyModel(atomic_model_=child).eval()(coord, atype)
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

        # Clamping a float32 radius to a narrow interval must leave no ZBL
        # contribution above the upper endpoint.
        model.atomic_model.sw_rmin = 1.0
        model.atomic_model.sw_rmax = 1.000001
        batch = build_batch_graph(model, "dense", coord.float(), atype, None, None)
        atomic = model.atomic_model.forward_common_atomic_graph(
            batch.graph, batch.atype
        )
        torch.testing.assert_close(atomic["energy"], dp["atom_energy"][0].to(expected))

    def test_frozen_with_and_without_ghosts(self) -> None:
        from deepmd.export.serialization import (
            deserialize_to_file,
        )
        from deepmd.infer import (
            DeepPot,
        )

        model = self._make_dp_model()
        eager = DPZBLModel.deserialize(model.serialize()).to(self.device).eval()
        coord = self.coord.cpu().numpy()
        atype = self.atype.cpu().numpy()
        keys = ("energy", "force", "virial", "atom_energy", "atom_virial")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "zbl.pt2")
            deserialize_to_file(
                path, {"model": model.serialize()}, do_atomic_virial=True
            )
            frozen = DeepPot(path, auto_batch_size=False)
            energies = []
            for cell in (None, self.cell.reshape(1, 9)):
                with self.subTest(periodic=cell is not None):
                    box = cell.cpu().numpy() if cell is not None else None
                    reference = model(coord, atype, box)
                    expected = eager(
                        self.coord, self.atype, cell, do_atomic_virial=True
                    )
                    result = frozen.eval(coord, box, atype[0], atomic=True)
                    for key, value in zip(keys, result, strict=True):
                        np.testing.assert_allclose(
                            value,
                            expected[key].detach().cpu().numpy(),
                            rtol=1e-7,
                            atol=1e-8,
                            err_msg=key,
                        )
                        if key in ("atom_energy", "energy"):
                            np.testing.assert_allclose(
                                value, reference[key], rtol=1e-7, atol=1e-8, err_msg=key
                            )
                    energies.append(result[0])
            self.assertFalse(np.allclose(*energies))

    def test_graph_export(self) -> None:
        md_dp = self._make_dp_model()
        md_pt = DPZBLModel.deserialize(md_dp.serialize()).to(self.device)
        md_pt.eval()

        check_graph_export(
            md_pt,
            self.coord,
            self.atype,
            self.cell.reshape(1, 9),
            do_atomic_virial=True,
            output_keys=("energy", "atom_energy", "force", "virial", "atom_virial"),
        )


if __name__ == "__main__":
    unittest.main()
