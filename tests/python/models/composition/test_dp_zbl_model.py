# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import tempfile
import unittest

import numpy as np
import torch

from deepmd.execution.bindings.atomic_model import (
    PairTabAtomicModel,
)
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

from ....cases.data.periodic import (
    periodic_geometry,
)
from ....cases.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)
from ....cases.reference.model_predictions import (
    assert_predictions,
)
from ....cases.seed import (
    GLOBAL_SEED,
)
from ...export.export_helpers import (
    check_graph_export,
)
from .terms import (
    learned_term,
)


class TestDPZBLModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = env.DEVICE
        self.type_map = ["O", "H", "B"]

    def _make_model(self, **switch: float) -> DPZBLModel:
        dp_model = learned_term(self.type_map, GLOBAL_SEED)
        zbl_model = PairTabAtomicModel(
            tab_file=SYNTHETIC_THREE_TYPE_TABLE,
            rcut=4.0,
            sel=20,
            type_map=self.type_map,
        )
        return (
            DPZBLModel(
                dp_model,
                zbl_model,
                type_map=self.type_map,
                **({"sw_rmin": 0.2, "sw_rmax": 4.0} | switch),
            )
            .to(self.device)
            .eval()
        )

    def test_switch_force_with_one_neighbor(self) -> None:
        """A single neighbor fixes the soft minimum even for a small decay scale."""
        model = self._make_model(sw_rmin=0.625, sw_rmax=1.625, smin_alpha=0.001)
        assert model.get_dp_atomic_model() is None
        learned, table = model.atomic_model.models
        # At equal widths the table determines the switch. The learned term
        # has no neighbors and the third atom is isolated in both terms.
        learned.reinit_pair_exclude([(0, 1)])
        coord = torch.zeros(
            (1, 3, 3), device=self.device, dtype=env.GLOBAL_PT_FLOAT_PRECISION
        )
        coord[0, :, 0] = coord.new_tensor([0.0, 1.125, 6.0])
        atype = torch.tensor([[0, 1, 2]], device=self.device)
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

    def test_frozen_open_and_periodic_predictions(self) -> None:
        from deepmd.export.serialization import (
            export_model_record,
        )
        from deepmd.infer import (
            DeepPot,
        )

        model = self._make_model()
        # Only the first two atoms acquire an image neighbor within 4 Å.
        coord = np.array([[[0.5, 1, 1], [11.5, 1, 1], [5, 6, 6], [6, 6, 6], [7, 7, 6]]])
        atype = np.array([[0, 0, 1, 1, 2]], dtype=np.int64)
        xyz = torch.as_tensor(coord, device=self.device)
        types = torch.as_tensor(atype, device=self.device)
        periodic = torch.eye(3, dtype=xyz.dtype, device=self.device).reshape(1, 9) * 12
        keys = ("energy", "force", "virial", "atom_energy", "atom_virial")
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        path = os.path.join(tmp, "zbl.pt2")
        export_model_record(path, {"model": model.serialize()}, do_atomic_virial=True)
        with DeepPot(path, auto_batch_size=False) as frozen:
            energies = []
            for cell in (None, periodic):
                with self.subTest(periodic=cell is not None):
                    box = cell.cpu().numpy() if cell is not None else None
                    expected = model(xyz, types, cell, do_atomic_virial=True)
                    assert_predictions(
                        "zbl-open" if cell is None else "zbl-periodic",
                        {key: expected[key] for key in ("energy", "atom_energy")},
                        rtol=1e-7,
                        atol=1e-8,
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
                    energies.append(result[0])
            self.assertFalse(np.allclose(*energies))

    def test_graph_export(self) -> None:
        model = self._make_model()

        coord, atype, box = periodic_geometry([0, 0, 1, 1, 2], self.device)
        box = box.reshape(1, 9)
        check_graph_export(
            model,
            coord,
            atype,
            box,
            do_atomic_virial=True,
            output_keys=("energy", "atom_energy", "force", "virial", "atom_virial"),
        )


if __name__ == "__main__":
    unittest.main()
