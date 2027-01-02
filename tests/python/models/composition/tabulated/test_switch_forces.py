# SPDX-License-Identifier: LGPL-3.0-or-later
"""Forces and deployment of a learned potential with a tabulated short range."""

import numpy as np
import pytest
import torch

from deepmd import (
    deploy,
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.deploy.freezer import (
    Artifact,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    DPZBLModel,
    EnergyModel,
)
from deepmd.dpmodel.composition.terms.pairtab import (
    PairTabAtomicModel,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.dtypes import (
    interface_dtype,
)
from tests.cases.data.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)
from tests.cases.data.periodic import (
    periodic_geometry,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.models.composition.linear.terms import (
    learned_term,
)
from tests.python.models.outputs.reference.model_predictions import (
    assert_predictions,
)
from tests.support.deployment.artifacts.responses import (
    ENERGY_OUTPUTS,
    assert_energy_response,
)

TYPE_MAP = ["O", "H", "B"]


class TestDPZBLModel:
    device = default_device()

    @classmethod
    def _make_model(cls, **switch: float) -> DPZBLModel:
        dp_model = learned_term(TYPE_MAP, GLOBAL_SEED)
        zbl_model = PairTabAtomicModel(
            tab_file=SYNTHETIC_THREE_TYPE_TABLE,
            rcut=4.0,
            sel=20,
            type_map=TYPE_MAP,
        )
        return (
            DPZBLModel(
                dp_model,
                zbl_model,
                type_map=TYPE_MAP,
                **({"sw_rmin": 0.2, "sw_rmax": 4.0} | switch),
            )
            .to(cls.device)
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
        coord = torch.zeros((1, 3, 3), device=self.device, dtype=interface_dtype(torch))
        coord[0, :, 0] = coord.new_tensor([0.0, 1.125, 6.0])
        atype = torch.tensor([[0, 1, 2]], device=self.device)
        dp, tab = (
            forward_graph(EnergyModel(atomic_model_=child).eval(), coord, atype)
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
        actual = forward_graph(model, coord, atype)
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

    @pytest.fixture(scope="class")
    @classmethod
    def frozen(
        cls, tmp_path_factory: pytest.TempPathFactory
    ) -> tuple[DPZBLModel, Artifact]:
        model = cls._make_model()
        path = tmp_path_factory.mktemp("zbl") / "model.pt2"
        return model, deploy.freeze(model, path)

    def test_frozen_open_and_periodic_predictions(
        self, frozen: tuple[DPZBLModel, Artifact], subtests: pytest.Subtests
    ) -> None:
        model, artifact = frozen
        # Only the first two atoms acquire an image neighbor within 4 Å.
        coord = np.array([[[0.5, 1, 1], [11.5, 1, 1], [5, 6, 6], [6, 6, 6], [7, 7, 6]]])
        atype = np.array([[0, 0, 1, 1, 2]], dtype=np.int64)
        xyz = torch.as_tensor(coord, device=self.device)
        types = torch.as_tensor(atype, device=self.device)
        periodic = torch.eye(3, dtype=xyz.dtype, device=self.device)[None] * 12
        shapes = {
            "energy": (1,),
            "atom_energy": atype.shape,
            "force": coord.shape,
            "virial": (1, 3, 3),
            "atom_virial": (*atype.shape, 3, 3),
        }
        energies = []
        with infer.open_session(artifact.path, device=self.device) as session:
            assert session.type_map == tuple(TYPE_MAP)
            for cell in (None, periodic):
                with subtests.test(periodic=cell is not None):
                    box = cell.cpu().numpy() if cell is not None else None
                    frames = AtomicFrames(coord, atype, pbc=cell is not None, cell=box)
                    expected = forward_graph(
                        model, xyz, types, cell, do_atomic_virial=True
                    )
                    assert_predictions(
                        "zbl-open" if cell is None else "zbl-periodic",
                        {key: expected[key] for key in ("energy", "atom_energy")},
                        rtol=1e-7,
                        atol=1e-8,
                    )
                    result = session.predict(frames, outputs=ENERGY_OUTPUTS)
                    for name in ENERGY_OUTPUTS:
                        reference = expected[name].detach().cpu().numpy()
                        np.testing.assert_allclose(
                            result[name],
                            reference.reshape(shapes[name]),
                            rtol=1e-7,
                            atol=1e-8,
                            err_msg=name,
                        )
                    energies.append(result["energy"])
        assert not np.allclose(*energies)

    def test_graph_export(self, frozen: tuple[DPZBLModel, Artifact]) -> None:
        """Use external candidate rows for a triclinic cell with periodic images."""
        model, artifact = frozen
        coord, atype, box = periodic_geometry([0, 0, 1, 1, 2], self.device)
        frames = AtomicFrames(coord, atype, pbc=True, cell=box)
        evaluate = deploy.load(
            artifact.path,
            request=execution.Request(outputs=ENERGY_OUTPUTS),
            target=execution.Target(self.device, "candidates"),
        )
        offsets, source, shifts = build_candidates(frames, model.get_rcut())
        actual = evaluate(frames, offsets=offsets, source=source, image_shifts=shifts)
        expected = forward_graph(model, coord, atype, box, do_atomic_virial=True)
        assert_energy_response(actual, expected)
