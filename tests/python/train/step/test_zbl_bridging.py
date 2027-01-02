# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from contextlib import (
    closing,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch

from deepmd.config.task_names import (
    DEFAULT_TASK_KEY,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    LinearEnergyModel,
)
from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    ContactClamp,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.compositions.bridging import (
    RCUT,
    ZBL_CONFIG,
)
from tests.cases.data.paths import (
    NIO_SINGLE,
)
from tests.cases.training.config import (
    _make_config,
)

if TYPE_CHECKING:
    import pytest


def test_training_records_shortest_contacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(
        NIO_SINGLE,
        NIO_SINGLE,
        numb_steps=2,
        model={**ZBL_CONFIG, "bridging_support": 1},
    )
    config["training"]["disp_freq"] = 1
    config = resolve_training(config)[0]

    monkeypatch.chdir(tmp_path)
    with closing(Trainer(config)) as trainer:
        task = trainer.tasks[DEFAULT_TASK_KEY]
        model = task.model
        assert type(model) is LinearEnergyModel
        # Start the edges, and the covalent start that caps them, above
        # every contact of the frame, so that the training steps have to
        # lower them to the shortest contacts.
        clamp = model.atomic_model.models[0].descriptor.contact_clamp
        high = np.ones((3, 3))
        high[:2, :2] = 10.0
        with torch.no_grad():
            clamp.start.copy_(torch.as_tensor(high, dtype=clamp.start.dtype))
            clamp.edges.copy_(clamp.start)
        for step in range(2):
            result = trainer.train_step(task, step)
            assert result.step_applied
            rmse = result.display_metrics()["rmse"]
            assert torch.isfinite(rmse) and rmse > 0, f"invalid loss at step {step}"
    system = Path(NIO_SINGLE)
    coord = np.load(system / "set.000" / "coord.npy")
    box = np.load(system / "set.000" / "box.npy")
    atype = np.loadtxt(system / "type.raw", dtype=np.int64)
    np.testing.assert_allclose(
        clamp.edges.cpu().numpy()[:2, :2],
        _shortest_contacts(coord.reshape(-1, 3), atype, box.reshape(3, 3), RCUT),
        rtol=0.0,
        atol=1e-10,
    )


def _shortest_contacts(
    coord: np.ndarray, atype: np.ndarray, cell: np.ndarray, rcut: float
) -> np.ndarray:
    """Shortest periodic contact of every pair of types within the cutoff.

    Brute force over the lattice images, independent of the neighbor graph:
    the image range suffices for a cell whose heights exceed half the cutoff.

    Parameters
    ----------
    coord : np.ndarray
        Atomic coordinates with shape (N, 3) in Å.
    atype : np.ndarray
        Atom types with shape (N,).
    cell : np.ndarray
        Cell vectors as rows with shape (3, 3) in Å.
    rcut : float
        Cutoff radius in Å.

    Returns
    -------
    np.ndarray
        Symmetric matrix of shortest distances in Å with shape (T, T), ``inf``
        for a pair of types with no contact.
    """
    ntypes = int(atype.max()) + 1
    shortest = np.full((ntypes, ntypes), np.inf)
    shifts = np.array(
        [(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)]
    )
    offsets = shifts @ cell
    for i in range(len(atype)):
        for j in range(len(atype)):
            distance = np.linalg.norm(coord[j] + offsets - coord[i], axis=-1)
            distance = distance[(distance > 1e-8) & (distance < rcut)]
            if distance.size:
                pair = sorted((int(atype[i]), int(atype[j])))
                shortest[pair[0], pair[1]] = min(
                    shortest[pair[0], pair[1]], distance.min()
                )
                shortest[pair[1], pair[0]] = shortest[pair[0], pair[1]]
    return shortest


TYPE_MAP = ["O", "H", "Si"]


class TestTorchClamp:
    """The contact clamp updates its Torch buffers in place."""

    @staticmethod
    def _clamp(support: int = 3) -> ContactClamp:
        return ContactClamp(TYPE_MAP, inner=0.75, support=support).to("cpu")

    def test_synchronization_without_a_process_group_is_a_no_op(self) -> None:
        import torch

        from deepmd.train.session.parallel import (
            synchronize_contact_edges,
        )

        clamp = self._clamp(support=1)
        start = clamp.edges.clone()
        index = torch.zeros(1, dtype=torch.int64)
        distance = torch.tensor([0.5], dtype=torch.float64)
        clamp.observe(distance, index, index, index == 0, index)
        contacts, edges = clamp.contacts.clone(), clamp.edges.clone()
        assert contacts[0, 0, 0] == edges[0, 0] == 0.5 < start[0, 0]
        synchronize_contact_edges([clamp])
        torch.testing.assert_close(clamp.contacts, contacts, rtol=0, atol=0)
        torch.testing.assert_close(clamp.edges, edges, rtol=0, atol=0)
