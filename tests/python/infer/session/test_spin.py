# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical atom identities, magnetic responses and virtual-site geometry."""

import copy
from dataclasses import (
    replace,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.geometry.spin import (
    build_site_batch,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.compositions.native_spin import (
    build_response_model,
)
from tests.cases.compositions.virtual_spin import (
    SPIN_CONFIG,
    SPIN_DPA3_DATA,
)
from tests.cases.data.water import (
    six_atom_inputs,
    six_atom_spins,
)

OUTPUTS = ("energy", "force", "virial", "atom_energy", "atom_virial", "force_mag")


def test_periodic_site_ties(tmp_path: Path) -> None:
    """The physical image determines priority even when a site crosses a face."""
    config = copy.deepcopy(SPIN_DPA3_DATA)
    config["descriptor"]["repflow"].update(e_sel=2, a_sel=2)
    config["spin"]["virtual_scale"] = [1.0]
    model = build(config).to(default_device()).eval()
    path = tmp_path / "spin.pt"
    checkpoint.write(path, model)

    # At x=2 the last slot is tied between x=1 (an image of virtual
    # site 0) and x=3 (local virtual site 2). Moving the first owner by
    # one cell preserves the tie. A smaller displacement breaks it.
    coord = torch.zeros((9, 3, 3), dtype=torch.float64, device=default_device())
    coord[:3, :, 0] = coord.new_tensor(
        [[31.5, 2, 4], [-0.5, 2, 4], [-0.5 + 2**-23, 2, 4]]
    )
    spin = torch.zeros_like(coord)
    spin[:3] = coord.new_tensor([[1.5, 0, 0], [0, 0.5, 0], [-1, 0, 0]])
    box = (32 * torch.eye(3, device=default_device(), dtype=coord.dtype)).repeat(
        len(coord), 1, 1
    )
    # The image of atom 2 in shell 1 precedes atom 0 in shell 2 at
    # distance 2.5. The virtual site of atom 2 retains the same image
    # priority for both directions of the center's spin.
    coord[3:6] = coord.new_tensor([[31.5, 31, 0], [1, 1, 0], [30.5, 1, 0]])
    spin[3:6, :, 2] = 0.5
    coord[4:6, 2, 2] = 0.5
    spin[4:6, 2, 2] = -0.5
    spin[4:6, 1] = coord.new_tensor([[0.25, 0, 0], [-0.25, 0, 0]])
    # The left-handed cell has four tied self-images. An integer shift
    # in a skew cell must leave the owner on the same primary-cell face.
    coord[6, :, 2] = coord.new_tensor([1, 6, 11])
    spin[6] = coord.new_tensor([0, 0, 0.5])
    box[6] = coord.new_tensor([[0, 3, 0], [3, 0, 0], [0, 0, 16]])
    coord[7:, :, 0] = coord.new_tensor([0, 2, 4])
    spin[7:] = spin[0]
    spin[7:, 0, 0] = 1.0
    box[7:] = coord.new_tensor([[26, 2, -3], [1, 23, 0], [1, -8, 12]])
    coord[8, 0] = box[8, 1]
    types = torch.zeros(coord.shape[:2], dtype=torch.long, device=default_device())
    graph = build_site_batch(model, coord, types, spin, box, None).graph
    src, dst = graph.edge_index
    for frame, last in enumerate([5, 5, 3, 2, 5, 5]):
        base = 6 * frame
        assert src[dst == base + 1].tolist() == [base + 4, base + last]
    torch.testing.assert_close(
        graph.edge_vec[dst == 36][1], coord.new_tensor([0, -3, 0])
    )
    for base in (42, 48):
        assert src[dst == base + 1].tolist() == [base + 4, base + 3]

    expected = forward_graph(
        model, coord, types, spin=spin, box=box, do_atomic_virial=True
    )
    frames = AtomicFrames(
        coord.float().cpu().numpy(),
        [0, 0, 0],
        pbc=True,
        cell=box.cpu().numpy(),
        conditions={"spin": spin.cpu().numpy()},
    )
    for skin in (0.0, 0.25):
        with infer.open_session(path, neighbor_skin=skin) as session:
            actual = session.predict(frames, outputs=OUTPUTS)
        for key, value in actual.items():
            reference = expected[key].detach().cpu().numpy().reshape(value.shape)
            np.testing.assert_allclose(value, reference, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            actual["atom_virial"].sum(1), actual["virial"], atol=1e-10
        )


@pytest.mark.parametrize("native", [False, True])
def test_magnetic_checkpoint(
    native: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A different cell, permutation and moment in the tail must reach the model."""
    config = copy.deepcopy(SPIN_CONFIG)
    config["fitting_net"].update(numb_fparam=1, default_fparam=[0.5], numb_aparam=2)
    model = build_response_model() if native else build(config).eval()
    path = tmp_path / "spin.pt"
    checkpoint.write(path, model)
    coords, box, atom_types = six_atom_inputs()
    positions = coords.reshape(-1, 3)
    moments = six_atom_spins().reshape(-1, 3)
    types = np.asarray(atom_types)
    cell = box.reshape(3, 3)
    order = np.roll(np.arange(types.size), 1)
    shifted = positions[order].copy()
    shifted[0, 0] += 0.05
    conditions = {"spin": np.stack([moments, moments[order] * 0.8])}
    if not native:
        parameters = np.linspace(0.0, 0.5, 2 * types.size).reshape(-1, 2)
        conditions["aparam"] = np.stack([parameters, parameters[order]])
    frames = AtomicFrames(
        np.stack([positions, shifted]),
        np.stack([types, types[order]]),
        pbc=True,
        cell=np.stack([cell, cell * 1.1]),
        conditions=conditions,
    )
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", str(types.size))
    with infer.open_session(path) as session, infer.open_session(model) as live:
        expected = live.predict(frames, outputs=OUTPUTS, batch_size=2)
        actual = session.predict(frames, outputs=OUTPUTS)
        for name in OUTPUTS:
            np.testing.assert_allclose(
                actual[name], expected[name], rtol=1e-9, atol=1e-10, equal_nan=False
            )
        np.testing.assert_array_equal(actual.valid("force_mag"), frames.atom_types == 0)
        assert not np.allclose(actual["energy"][0], actual["energy"][1])
        without_spin = {k: v for k, v in conditions.items() if k != "spin"}
        with pytest.raises(ValueError, match="spin"):
            session.predict(
                replace(frames, conditions=without_spin), outputs=("energy",)
            )
        if not native:
            with pytest.raises(ValueError, match="aparam"):
                session.predict(
                    replace(frames, conditions={"spin": conditions["spin"]}),
                    outputs=("energy",),
                )
            state = replace(
                frames, conditions={**conditions, "fparam": np.array([0.5])}
            )
            energy = session.predict(state, outputs=("energy",))["energy"]
            np.testing.assert_allclose(energy, actual["energy"], atol=1e-10)
            table = session.type_embeddings()["descriptor"]
            assert table.virtual_rows == (2, 3)
            return

        hessian = session.predict(frames, outputs=("hessian",))["hessian"]
        step = np.zeros_like(frames.positions)
        step[:, 0, 0] = 1e-5
        minus, plus = (
            session.predict(
                replace(frames, positions=frames.positions + dx), outputs=("force",)
            )["force"]
            for dx in (-step, step)
        )
        column = (minus - plus).reshape(2, -1) / 2e-5
        assert np.linalg.norm(column) > 1e-8
        np.testing.assert_allclose(hessian[:, :, 0], column, rtol=1e-5, atol=1e-8)


def test_deployed_virtual_sites(tmp_path: Path) -> None:
    """A virtual partner beyond its owner's image still affects magnetic forces."""
    from deepmd import (
        deploy,
    )

    config = copy.deepcopy(SPIN_CONFIG)
    config["fitting_net"].update(numb_fparam=1, default_fparam=[0.5], numb_aparam=2)
    model = build(config).cpu().eval()
    path = deploy.freeze(model, tmp_path / "spin.pt2").path
    positions = np.array([[0.0, 0.0, 0.0], [6.1, 0.0, 0.0]])
    moments = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    with (
        infer.open_session(model, device="cpu") as source,
        infer.open_session(path) as program,
    ):
        for periodic in (False, True):
            frames = AtomicFrames(
                positions,
                [0, 0],
                pbc=periodic,
                cell=np.diag([6.2, 13.0, 13.0]) if periodic else None,
                conditions={"spin": moments, "aparam": np.arange(4).reshape(2, 2)},
            )
            expected = source.predict(frames, outputs=OUTPUTS)
            actual = program.predict(frames, outputs=OUTPUTS)
            for key in OUTPUTS:
                np.testing.assert_allclose(
                    actual[key], expected[key], rtol=1e-10, atol=1e-10
                )
                np.testing.assert_array_equal(actual.valid(key), expected.valid(key))
