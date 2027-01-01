# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    deploy,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from tests.cases.data.paths import (
    REFERENCE,
)
from tests.cases.model_inputs.se_a import (
    _build_model_and_params,
)
from tests.cases.reference.pt_expt.trained_dimer import (
    SOURCE,
    load_dimer,
)
from tests.support.checkpoint.writing import (
    _save_pt_checkpoint,
)

HYBRID = REFERENCE / "pt_expt" / "hybrid.pt"


def _force_difference(
    session: infer.Session, positions: np.ndarray, types: np.ndarray
) -> np.ndarray:
    """Differentiate only real coordinates without changing the first slot type."""
    step = 1e-5
    real = types >= 0
    width = 3 * real.sum()
    shifts = np.zeros((width, *positions.shape))
    shifts[:, real] = step * np.eye(width).reshape(width, -1, 3)
    displaced = np.concatenate((positions - shifts, positions + shifts))
    frames = AtomicFrames(displaced, types, type_map=("C", "N"))
    forces = session.predict(frames, outputs=("force",))["force"]
    minus, plus = forces[:, real].reshape(2, width, width)
    return (minus - plus).T / (2 * step)


def test_borrowed_state_identity_tracks_parameter_updates(tmp_path: Path) -> None:
    """Identical contents on different paths agree until a live weight changes."""
    from deepmd import (
        checkpoint,
    )
    from deepmd.tensors.device import (
        resolve_device,
    )

    path = tmp_path / "copied.pt"
    path.write_bytes(HYBRID.read_bytes())
    device = resolve_device()
    model = checkpoint.read(HYBRID).restore().to(device).eval()
    with (
        infer.open_session(path, device="cpu") as copied,
        infer.open_session(model, device=device) as live,
    ):
        assert live.borrowed and not copied.borrowed
        path.unlink()
        digest = copied.state_digest()
        assert live.state_digest() == digest
        with torch.no_grad():
            model.atomic_model.out_bias.add_(0.5)
        assert live.state_digest() != digest
        assert copied.state_digest() == digest


def test_trained_source_prediction() -> None:
    """A source session reproduces the saved five-frame trained calculation."""
    coord, atype, cell, expected = load_dimer()
    frames = AtomicFrames(coord, atype, pbc=True, cell=cell)
    with infer.open_session(SOURCE) as session:
        result = session.predict(
            frames, outputs=("energy", "force", "virial"), batch_size=2
        )
        assert tuple(result) == ("energy", "force", "virial")
        for name, value in expected.items():
            assert result[name].shape == value.shape
            np.testing.assert_allclose(
                result[name], value, atol=1e-11, rtol=1e-11, equal_nan=False
            )


@pytest.mark.parametrize("extension", ["pt", "pt2"])
def test_pt_expt_hybrid_predictions(tmp_path: Path, extension: str) -> None:
    """A neighbor beyond the 4 Å child cutoff still occupies a parent slot."""
    distances = np.array([1.25, 3.999999, 4.0, 4.000001, 5.0])
    positions = np.zeros((len(distances), 2, 3))
    positions[:, 1, 0] = distances
    frames = AtomicFrames(positions, np.array([1, 0]), type_map=("N", "C"))
    # C is at the origin, so only the xx component of the virial is nonzero.
    energy = np.array(
        [
            -0.327412338804217,
            -0.3795717729537734,
            -0.379571774860785,
            -0.3795717767677934,
            -0.3803377362073557,
        ]
    )
    force = np.zeros_like(positions)
    force[:, 1, 0] = [
        0.08147997635535363,
        0.001907013300271485,
        0.0019070099445956997,
        0.0019070065889275928,
        0.00011496201810911217,
    ]
    force[:, 0, 0] = -force[:, 1, 0]
    virial = np.zeros((len(distances), 3, 3))
    virial[:, 0, 0] = distances * force[:, 1, 0]
    expected = {"energy": energy, "force": force, "virial": virial}

    path = HYBRID
    if extension == "pt2":
        path = deploy.freeze(path, tmp_path / "hybrid.pt2").path
    with infer.open_session(path, device="cpu") as session:
        assert session.type_map == ("C", "N")
        result = session.predict(frames, outputs=tuple(expected), batch_size=2)
    assert result.keys() == expected.keys()
    assert result.specs["force"].unit == "eV/Å"
    np.testing.assert_array_equal(result.valid("force"), np.ones((5, 2), dtype=bool))
    for name, value in expected.items():
        np.testing.assert_allclose(result[name], value, rtol=1e-11, atol=1e-11)


def test_hessian_preserves_real_atom_order_across_batches() -> None:
    """The first two frames have equal matrix sizes but different vacant slots."""
    positions = np.array(
        [
            [[0.1, 0.0, 0.0], [np.nan] * 3, [1.5, 0.35, 0.75]],
            [[np.nan] * 3, [2.0, 0.25, 1.0], [0.75, 0.0, 0.5]],
            [[0.1, 0.2, 0.3], [1.2, 0.4, 0.5], [0.25, 1.1, -0.2]],
        ]
    )
    types = np.array([[0, -1, 1], [-1, 1, 0], [0, 1, 1]])
    frames = AtomicFrames(positions, types, type_map=("C", "N"))
    with infer.open_session(HYBRID, device="cpu") as session, torch.no_grad():
        before = session.predict(frames, outputs=("force",))
        result = session.predict(frames, outputs=("hessian",), batch_size=2)
        after = session.predict(frames, outputs=("force",), batch_size=1)
        assert set(before) == set(after) == {"force"}
        np.testing.assert_array_equal(after.valid("force"), types >= 0)
        np.testing.assert_allclose(
            before["force"], after["force"], rtol=1e-11, atol=1e-11, equal_nan=False
        )
        assert set(result) == {"hessian"}
        for index, (coords, row) in enumerate(zip(positions, types, strict=True)):
            expected = _force_difference(session, coords, row)
            np.testing.assert_allclose(
                result["hessian"][index],
                expected,
                rtol=1e-8,
                atol=1e-9,
                equal_nan=False,
            )


def test_task_alias_selects_the_saved_weights(tmp_path: Path) -> None:
    """The second task differs only by a stored 0.5 eV offset per atom."""
    first, params = _build_model_and_params()
    second, other = _build_model_and_params()
    with torch.no_grad():
        second.atomic_model.out_bias.add_(0.5)
    other["model_branch_alias"] = ["Default", "Molecule"]
    path = tmp_path / "tasks.pt"
    _save_pt_checkpoint(
        {"first": first, "second": second},
        {"model_dict": {"first": params, "second": other}},
        path,
    )
    frames = AtomicFrames(
        np.array([[0.0, 0, 0], [1.0, 0, 0]]), np.array([0, 1]), type_map=("foo", "bar")
    )
    with infer.open_session(path, task="first", device="cpu") as session:
        reference = session.predict(frames, outputs=("energy", "force"))
    for task in (None, "molecule"):
        with infer.open_session(path, task=task, device="cpu") as session:
            assert session.task == "second"
            result = session.predict(frames, outputs=("energy", "force"))
        np.testing.assert_allclose(
            result["energy"], reference["energy"] + 1.0, rtol=1e-11, equal_nan=False
        )
        np.testing.assert_allclose(
            result["force"], reference["force"], atol=1e-11, rtol=1e-11, equal_nan=False
        )

    with pytest.raises(ValueError, match="missing"):
        infer.open_session(path, task="missing", device="cpu")
    with pytest.raises(ValueError, match="task"):
        infer.open_session(path, task=0, device="cpu")

    single = tmp_path / "named.pt"
    _save_pt_checkpoint({"first": first}, {"model_dict": {"first": params}}, single)
    with pytest.raises(ValueError, match="first"):
        infer.open_session(single, device="cpu")


def test_empty_frames_keep_their_slot_domains() -> None:
    """An empty sum is defined even when no atomic response is valid."""
    with infer.open_session(HYBRID, device="cpu") as session:
        for width in (0, 2):
            frames = AtomicFrames(
                np.zeros((2, width, 3)),
                np.full((2, width), -1),
                type_map=("C", "N"),
            )
            result = session.predict(frames, outputs=("energy", "force", "virial"))
            np.testing.assert_array_equal(result["energy"], np.zeros(2))
            np.testing.assert_array_equal(result["virial"], np.zeros((2, 3, 3)))
            np.testing.assert_array_equal(result.valid("energy"), [True, True])
            assert result["force"].shape == (2, width, 3)
            np.testing.assert_array_equal(
                result.valid("force"), np.zeros((2, width), dtype=bool)
            )
        with pytest.raises(ValueError, match="frame"):
            AtomicFrames(np.zeros((0, 2, 3)), np.array([0, 1]))
