# SPDX-License-Identifier: LGPL-3.0-or-later
"""Long-range source selection for padded clusters and periodic cells."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    ModelOutputs,
)
from deepmd.dpmodel import (
    build,
)
from tests.cases.compositions.long_range import (
    _batch,
    _config,
    _mesh_boundary_model,
)
from tests.cases.data.periodic import (
    _periodic_case,
)
from tests.cases.model_inputs.parameters import (
    perturb_parameters,
)
from tests.support.checkpoint.writing import (
    _save_pt_checkpoint,
)

OUTPUTS = ("energy", "force", "virial", "atom_energy")


def _compare(actual: ModelOutputs, expected: ModelOutputs) -> None:
    for name in OUTPUTS:
        valid = expected.valid(name)
        np.testing.assert_array_equal(actual.valid(name), valid)
        np.testing.assert_allclose(
            actual[name][valid],
            expected[name][valid],
            atol=1e-10,
            rtol=1e-10,
            equal_nan=False,
            err_msg=name,
        )


def test_vacant_slots_cannot_source_a_long_range_field(tmp_path: Path) -> None:
    """Moving unused positions leaves all real-site energies and forces intact."""
    config = _config("les", descriptor="dpa4")
    model = build(config).cpu().eval()
    perturb_parameters(model.get_descriptor(), seed=99)
    checkpoint = tmp_path / "cluster.pt"
    _save_pt_checkpoint(model, config, checkpoint)
    positions, types = _batch(seed=7)
    frames = AtomicFrames(
        positions.cpu().numpy(), types.cpu().numpy(), type_map=tuple(config["type_map"])
    )
    with infer.open_session(model, device="cpu") as session:
        expected = session.predict(frames, outputs=OUTPUTS, batch_size=1)
    real = frames.atom_types >= 0
    frames.positions[~real] += 40.0
    with infer.open_session(checkpoint, device="cpu") as session:
        actual = session.predict(frames, outputs=OUTPUTS)
    np.testing.assert_array_equal(actual.valid("atom_energy"), real)
    np.testing.assert_array_equal(actual.valid("force"), real)
    _compare(actual, expected)


@pytest.mark.parametrize(("kernel", "grid"), [("les", "ragged"), ("sog", "pme")])
def test_periodic_kernel_update_matches_reopened_frames(
    tmp_path: Path, kernel: str, grid: str
) -> None:
    """A borrowed model uses current kernel parameters and each frame's own cell."""
    config = _config(kernel)
    config["long_range"].update(periodic=True, k_grid_mode=grid)
    model = build(config).cpu().eval()
    positions, types, cells = _periodic_case()
    frames = AtomicFrames(
        np.repeat(positions, 2, axis=0),
        types[0],
        type_map=tuple(config["type_map"]),
        pbc=True,
        cell=np.concatenate((cells, cells * 1.5)),
    )
    with infer.open_session(model, device="cpu") as session:
        assert session.borrowed
        original = session.predict(frames, outputs=OUTPUTS)
        # Halving the screening length changes the reciprocal cutoff at fixed cell.
        interaction = model.atomic_model.long_range.kernel
        with torch.no_grad():
            if kernel == "les":
                interaction.log_alpha.add_(np.log(2.0))
            else:
                interaction.log_width.sub_(np.log(2.0))
        updated = session.predict(frames, outputs=OUTPUTS)

    checkpoint = tmp_path / "periodic.pt"
    _save_pt_checkpoint(model, config, checkpoint)
    with infer.open_session(checkpoint, device="cpu") as session:
        separate = session.predict(frames, outputs=OUTPUTS, batch_size=1)
    assert not np.allclose(original["energy"], separate["energy"])
    _compare(updated, separate)


@pytest.mark.parametrize("skin", [0.0, 0.3])
def test_low_precision_mesh_across_cell_change(
    monkeypatch: pytest.MonkeyPatch, skin: float
) -> None:
    """One local geometry spans two physical meshes, even with shared candidates."""
    monkeypatch.setenv("DP_INTERFACE_PREC", "low")
    model = _mesh_boundary_model()
    positions = np.array([[1.0, 1, 1], [3.0, 1, 1]])
    types = np.array([0, 1])
    cell = np.diag([9.0, 8, 8])
    frames = AtomicFrames(positions, types, pbc=True, cell=cell)
    outputs = ("energy",)
    with infer.open_session(model, device="cpu", neighbor_skin=skin) as session:
        evaluate = session.prepare(outputs=outputs)
        assert evaluate.geometry_dtypes(True) == (torch.float32, torch.float64)
        small = session.predict(frames, outputs=outputs)["energy"].item()
        # A length just above twice the spacing requires four points instead of two.
        cell[0, 0] += 2**-25
        large = session.predict(frames, outputs=outputs)["energy"].item()
        assert abs(large - small) > 1e-6
        for dtype, expected in ((torch.float32, small), (torch.float64, large)):
            direct = AtomicFrames(
                torch.tensor(positions, dtype=torch.float32),
                torch.tensor(types),
                pbc=True,
                cell=torch.tensor(cell, dtype=dtype),
            )
            assert evaluate(direct)["energy"].item() == pytest.approx(expected)
