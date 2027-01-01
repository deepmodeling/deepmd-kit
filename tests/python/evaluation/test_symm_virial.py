# SPDX-License-Identifier: LGPL-3.0-or-later
"""Symmetric virial and stress metrics match their projection in detail files."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd import (
    infer,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.paths import (
    REFERENCE,
)


@pytest.mark.parametrize("symmetric", [False, True])
def test_metrics_and_details_share_projection(tmp_path: Path, symmetric: bool) -> None:
    """An antisymmetric label perturbation disappears only under projection."""
    coord = np.array([[0.0, 0, 0], [2.5, 0.2, 0]])
    cell = np.eye(3) * 15
    (tmp_path / "type.raw").write_text("0 1")
    data = tmp_path / "set.000"
    data.mkdir()
    np.save(data / "coord.npy", coord[None])
    np.save(data / "box.npy", cell[None])
    with infer.open_session(REFERENCE / "pt_expt" / "trained.pt") as session:
        frames = AtomicFrames(coord, np.array([0, 1]), pbc=True, cell=cell)
        prediction = session.predict(frames, outputs=("virial",))["virial"][0]
        delta = np.array([[0.0, 3.0, 0], [-1.0, 0, 0], [0, 0, 0]])
        reference = prediction + delta
        np.save(data / "virial.npy", reference[None])
        report = infer.evaluate_dataset(
            session, tmp_path, symm_virial=symmetric, detail_file=tmp_path / "detail"
        )
    if symmetric:
        reference = (reference + reference.T) / 2
        prediction = (prediction + prediction.T) / 2
        delta = (delta + delta.T) / 2
    for suffix, scale in (("v", 1.0), ("s", -1 / 15**3)):
        path = tmp_path / f"detail.{suffix}.out"
        assert ("symm_v=1" in path.read_text()) == symmetric
        np.testing.assert_allclose(
            np.loadtxt(path)[-18:], scale * np.r_[reference.ravel(), prediction.ravel()]
        )
        error = report.metrics[f"rmse_{suffix}"]
        assert (error.value, error.weight) == pytest.approx(
            (np.sqrt(np.mean((delta * scale) ** 2)), 9)
        )
