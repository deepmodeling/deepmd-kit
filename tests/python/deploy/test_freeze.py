# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deployment of a trained hybrid with different child cutoffs."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    deploy,
    execution,
    infer,
)
from deepmd.deploy.freezer import (
    Artifact,
)
from deepmd.deploy.package import (
    inspect,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.paths import (
    REFERENCE,
)

pytestmark = pytest.mark.cpu_ci
SOURCE = REFERENCE / "pt_expt" / "trained.pt"


@pytest.fixture(scope="module")
def artifact(tmp_path_factory: pytest.TempPathFactory) -> Artifact:
    return deploy.freeze(SOURCE, tmp_path_factory.mktemp("deploy") / "model.pt2")


def test_trained_checkpoint(artifact: Artifact, tmp_path: Path) -> None:
    """Compare the actual file to the training version across a child cutoff."""
    assert inspect(artifact.path) == artifact.info
    assert artifact.info.type_map == ("C", "N")
    device = torch.device("cpu")
    evaluate = deploy.load(
        artifact.path,
        request=execution.Request(("energy", "force", "virial")),
        target=device,
        expected=artifact.identity,
    )
    assert evaluate.frame_requirements.precision == {
        "positions": "float64",
        "cell": "float64",
    }
    with np.load(SOURCE.with_suffix(".npz")) as ref:
        positions = torch.tensor(ref["coord"])
        types = torch.tensor(ref["atype"], dtype=torch.int64)
        cells = torch.tensor(ref["box"]).reshape(-1, 3, 3)
        result = evaluate(AtomicFrames(positions, types, pbc=True, cell=cells))
        assert tuple(result) == ("energy", "force", "virial")
        for name, value in result.items():
            expected = torch.tensor(ref[name]).reshape_as(value)
            torch.testing.assert_close(value, expected, atol=1e-11, rtol=1e-11)
    # A single atom has no neighbors and no force in open space.
    single = evaluate(
        AtomicFrames(positions[0, :1], types[:1], pbc=torch.tensor(False))
    )
    torch.testing.assert_close(single["force"], torch.zeros_like(single["force"]))
    with pytest.raises(ValueError, match="joint"):
        deploy.load(
            artifact.path,
            request=execution.Request(("energy", "hessian")),
            target=device,
        )
    with pytest.raises(ValueError, match=r"\.pt"):
        deploy.freeze(artifact.path, tmp_path / "copy.pt2")


def test_session_requests(artifact: Artifact) -> None:
    """A prepared output subset does not change subsequent requests."""
    with np.load(SOURCE.with_suffix(".npz")) as data:
        frames = AtomicFrames(
            data["coord"], data["atype"], pbc=True, cell=data["box"].reshape(-1, 3, 3)
        )
    with (
        infer.open_session(SOURCE, device="cpu") as source,
        infer.open_session(artifact.path, device="cpu") as session,
    ):
        assert session.reference_columns["atom_energy"] == "atom_ener"
        for name in ("atom_energy", "force", "atom_virial"):
            expected = source.predict(frames, outputs=(name,))
            actual = session.predict(frames, outputs=(name,), batch_size=2)
            assert tuple(actual) == (name,)
            np.testing.assert_allclose(
                actual[name], expected[name], atol=1e-11, rtol=1e-11
            )
            np.testing.assert_array_equal(actual.valid(name), expected.valid(name))
        with pytest.raises(ValueError, match="descriptor"):
            session.prepare(features=("descriptor",))
        with pytest.raises(ValueError, match="hessian"):
            session.prepare(outputs=("hessian",))
