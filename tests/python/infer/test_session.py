# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prediction lifetime, joint selection and independent frame retries."""

from collections.abc import (
    Mapping,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    infer,
)
from deepmd.batch_size import (
    OutOfMemoryError,
)
from deepmd.dpmodel.computation import (
    Computation,
    DirectValues,
    Response,
)
from deepmd.quantities import (
    QuantitySpec,
)
from deepmd.structures import (
    AtomicFrames,
)


class FrameProperty(torch.nn.Module):
    """Read a frame property and per-atom features with the same public name."""

    input_specs: Mapping[str, QuantitySpec] = {}
    output_specs: Mapping[str, QuantitySpec] = {"descriptor": QuantitySpec((1,))}
    feature_specs: Mapping[str, QuantitySpec] = {
        "descriptor": QuantitySpec(("atom", "xyz"), "Å")
    }
    responses: Mapping[str, Response] = {}

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.calls: list[tuple[int, int]] = []
        self.capacity = 5

    def get_type_map(self) -> list[str]:
        return ["H"]

    def select_computation(
        self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
    ) -> Computation:
        def compute(frames: AtomicFrames) -> DirectValues:
            assert not self.training
            positions = frames.positions
            self.calls.append((int(positions[0, 0, 0]), frames.nframes))
            if frames.nframes > self.capacity:
                raise torch.OutOfMemoryError("Insufficient frame workspace")
            result = DirectValues()
            if direct_outputs:
                result.outputs["descriptor"] = positions[:, 0, :1] * self.scale
            if features:
                result.features["descriptor"] = positions
                result.feature_validity["descriptor"] = frames.atom_types >= 0
            return result

        return Computation(compute)


def test_joint_prediction_borrows_parameters_and_owns_results() -> None:
    model = FrameProperty()
    positions = np.array([[2.0, 0, 0], [0, 0, 0]])
    frames = AtomicFrames(positions, [0, -1])
    names = ("descriptor",)
    with infer.open_session(model, device="cpu") as session:
        evaluate = session.prepare(outputs=names, features=names)
        result = session.predict(frames, outputs=names, features=names)
        assert model.training and model.scale.requires_grad
        with torch.no_grad():
            model.scale.add_(1)
        actual = session.predict(frames, outputs=names)
        np.testing.assert_array_equal(actual["descriptor"], [[4]])
        features = session.predict(frames, features=names)
        np.testing.assert_array_equal(features["descriptor"][0], positions)
        with pytest.raises(ValueError, match="Duplicate"):
            session.prepare(features=names * 2)
        with pytest.raises(ValueError, match="spin"):
            evaluate(
                AtomicFrames(
                    torch.as_tensor(positions),
                    torch.tensor([0, -1]),
                    conditions={"spin": torch.ones(2, 3)},
                )
            )
    positions[:] = 0
    np.testing.assert_array_equal(result.outputs["descriptor"], [[2]])
    np.testing.assert_array_equal(result.features["descriptor"][0, 0], [2, 0, 0])
    np.testing.assert_array_equal(result.features.valid("descriptor"), [[True, False]])
    with pytest.raises(RuntimeError, match="closed"):
        evaluate(frames)


def test_automatic_retry_resumes_at_first_uncommitted_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "3")
    model = FrameProperty().eval()
    model.capacity = 2
    positions = np.zeros((5, 1, 3))
    positions[:, 0, 0] = np.arange(5)
    periodic = np.repeat((np.arange(5) >= 2)[:, None], 3, axis=1)
    frames = AtomicFrames(positions, [0], pbc=periodic, cell=np.eye(3))
    names = ("descriptor",)
    with infer.open_session(model, device="cpu") as session:
        result = session.predict(frames, outputs=names, features=names)
        assert model.calls[:2] == [(0, 2), (2, 3)]
        assert all(start >= 2 and count < 3 for start, count in model.calls[2:])
        np.testing.assert_array_equal(result.outputs["descriptor"][:, 0], np.arange(5))
        np.testing.assert_array_equal(result.features["descriptor"], positions)
        with pytest.raises(torch.OutOfMemoryError):
            session.predict(frames, outputs=names, batch_size=3)
        model.capacity = 0
        with pytest.raises(OutOfMemoryError, match="Frame 0"):
            session.predict(frames, outputs=names)


def test_type_embeddings_keep_rows_and_own_their_storage() -> None:
    """A smaller parent type map selects the same rows in values and priors."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    from ...cases.models.dpa3 import (
        deployment_config,
    )

    left, right = deployment_config(), deployment_config()
    right["type_map"] = ["H", "O", "C"]
    right["descriptor"]["use_econf_tebd"] = True
    model = get_model(
        {"type": "linear_ener", "type_map": ["O", "H"], "models": [left, right]}
    )
    projection = model.atomic_model.models[1].descriptor.type_embedding
    with infer.open_session(model, device="cpu") as session:
        key = "models.1.descriptor"
        table = session.type_embeddings()[key]
        assert table.type_map == ("O", "H") and table.padding_row == 2
        torch.testing.assert_close(table.values, projection()[[1, 0, 3]])
        torch.testing.assert_close(table.prior, projection.econf_tebd[[1, 0]])
        assert not table.values.requires_grad
        table.values.zero_()
        table.prior.zero_()
        actual = session.type_embeddings()[key]
    torch.testing.assert_close(actual.values, projection()[[1, 0, 3]])
    torch.testing.assert_close(actual.prior, projection.econf_tebd[[1, 0]])


def test_loaded_source_does_not_reopen_the_checkpoint(tmp_path: Path) -> None:
    """An open source retains its selected weights and the original file identity."""
    from deepmd import (
        checkpoint,
    )

    from ...cases.paths import (
        REFERENCE,
    )

    path = tmp_path / "selected.pt"
    path.write_bytes((REFERENCE / "pt_expt" / "hybrid.pt").read_bytes())
    saved = checkpoint.read(path)
    path.unlink()
    frames = AtomicFrames(np.array([[0.0, 0, 0], [1.25, 0, 0]]), [0, 1])
    with infer.open_session(saved, device="cpu") as session:
        assert session.source_file.path == path
        result = session.predict(frames, outputs=("energy",))
    np.testing.assert_allclose(
        result["energy"], [-0.327412338804217], atol=1e-11, rtol=1e-11
    )
