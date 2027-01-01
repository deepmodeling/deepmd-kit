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
    ObservedValues,
    QuantitySpec,
)
from deepmd.structures import (
    AtomicFrames,
    FrameRequirements,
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
                if frames.pbc:
                    result.output_validity["descriptor"] = positions[:, 0, 0] != 3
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
        np.testing.assert_array_equal(
            result.outputs.valid("descriptor"), [True, True, True, False, True]
        )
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


def test_neighbor_reuse_tracks_motion_and_cell_changes() -> None:
    """Retain images across a cutoff crossing and rebuild after a cell contraction."""
    from ...cases.paths import (
        REFERENCE,
    )

    path = REFERENCE / "pt_expt" / "hybrid.pt"
    cell = 16.0 * np.eye(3)
    positions = np.zeros((2, 3))
    frames = AtomicFrames(positions, [0, 1], ("C", "N"), pbc=True, cell=cell)
    with (
        infer.open_session(path, device="cpu") as fresh,
        infer.open_session(path, device="cpu", neighbor_skin=0.5) as trajectory,
    ):
        # A 6.6 Å pair starts outside the candidate radius. At fixed separation
        # a 9 Å cell introduces another image inside the physical cutoff.
        for distance, side in ((6.6, 16), (6.2, 16), (5.99, 16), (4.5, 16), (4.5, 9)):
            positions[1, 0] = distance
            cell[0, 0] = side
            outputs = ("energy", "force", "virial")
            expected = fresh.predict(frames, outputs=outputs)
            actual = trajectory.predict(frames, outputs=outputs)
            for name in outputs:
                np.testing.assert_allclose(
                    actual[name], expected[name], rtol=1e-11, atol=1e-11
                )


def test_prepared_conditions_follow_the_selected_computation() -> None:
    """The descriptor ignores fitting data, and only real atomic rows need values."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    from ...cases.models.energy import (
        energy_model_params,
    )

    model = get_model(energy_model_params()).eval()
    positions = torch.eye(3, dtype=torch.float64)
    types = torch.tensor([0, 1, -1])
    parameters = positions.new_ones((1, 3, 1))
    frame = positions.new_zeros((1, 1))
    inputs = AtomicFrames(
        positions, types, conditions={"fparam": frame, "aparam": parameters}
    )
    with infer.open_session(model, device="cpu") as session:
        evaluate = session.prepare(outputs=("energy",))
        reference = evaluate(inputs)
        parameters[:, 2] = torch.nan
        torch.testing.assert_close(evaluate(inputs)["energy"], reference["energy"])
        for parameter in (frame, parameters):
            parameter.flatten()[0] = torch.inf
            with pytest.raises(ValueError, match="finite"):
                evaluate(inputs)
            parameter.flatten()[0] = 0
        frame.fill_(torch.nan)
        descriptor = session.prepare(features=("descriptor",))(inputs)
        assert torch.isfinite(descriptor["descriptor"]).all()


@pytest.mark.parametrize("training", [True, False])
def test_borrowed_type_map_is_bound_to_the_session(training: bool) -> None:
    """A remapped parameter row cannot be used with a previous element index."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    from ...cases.models.dpa1 import (
        DPA1_CONFIG,
    )

    model = get_model({**DPA1_CONFIG, "type_map": ["Ni", "O"]}).cpu().train(training)
    frames = AtomicFrames(np.eye(3), [0, 1, 0], type_map=("Ni", "O"))
    tensors = AtomicFrames(torch.eye(3, dtype=torch.float64), torch.tensor([0, 1, 0]))
    names = ("energy", "force")
    with infer.open_session(model, neighbor_skin=0.4, device="cpu") as session:
        prepared = session.prepare(outputs=names)
        initial = session.predict(frames, outputs=names)
        model.change_type_map(["O", "Ni"])
        with infer.open_session(model, device="cpu") as fresh:
            for action in (
                lambda: prepared(tensors),
                lambda: session.prepare(features=("descriptor",)),
                session.type_embeddings,
                session.state_digest,
                lambda: session.predict(frames, outputs=names),
            ):
                with pytest.raises(ValueError, match="type map changed"):
                    action()
                current = fresh.predict(frames, outputs=names)
                for name in names:
                    np.testing.assert_allclose(
                        current[name], initial[name], atol=1e-10, rtol=1e-10
                    )


def test_packed_vectors_keep_their_row_axes() -> None:
    """Restore unequal point and atom counts after component-first slicing."""

    class Vectors(torch.nn.Module):
        input_specs: Mapping[str, QuantitySpec] = {
            "samples": QuantitySpec(("xyz", "point")),
            "weights": QuantitySpec(("point",)),
            "vectors": QuantitySpec(("xyz", "atom")),
        }
        output_specs: Mapping[str, QuantitySpec] = {
            "samples": input_specs["samples"],
            "vectors": input_specs["vectors"],
        }
        feature_specs: Mapping[str, QuantitySpec] = {}
        responses: Mapping[str, Response] = {}

        def get_type_map(self) -> list[str]:
            return ["H"]

        def select_computation(
            self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
        ) -> Computation:
            def compute(frames: AtomicFrames) -> DirectValues:
                result = DirectValues()
                for name in direct_outputs:
                    result.outputs[name] = frames.conditions[name].values
                if "vectors" in direct_outputs:
                    result.output_validity["vectors"] = frames.atom_types >= 0
                return result

            return Computation(compute, FrameRequirements(self.input_specs))

    samples = np.arange(21.0).reshape(3, 7)
    vectors = np.arange(15.0).reshape(3, 5)
    vectors[:, 2] = np.nan
    present = [True, True, False, True, True]
    frames = AtomicFrames(
        np.ones((5, 3)),
        [0, 0, -1, 0, 0],
        slot_offsets=[0, 2, 3, 5],
        point_offsets=[0, 1, 4, 7],
        conditions={
            "samples": samples,
            "vectors": ObservedValues(vectors, row_present=present),
        },
    )
    with infer.open_session(Vectors()) as session:
        result = session.predict(frames, outputs=("samples", "vectors"))
        dense = AtomicFrames(
            np.ones((2, 1, 3)),
            [0],
            conditions={"samples": samples[:, :3], "weights": np.ones(4)},
        )
        with pytest.raises(ValueError, match="points"):
            session.predict(dense, outputs=("samples",), batch_size=2)
        for offsets, mask, error in (
            ([0, 2, 4, 6], [True] * 7, "point_offsets"),
            ([0, 1, 4, 7], [True] * 6, "row_present"),
        ):
            invalid = AtomicFrames(
                np.ones((3, 1, 3)),
                [0],
                point_offsets=offsets,
                conditions={"samples": ObservedValues(samples, row_present=mask)},
            )
            with pytest.raises(ValueError, match=error):
                session.predict(invalid, outputs=("samples",), batch_size=3)
    np.testing.assert_array_equal(result["samples"], samples)
    np.testing.assert_array_equal(result["vectors"], np.nan_to_num(vectors))
    np.testing.assert_array_equal(result.valid("vectors"), present)
    np.testing.assert_array_equal(result.point_offsets, frames.point_offsets)
    np.testing.assert_array_equal(result.slot_offsets, frames.slot_offsets)
