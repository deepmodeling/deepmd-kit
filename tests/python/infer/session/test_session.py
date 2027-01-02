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
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
    FrameRequirements,
)
from deepmd.atomistic.quantities import (
    ObservedValues,
    QuantitySpec,
)
from deepmd.dpmodel.composition.evaluation.computation import (
    Computation,
    DirectValues,
    Response,
)
from deepmd.execution.runtime.batching import (
    OutOfMemoryError,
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

    def get_type_map(self) -> list[str]:
        return ["H"]

    def select_computation(
        self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
    ) -> Computation:
        def compute(frames: AtomicFrames) -> DirectValues:
            assert not self.training
            positions = frames.positions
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


def test_mps_source_precision(
    monkeypatch: pytest.MonkeyPatch, mps_target: torch.device
) -> None:
    """Reject unsupported inputs and model state before copying any weights."""
    model = FrameProperty().float()
    monkeypatch.setenv("DP_INTERFACE_PREC", "high")
    with pytest.raises(ValueError, match=r"coordinate input.*float64.*MPS"):
        infer.open_session(model, device=mps_target)
    monkeypatch.setenv("DP_INTERFACE_PREC", "low")
    model.register_buffer("offset", torch.zeros((), dtype=torch.float64))
    with pytest.raises(ValueError, match=r"offset.*float64.*MPS"):
        infer.open_session(model, device="mps")
    with infer.open_session(model, device="cpu") as session:
        assert session.precision == torch.float32
        assert model.offset.dtype == torch.float64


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
    calls = []
    capacity = 2

    class Limited(FrameProperty):
        def select_computation(
            self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
        ) -> Computation:
            computation = super().select_computation(direct_outputs, features)

            def compute(frames: AtomicFrames) -> DirectValues:
                calls.append((int(frames.positions[0, 0, 0]), frames.nframes))
                if frames.nframes > capacity:
                    raise torch.OutOfMemoryError("Insufficient frame workspace")
                return computation.compute(frames)

            return Computation(compute)

    model = Limited().eval()
    positions = np.zeros((5, 1, 3))
    positions[:, 0, 0] = np.arange(5)
    periodic = np.repeat((np.arange(5) >= 2)[:, None], 3, axis=1)
    frames = AtomicFrames(positions, [0], pbc=periodic, cell=np.eye(3))
    names = ("descriptor",)
    with infer.open_session(model, device="cpu") as session:
        result = session.predict(frames, outputs=names, features=names)
        assert calls[:2] == [(0, 2), (2, 3)]
        assert all(start >= 2 and count < 3 for start, count in calls[2:])
        np.testing.assert_array_equal(result.outputs["descriptor"][:, 0], np.arange(5))
        np.testing.assert_array_equal(result.features["descriptor"], positions)
        np.testing.assert_array_equal(
            result.outputs.valid("descriptor"), [True, True, True, False, True]
        )
        with pytest.raises(torch.OutOfMemoryError):
            session.predict(frames, outputs=names, batch_size=3)
        capacity = 0
        with pytest.raises(OutOfMemoryError, match="Frame 0"):
            session.predict(frames, outputs=names)


def test_type_embeddings_keep_rows_and_own_their_storage() -> None:
    """A smaller parent type map selects the same rows in values and priors."""
    from deepmd.dpmodel import (
        build,
    )
    from tests.cases.model_inputs.dpa3 import (
        deployment_config,
    )

    left, right = deployment_config(), deployment_config()
    right["type_map"] = ["H", "O", "C"]
    right["descriptor"]["use_econf_tebd"] = True
    model = build(
        {"type": "linear_ener", "type_map": ["O", "H"], "models": [left, right]}
    )
    projection = model.atomic_model.models[1].descriptor.type_embedding
    with infer.open_session(model) as session:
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
    from tests.cases.data.paths import (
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
    from tests.cases.data.paths import (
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
    from deepmd.dpmodel import (
        build,
    )
    from tests.cases.model_inputs.se_a import (
        energy_model_params,
    )

    model = build(energy_model_params()).eval()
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
    from deepmd.dpmodel import (
        build,
    )
    from tests.cases.model_inputs.dpa1 import (
        DPA1_CONFIG,
    )

    model = build({**DPA1_CONFIG, "type_map": ["Ni", "O"]}).cpu().train(training)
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


def test_packed_vectors_keep_their_row_axes(monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "8")
    with infer.open_session(Vectors()) as session:
        result = session.predict(frames, outputs=("samples", "vectors"))
        # One slot and three shared points per frame, with two columns
        # describing the same rows. The model does not permit point splits.
        shared = AtomicFrames(
            np.ones((5, 1, 3)),
            [0],
            conditions={"samples": samples[:, :3], "weights": np.ones(3)},
        )
        assert [
            rows for rows, _ in session.iter_batches(shared, outputs=("samples",))
        ] == [slice(0, 2), slice(2, 4), slice(4, 5)]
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


@pytest.mark.parametrize("training", [True, False])
def test_borrowed_model_keeps_identity_and_live_bias(training: bool) -> None:
    from deepmd import (
        checkpoint,
    )
    from tests.cases.data.paths import (
        REFERENCE,
    )

    saved = checkpoint.read(REFERENCE / "pt_expt" / "hybrid.pt")
    model = saved.restore().train(training)
    frames = AtomicFrames(np.array([[0.0, 0, 0], [1.25, 0, 0]]), [0, 1])
    with (
        infer.open_session(model) as session,
        infer.open_session(model, device="cpu") as cpu,
    ):
        assert session.borrowed
        assert cpu.borrowed == (session.device.type == "cpu")
        before = session.predict(frames, outputs=("energy",))
        bias = model.get_out_bias()
        model.set_out_bias(bias + 0.5)
        after = session.predict(frames, outputs=("energy",))
        np.testing.assert_allclose(after["energy"], before["energy"] + 1)
        expected = after if session.device.type == "cpu" else before
        np.testing.assert_allclose(
            cpu.predict(frames, outputs=("energy",))["energy"], expected["energy"]
        )
        assert model.get_out_bias() is bias
        assert model.training == training
        assert session.source_file is saved.source_file


def test_direct_geometry_matches_session_precision() -> None:
    model = FrameProperty().eval()
    with infer.open_session(model, device="cpu") as session:
        evaluate = session.prepare(outputs=("descriptor",))
        x = torch.eye(3, dtype=session.precision)[None]
        wrong = x.float() if session.precision == torch.float64 else x.double()
        types = torch.zeros((1, 3), dtype=torch.int64)
        with pytest.raises(ValueError, match="positions"):
            evaluate(AtomicFrames(wrong, types))
        with pytest.raises(ValueError, match="cell"):
            evaluate(AtomicFrames(x, types, cell=wrong, pbc=True))
        model.train()
        assert evaluate(AtomicFrames(x, types))["descriptor"].item() == 1


def test_partial_conditions_use_the_current_default() -> None:
    from deepmd.dpmodel import (
        build,
    )
    from tests.cases.model_inputs.se_a import (
        energy_model_params,
    )

    config = energy_model_params()
    config["fitting_net"].update(numb_aparam=0, default_fparam=[0.25])
    model = build(config).eval()
    positions = np.repeat(np.eye(3)[None], 2, axis=0)
    with infer.open_session(model) as session:

        def energies(**conditions: ObservedValues | np.ndarray) -> np.ndarray:
            frames = AtomicFrames(positions, [0, 1, 1], conditions=conditions)
            return session.predict(frames, outputs=("energy",))["energy"]

        current = model.atomic_model.fitting_net.default_fparam_tensor
        current.fill_(-0.5)
        expected = energies(fparam=np.array([[-0.5], [0.0]]))
        assert expected[0] != expected[1]
        np.testing.assert_allclose(energies(), expected[0])
        partial = ObservedValues(
            np.zeros((2, 1)), frame_present=np.array([False, True])
        )
        np.testing.assert_allclose(energies(fparam=partial), expected)


def test_prediction_precision_is_bound_when_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DP_INTERFACE_PREC", "low")
    settings = infer.prediction_precision("cpu")
    assert settings.dtype == torch.float32
    with infer.open_session(FrameProperty(), device="cpu") as session:
        monkeypatch.setenv("DP_INTERFACE_PREC", "high")
        assert session.precision == settings.dtype
        assert infer.prediction_precision("cpu").dtype == torch.float64
        assert session.device == settings.device
        names = ("descriptor",)
        prepared = session.prepare(outputs=names)
        assert prepared.geometry_dtypes(False) == (torch.float32, None)
        assert prepared.geometry_dtypes(True) == (torch.float32, torch.float32)
        single = execution.Target(session.device, geometry_dtype=torch.float32)
        bound = session.prepare(outputs=names, target=single)
        assert bound.geometry_dtypes(False) == (settings.dtype, None)
        double = execution.Target(session.device, geometry_dtype=torch.float64)
        with pytest.raises(ValueError, match=r"float32.*float64"):
            session.prepare(outputs=names, target=double)


@pytest.mark.parametrize("reuse", [False, True])
def test_deployment_geometry_per_request_and_boundary(
    tmp_path: Path, reuse: bool
) -> None:
    """Use the entry selected for the request, including automatic candidate rows."""
    from deepmd.deploy import (
        manifest,
        package,
    )

    def entry(name: str, periodic: bool, dtype: str) -> manifest.Entry:
        outputs = (manifest.TensorSpec("energy", dtype, (), "eV"),)
        if name == "mixed":
            outputs = (manifest.TensorSpec("virial", "float64", ("xyz", "xyz"), "eV"),)
        if name == "double":
            outputs += (manifest.TensorSpec("force", dtype, ("atom", "xyz"), "eV/Å"),)
        return manifest.Entry(
            entry_id=name,
            device="cpu",
            boundary="periodic" if periodic else "open",
            layout="candidates" if reuse else "padded",
            frame_count=0,
            slot_count=0,
            edge_count=0 if reuse else None,
            inputs=manifest.frame_inputs(
                dtype, periodic=periodic, cell_dtype="float64", candidates=reuse
            ),
            outputs=outputs,
            program=f"data/deepmd/programs/{name}.pt2",
            size=1,
            torch_version="2.13.0",
        )

    entries = (
        entry("periodic", True, "float64"),
        entry("single", False, "float32"),
        entry("double", False, "float64"),
        entry("mixed", True, "float32"),
    )
    path = tmp_path / "mixed.pt2"
    method = {"source": "ragged", "method": "ragged", "k_max": 1.0}
    info = manifest.Manifest("mixed", None, ("H",), 2.0, entries, periodic=(method,))
    package.write(path, info, (b"P", b"S", b"D", b"M"))
    cpu = torch.device("cpu")
    names = ("energy",)
    with (
        package.open_package(path) as pinned,
        infer.open_session(
            pinned, device=cpu, neighbor_skin=0.2 if reuse else 0
        ) as session,
    ):
        for item in entries:
            pinned.bindings[item.entry_id, cpu] = lambda pos, *args: {
                "energy": pos[:, 0, 0],
                "force": -pos,
            }
        assert session.precision is None
        default = session.prepare(outputs=names)
        assert default.frame_requirements.precision["positions"] == "float64"
        assert default.geometry_dtypes(False) == (torch.float32, None)
        assert default.geometry_dtypes(True) == (torch.float64, torch.float64)
        double = execution.Target(cpu, geometry_dtype=torch.float64)
        explicit = session.prepare(outputs=names, target=double)
        assert session.prepare(outputs=names) is default
        assert explicit.geometry_dtypes(False) == (torch.float64, None)
        single = execution.Target(cpu, geometry_dtype=torch.float32)
        with pytest.raises(ValueError, match="boundary"):
            session.prepare(outputs=names, target=single).geometry_dtypes(True)
        joint = ("energy", "force")
        with pytest.raises(ValueError, match="float32"):
            session.prepare(outputs=joint, target=single)

        value = 1 + 2**-30
        x = torch.tensor([[[value, 0, 0]]], dtype=torch.float64)
        direct = AtomicFrames(x, torch.tensor([[0]]))
        with pytest.raises(ValueError, match=r"positions.*float32"):
            default(direct)
        assert explicit(direct)["energy"].item() == value
        assert session.prepare(outputs=joint)(direct)["energy"].item() == value
        frames = AtomicFrames(
            np.repeat(x.numpy(), 2, axis=0),
            [0],
            cell=10 * np.eye(3),
            pbc=np.array([[False] * 3, [True] * 3]),
        )
        result = session.predict(frames, outputs=names)
        np.testing.assert_array_equal(result["energy"], [1, value])

        pinned.bindings["mixed", cpu] = lambda pos, types, cell, *args: {"virial": cell}
        mixed = session.prepare(outputs=("virial",))
        assert mixed.geometry_dtypes(True) == (torch.float32, torch.float64)
        cell = np.diag([9 + 2**-25, 8, 8])
        host = AtomicFrames(x.numpy(), [0], cell=cell, pbc=True)
        predicted = session.predict(host, outputs=("virial",))
        np.testing.assert_array_equal(predicted["virial"][0], cell)
        for dtype in (torch.float32, torch.float64):
            box = torch.tensor(cell, dtype=dtype)
            tensors = AtomicFrames(x.float(), direct.atom_types, cell=box, pbc=True)
            torch.testing.assert_close(
                mixed(tensors)["virial"][0], box.double(), atol=0, rtol=0
            )
