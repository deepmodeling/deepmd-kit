# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from dataclasses import (
    replace,
)
from pathlib import (
    Path,
)
from typing import (
    ClassVar,
)
from unittest.mock import (
    Mock,
)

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
    FrameRequirements,
)
from deepmd.atomistic.quantities import (
    QuantitySpec,
)
from deepmd.deploy.freezer import (
    Artifact,
)
from deepmd.deploy.package import (
    inspect,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.computation import (
    Computation,
    DirectValues,
    Response,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from tests.cases.compositions.vacuum_reference import (
    PRESET,
)
from tests.cases.model_inputs.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
)
from tests.cases.reference.pt_expt.trained_dimer import (
    SOURCE,
    load_dimer,
)
from tests.python.deploy.entries.frames import (
    ENERGY,
    freeze_frames,
)
from tests.support.deployment.artifacts.responses import (
    assert_energy_response,
)


@pytest.mark.cpu_ci
def test_parameter_units(tmp_path: Path) -> None:
    """A selected computation can declare units without model-level input metadata."""

    class Conditions(torch.nn.Module):
        output_specs: ClassVar[dict[str, QuantitySpec]] = {
            "value": QuantitySpec((), "eV")
        }
        responses: ClassVar[dict[str, Response]] = {}
        feature_specs: ClassVar[dict[str, QuantitySpec]] = {}

        def select_computation(
            self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
        ) -> Computation:
            def compute(frames: AtomicFrames) -> DirectValues:
                scale = frames.conditions["fparam"].values
                energy = frames.conditions["aparam"].values
                return DirectValues({"value": scale[:, 1] * energy[:, :, 0].sum(1)})

            return Computation(
                compute,
                FrameRequirements(
                    conditions={
                        "fparam": QuantitySpec((2,)),
                        "aparam": QuantitySpec(("atom", 1), "eV"),
                    }
                ),
                type_map=("H",),
                deterministic=True,
            )

    path = tmp_path / "conditions.pt2"
    model = Conditions()
    for invalid in (
        ("K",),
        ("K", ""),
        ("K", "\u00a0\u3000"),
        ("K,eV", "1"),
        ("1", "K\x00"),
        "eV",
    ):
        with pytest.raises(ValueError, match="fparam"):
            deploy.freeze(model, path, fparam_units=invalid)
    with pytest.raises(ValueError, match="Conflicting aparam"):
        deploy.freeze(model, path, aparam_units=("K",))
    assert not path.exists()
    deploy.freeze(model, path, fparam_units=("K", "1"))
    with infer.open_session(path, device="cpu") as session:
        assert session.input_specs["fparam"] == QuantitySpec((2,), ("K", "1"))
        assert session.input_specs["aparam"] == QuantitySpec(("atom", 1), "eV")


@pytest.mark.cpu_ci
def test_mps_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mps_target: torch.device
) -> None:
    """Reject explicit and default MPS targets before binding a source entry."""
    path = tmp_path / "model.pt2"
    target = execution.Target(mps_target)
    request = execution.Request(("energy",))
    monkeypatch.setenv("DEVICE", "mps")
    for entries in (None, ((request, target),)):
        with pytest.raises(ValueError, match=r"Deployment.*mps"):
            deploy.freeze(SOURCE, path, entries=entries)
        assert not path.exists()


@pytest.mark.cpu_ci
def test_rejected_reference_fold(tmp_path: Path) -> None:
    """Acceptance observes a verified fold. Rejection leaves weights and files intact."""
    config = copy.deepcopy(SMALL_DPA1_CONFIG)
    config["fitting_net"]["vacuum_ref"] = True
    config["preset_out_bias"] = PRESET
    model = build(config).cpu().eval()
    model.restore_neighborhood(True)
    atomic = model.atomic_model
    descriptor = atomic.descriptor
    with torch.no_grad():
        zero_mean = atomic.vacuum_descriptor()
        descriptor.se_atten.mean.fill_(0.3)
        assert not torch.allclose(atomic.vacuum_descriptor(), zero_mean)
    types = torch.tensor([[0], [1]])
    xyz = torch.zeros(2, 1, 3, dtype=torch.float64)
    expected = forward_graph(model, xyz, types)
    target = execution.Target(torch.device("cpu"))
    request = execution.Request(ENERGY[:3])
    path = tmp_path / "published.pt2"
    prior = b"previous generation"
    path.write_bytes(prior)
    model.train()

    def reject(artifact: Artifact) -> None:
        assert not torch.is_autocast_enabled("cpu")
        assert artifact.path != path
        assert inspect(artifact.path).bounded_neighbors
        evaluate = deploy.load(artifact.path, request=request, target=target)
        assert_energy_response(
            evaluate(AtomicFrames(xyz, types)), expected, request.outputs
        )
        raise RuntimeError("host refused the staged model")

    with torch.autocast("cpu"):
        with pytest.raises(RuntimeError, match="host refused"):
            deploy.freeze(model, path, entries=((request, target),), accept=reject)
        assert torch.is_autocast_enabled("cpu")
    assert model.training and atomic.descriptor is descriptor
    assert atomic.fitting_net.needs_vacuum_descriptor()
    assert path.read_bytes() == prior and list(tmp_path.iterdir()) == [path]
    torch.testing.assert_close(forward_graph(model.eval(), xyz, types), expected)


@pytest.mark.cpu_ci
def test_compiler_error_preserves_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed code generation cannot select a different program or publish partial data."""
    config = _compressed_config()
    config["fitting_net"].update(vacuum_ref=True, dim_case_embd=3)
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = PRESET
    model = build(config).cpu().train()
    model.get_fitting_net().set_case_embd(1)
    inputs = copy.deepcopy(model.state_dict())
    failure = RuntimeError("compiler failed")

    def fail_compilation(*args: object, **kwargs: object) -> None:
        assert not torch.is_autocast_enabled("cpu")
        raise failure

    compiler = Mock(side_effect=fail_compilation)
    monkeypatch.setattr(torch._inductor, "aoti_compile_and_package", compiler)
    path = tmp_path / "failed.pt2"
    with torch.autocast("cpu"):
        with pytest.raises(RuntimeError, match="compiler failed") as caught:
            freeze_frames(model, path, ENERGY[:3], compression="auto")
        assert torch.is_autocast_enabled("cpu")
    assert caught.value is failure
    compiler.assert_called_once()
    assert not path.exists()
    assert model.training and model.get_fitting_net().dim_case_embd == 3
    assert not model.get_descriptor().compress
    torch.testing.assert_close(model.state_dict(), inputs)


@pytest.fixture(scope="module")
def artifact(tmp_path_factory: pytest.TempPathFactory) -> Artifact:
    return deploy.freeze(SOURCE, tmp_path_factory.mktemp("deploy") / "model.pt2")


@pytest.mark.cpu_ci
def test_trained_checkpoint(
    artifact: Artifact, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare the actual file to the training version across a child cutoff."""
    monkeypatch.setenv("AOTI_RUNTIME_CHECK_INPUTS", "1")
    assert inspect(artifact.path) == artifact.info
    assert artifact.info.type_map == ("C", "N")
    assert all(entry.layout != "selected" for entry in artifact.info.entries)
    device = torch.device("cpu")
    evaluate = deploy.load(
        artifact.path,
        request=execution.Request(("energy", "force", "virial")),
        target=execution.Target(device),
        expected=artifact.identity,
    )
    assert evaluate.frame_requirements.precision == {
        "positions": "float64",
        "cell": "float64",
    }
    coord, atype, cell, expected = load_dimer()
    positions = torch.tensor(coord)
    types = torch.tensor(atype, dtype=torch.int64)
    cells = torch.tensor(cell)
    frames = AtomicFrames(positions, types, pbc=True, cell=cells)
    result = evaluate(frames)
    assert tuple(result) == ("energy", "force", "virial")
    for name, value in expected.items():
        torch.testing.assert_close(
            result[name], torch.tensor(value), atol=1e-11, rtol=1e-11
        )
    # A singleton slice can have a zero stride even when PyTorch reports
    # it as contiguous. The compiled cell input requires a dense layout.
    repeated_cell = cells[:1].expand(2, 3, 3)[:1]
    single_frame = AtomicFrames(positions[:1], types, pbc=True, cell=repeated_cell)
    torch.testing.assert_close(evaluate(single_frame)["force"], result["force"][:1])
    external = deploy.load(
        artifact.path,
        request=execution.Request(("force",)),
        target=execution.Target(device, "candidates"),
    )
    assert set(external.input_specs) == {
        "frames",
        "offsets",
        "source",
        "image_shifts",
        "stable_ids",
    }
    offsets, source, shifts = build_candidates(frames, artifact.info.cutoff)
    supplied = external(frames, offsets=offsets, source=source, image_shifts=shifts)
    torch.testing.assert_close(
        supplied["force"], result["force"], atol=1e-11, rtol=1e-11
    )
    # A rank first owning N still needs C for the vacant mixed slots.
    # Neither the value nor the order of the host IDs implies that identity.
    swapped = replace(frames, positions=positions.flip(1), atom_types=types.flip(0))
    offsets, source, shifts = build_candidates(swapped, artifact.info.cutoff)
    candidates = {
        "offsets": offsets,
        "source": source,
        "image_shifts": shifts,
        "stable_ids": torch.tensor([17, 31]),
    }
    with pytest.raises(ValueError, match="first_atom_type"):
        external(swapped, **candidates)
    first = types[:1].expand(frames.nframes, 1)
    swapped = replace(swapped, conditions={"first_atom_type": first})
    reordered = external(swapped, **candidates)
    with infer.open_session(SOURCE, device=device) as session:
        source_evaluate = session.prepare(
            outputs=("force",), target=execution.Target(device, "candidates")
        )
        source_force = source_evaluate(swapped, **candidates)["force"]
        torch.testing.assert_close(
            source_force, reordered["force"], atol=1e-11, rtol=1e-11
        )
    torch.testing.assert_close(
        reordered["force"].flip(1), result["force"], atol=1e-11, rtol=1e-11
    )
    # A source in the next frame is in range on the concatenated slot axis.
    source[0] += positions.shape[1]
    with pytest.raises(ValueError, match="frame"):
        external(frames, offsets=offsets, source=source, image_shifts=shifts)
    # A single atom has no neighbors and no force in open space.
    single = evaluate(
        AtomicFrames(positions[0, :1], types[:1], pbc=torch.tensor(False))
    )
    torch.testing.assert_close(single["force"], torch.zeros_like(single["force"]))
    with pytest.raises(ValueError, match="joint"):
        deploy.load(
            artifact.path,
            request=execution.Request(("energy", "hessian")),
            target=execution.Target(device),
        )
    with pytest.raises(ValueError, match=r"\.pt"):
        deploy.freeze(artifact.path, tmp_path / "copy.pt2")


@pytest.mark.cpu_ci
def test_empty_frame_and_empty_domain(
    artifact: Artifact, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a complete frame with no slots has no original first atom."""
    monkeypatch.setenv("AOTI_RUNTIME_CHECK_INPUTS", "1")
    device = torch.device("cpu")
    frames = AtomicFrames(
        torch.empty(1, 0, 3, dtype=torch.float64),
        torch.empty(1, 0, dtype=torch.int64),
        cell=10 * torch.eye(3, dtype=torch.float64),
        pbc=True,
    )
    empty = torch.empty(0, dtype=torch.int64)
    candidates = {
        "offsets": torch.zeros(1, dtype=torch.int64),
        "source": empty,
        "image_shifts": torch.empty(0, 3, dtype=torch.int64),
    }
    outputs = ("energy", "force")
    for source in (SOURCE, artifact.path):
        with infer.open_session(source, device=device) as session:
            whole = session.prepare(
                outputs=outputs, target=execution.Target(device, "candidates")
            )
            for ids in (None, empty):
                result = whole(frames, **candidates, stable_ids=ids)
                torch.testing.assert_close(
                    result["energy"], torch.zeros(1, dtype=torch.float64)
                )
                assert result["force"].shape == (1, 0, 3)
            domain = session.prepare(
                outputs=outputs, target=execution.Target(device, "domain")
            )
            partition = Mock()
            with pytest.raises(ValueError, match="first_atom_type"):
                domain(frames, **candidates, stable_ids=empty, partition=partition)
            assert not partition.mock_calls


@pytest.mark.cpu_ci
def test_session_requests(artifact: Artifact) -> None:
    """A prepared output subset does not change subsequent requests."""
    coord, atype, cell, _ = load_dimer()
    frames = AtomicFrames(coord, atype, pbc=True, cell=cell)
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


@pytest.mark.cpu_ci
@pytest.mark.parametrize("periodic", [False, True])
def test_atomic_virial_sum(artifact: Artifact, periodic: bool) -> None:
    """Independent atomic and total requests agree across batch boundaries."""
    positions = np.array(
        [
            [[0.1, 0.2, 0.3], [1.4, 0.9, 0.5], [0.6, 1.8, 1.5]],
            [[0.2, 0.1, 0.4], [1.7, 0.6, 1.2], [0.5, 1.9, 0.8]],
            [[0.0, 0.3, 0.1], [1.1, 1.5, 0.7], [2.1, 0.4, 1.6]],
        ],
        dtype=np.float64,
    )
    types = np.array([0, 1, 0], dtype=np.int64)
    cells = np.array(
        [
            [[7.0, 0.4, 0.2], [0.3, 6.5, 0.5], [0.1, 0.2, 7.5]],
            [[6.8, 0.2, 0.3], [0.5, 7.2, 0.1], [0.2, 0.4, 6.9]],
            [[7.2, 0.1, 0.4], [0.2, 6.7, 0.3], [0.3, 0.1, 7.1]],
        ],
        dtype=np.float64,
    )
    frames = AtomicFrames(
        positions, types, pbc=periodic, cell=cells if periodic else None
    )
    with (
        infer.open_session(SOURCE, device="cpu") as source,
        infer.open_session(artifact.path, device="cpu") as session,
    ):
        predictions = {}
        for name in ("atom_virial", "virial"):
            expected = source.predict(frames, outputs=(name,))
            actual = session.predict(frames, outputs=(name,), batch_size=2)
            assert tuple(actual) == (name,)
            np.testing.assert_allclose(
                actual[name], expected[name], atol=1e-11, rtol=1e-11
            )
            np.testing.assert_array_equal(actual.valid(name), expected.valid(name))
            predictions[name] = actual[name]
        atomic = predictions["atom_virial"]
        assert atomic.shape == (*positions.shape, 3)
        assert np.all(np.abs(atomic) > 1e-3)
        assert not np.allclose(atomic, atomic.swapaxes(-1, -2))
        np.testing.assert_allclose(
            atomic.sum(axis=1), predictions["virial"], atol=1e-11, rtol=1e-11
        )


@pytest.mark.parametrize(
    ("device_name", "dtype"),
    [
        pytest.param("cpu", None, marks=pytest.mark.cpu_ci),
        pytest.param("cpu", torch.float32, marks=pytest.mark.cpu_ci),
        pytest.param("cuda:0", torch.float32, marks=pytest.mark.cuda_default_ci),
    ],
)
def test_independent_frame_model(
    tmp_path: Path,
    device_name: str,
    dtype: torch.dtype | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model without local atomic terms deploys only portable operations."""

    class Counts(torch.nn.Module):
        output_specs: ClassVar[dict[str, QuantitySpec]] = {
            "moments": QuantitySpec((2,), "1")
        }
        feature_specs: ClassVar[dict[str, QuantitySpec]] = {}
        responses: ClassVar[dict[str, Response]] = {}

        def select_computation(
            self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
        ) -> Computation:
            def compute(frames: AtomicFrames) -> DirectValues:
                count = (frames.atom_types >= 0).sum(1)
                moments = torch.stack((count, count.square()), -1).double()
                return DirectValues({"moments": moments})

            return Computation(compute, type_map=("H",), deterministic=True)

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    path = tmp_path / "moments.pt2"
    request = execution.Request(("moments",))
    target = execution.Target(device, geometry_dtype=dtype)
    entries = None if dtype is None else ((request, target),)
    host = torch.get_float32_matmul_precision()
    outer = MatmulPrecisionPolicy(False, device=device, eval_precision="high")
    level = "high" if device.type == "cuda" else host

    def check_precision() -> None:
        assert not torch.is_autocast_enabled(device.type)
        if device.type == "cuda":
            assert torch.get_float32_matmul_precision() == "highest"

    def accept(staged: Artifact) -> None:
        check_precision()
        expected = "float64" if dtype is None else "float32"
        assert all(entry.inputs[0].dtype == expected for entry in staged.info.entries)

    with outer.applied(training=False), torch.autocast(device.type):
        artifact = deploy.freeze(Counts(), path, entries=entries, accept=accept)
        assert torch.get_float32_matmul_precision() == level
        assert torch.is_autocast_enabled(device.type)
    assert artifact.info.type_map == ("H",)
    assert artifact.info.cutoff == 0
    frames = AtomicFrames(
        torch.zeros(3, 2, 3, dtype=dtype or torch.float64, device=device),
        torch.tensor([[0, 0], [-1, 0], [-1, -1]], device=device),
    )
    with (
        outer.applied(training=False),
        deploy.load(path, request=request, target=target) as evaluate,
    ):
        assert evaluate(frames)["moments"].tolist() == [[2, 4], [1, 1], [0, 0]]
        assert torch.get_float32_matmul_precision() == level

    def fail_run(*args: torch.Tensor) -> None:
        check_precision()
        raise RuntimeError("program failed")

    monkeypatch.setattr(
        "deepmd.deploy.loader.load_program", Mock(return_value=fail_run)
    )
    with (
        outer.applied(training=False),
        torch.autocast(device.type),
        deploy.load(path, request=request, target=execution.Target(device)) as evaluate,
    ):
        with pytest.raises(RuntimeError, match="program failed"):
            evaluate(frames)
        assert torch.get_float32_matmul_precision() == level
        assert torch.is_autocast_enabled(device.type)
    assert torch.get_float32_matmul_precision() == host


@pytest.mark.cpu_ci
def test_fixed_atom_count_with_vacancies(tmp_path: Path) -> None:
    """A fixed real atom count permits extra slots between occupied rows."""

    class Dimer(torch.nn.Module):
        output_specs: ClassVar[dict[str, QuantitySpec]] = {
            "center": QuantitySpec(("xyz",), "Å")
        }
        feature_specs: ClassVar[dict[str, QuantitySpec]] = {}
        responses: ClassVar[dict[str, Response]] = {}

        def select_computation(
            self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
        ) -> Computation:
            def compute(frames: AtomicFrames) -> DirectValues:
                real = frames.atom_types >= 0
                positions = torch.where(real[..., None], frames.positions, 0.0)
                return DirectValues({"center": positions.sum(1) / 2})

            return Computation(
                compute,
                type_map=("H",),
                deterministic=True,
                min_frame_size=2,
                max_frame_size=2,
            )

    path = tmp_path / "dimer.pt2"
    request = execution.Request(("center",))
    target = execution.Target(torch.device("cpu"), geometry_dtype=torch.float64)
    deploy.freeze(Dimer(), path, entries=((request, target),))
    positions = torch.arange(18, dtype=torch.float64).reshape(2, 3, 3)
    with deploy.load(path, request=request, target=target) as evaluate:
        frames = AtomicFrames(positions, torch.tensor([[0, -1, 0], [-1, 0, 0]]))
        expected = torch.stack((positions[0, [0, 2]], positions[1, [1, 2]])).mean(1)
        torch.testing.assert_close(evaluate(frames)["center"], expected)
        with pytest.raises(ValueError, match="at most 2 real atoms"):
            evaluate(AtomicFrames(positions, torch.zeros_like(frames.atom_types)))
