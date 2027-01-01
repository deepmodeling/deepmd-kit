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
        assert artifact.path != path
        assert inspect(artifact.path).bounded_neighbors
        evaluate = deploy.load(artifact.path, request=request, target=target)
        assert_energy_response(
            evaluate(AtomicFrames(xyz, types)), expected, request.outputs
        )
        raise RuntimeError("host refused the staged model")

    with pytest.raises(RuntimeError, match="host refused"):
        deploy.freeze(model, path, entries=((request, target),), accept=reject)
    assert model.training and atomic.descriptor is descriptor
    assert atomic.fitting_net.needs_vacuum_descriptor()
    assert path.read_bytes() == prior and list(tmp_path.iterdir()) == [path]
    torch.testing.assert_close(forward_graph(model.eval(), xyz, types), expected)


@pytest.mark.cpu_ci
def test_compiler_error_preserves_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed code generation cannot select a different program or publish partial data."""
    from unittest import (
        mock,
    )

    config = _compressed_config()
    config["fitting_net"].update(vacuum_ref=True, dim_case_embd=3)
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = PRESET
    model = build(config).cpu().train()
    model.get_fitting_net().set_case_embd(1)
    inputs = copy.deepcopy(model.state_dict())
    failure = RuntimeError("compiler failed")
    compiler = mock.Mock(side_effect=failure)
    monkeypatch.setattr(torch._inductor, "aoti_compile_and_package", compiler)
    path = tmp_path / "failed.pt2"
    with pytest.raises(RuntimeError, match="compiler failed") as caught:
        freeze_frames(model, path, ENERGY[:3], compression="auto")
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
def test_independent_frame_model(tmp_path: Path) -> None:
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

    path = tmp_path / "moments.pt2"
    artifact = deploy.freeze(Counts(), path)
    assert artifact.info.type_map == ("H",)
    assert artifact.info.cutoff == 0
    evaluate = deploy.load(
        path,
        request=execution.Request(("moments",)),
        target=execution.Target(torch.device("cpu")),
    )
    frames = AtomicFrames(
        torch.zeros(3, 2, 3, dtype=torch.float64),
        torch.tensor([[0, 0], [-1, 0], [-1, -1]]),
    )
    assert evaluate(frames)["moments"].tolist() == [[2, 4], [1, 1], [0, 0]]
