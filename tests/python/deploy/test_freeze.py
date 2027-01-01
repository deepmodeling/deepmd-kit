# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deployment of a trained hybrid with different child cutoffs."""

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
from deepmd.deploy.freezer import (
    Artifact,
)
from deepmd.deploy.package import (
    inspect,
)
from deepmd.dpmodel.computation import (
    Computation,
    DirectValues,
    Response,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
)
from deepmd.quantities import (
    QuantitySpec,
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
    with np.load(SOURCE.with_suffix(".npz")) as ref:
        positions = torch.tensor(ref["coord"])
        types = torch.tensor(ref["atype"], dtype=torch.int64)
        cells = torch.tensor(ref["box"]).reshape(-1, 3, 3)
        frames = AtomicFrames(positions, types, pbc=True, cell=cells)
        result = evaluate(frames)
        assert tuple(result) == ("energy", "force", "virial")
        for name, value in result.items():
            expected = torch.tensor(ref[name]).reshape_as(value)
            torch.testing.assert_close(value, expected, atol=1e-11, rtol=1e-11)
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


def test_frozen_mesh_per_frame(tmp_path: Path) -> None:
    """A variable-cell program preserves independent mesh choices and gradients."""
    from ..support.long_range import (
        _periodic_model,
    )

    model = _periodic_model("les", "pme", pme_spacing=4.5, pme_order=2).cpu()
    target = torch.device("cpu")
    request = execution.Request(("energy", "force", "virial"))
    source = execution.bind(model, request, execution.Target(target))
    package = deploy.freeze(
        model, tmp_path / "periodic.pt2", entries=((request, execution.Target(target)),)
    )
    frozen = deploy.load(package.path, request=request, target=execution.Target(target))

    # Only the 8 Å cell has no spectral modes. The other two cells share
    # an FFT shape but have distinct volumes and strain responses.
    cells = torch.diag_embed(
        torch.tensor([[8, 8, 8], [12, 8, 8], [11, 8, 8]], dtype=torch.float64)
    )
    fractional = cells.new_tensor([[1, 2, 2], [5, 2, 2]]) / 16
    types = torch.tensor([0, 1], dtype=torch.int64)

    def frames(rows: list[int]) -> AtomicFrames:
        box = cells[rows]
        return AtomicFrames(fractional @ box, types, cell=box, pbc=True)

    reference = [source(frames([i])) for i in range(len(cells))]
    for rows in ([0], [1, 0, 2], [2, 1, 0], [0]):
        actual = frozen(frames(rows))
        for key in request.outputs:
            expected = torch.cat([reference[i][key] for i in rows])
            torch.testing.assert_close(actual[key], expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("mode", ["fixed", "ragged"])
def test_frozen_wave_vectors_at_cutoff(tmp_path: Path, mode: str) -> None:
    """A closed sphere retains the source selection after compilation."""
    from ..support.long_range import (
        _periodic_model,
    )

    # Both skew lattices put ±(2, 3, 3) at the cutoff. The first
    # distinguishes contraction orders, the second inverse rounding.
    radius = 3.5134580116950636
    cells = torch.tensor(
        [[[5, 1, 1], [1, 6, 1], [1, 2, 7]], [[10, -2, 0], [-3, 8, 3], [2, 2, 6]]],
        dtype=torch.float64,
    )
    cells[1] *= 0.9696477264969344
    model = _periodic_model(
        "les", mode, boxes=cells.numpy(), kspace_tolerance=np.exp(-((radius / 2) ** 2))
    ).cpu()
    with torch.no_grad():
        model.atomic_model.long_range.kernel.log_alpha.zero_()
    positions = cells.new_tensor([[0.44, 0.58, 0.94], [1.78, 1.33, 0.65]])
    frames = AtomicFrames(
        positions.repeat(2, 1, 1),
        torch.tensor([0, 1], dtype=torch.int64),
        cell=cells,
        pbc=True,
    )
    target = execution.Target(torch.device("cpu"))
    request = execution.Request(("energy", "force", "virial"))
    expected = execution.bind(model, request, target)(frames)
    package = deploy.freeze(model, tmp_path / "waves.pt2", entries=((request, target),))
    actual = deploy.load(package.path, request=request, target=target)(frames)
    for key in request.outputs:
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-10, atol=1e-10)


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
