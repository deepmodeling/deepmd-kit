# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.binding.entry import (
    sample_frames,
    verification_frames,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
    with_candidates,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from tests.cases.compositions.long_range import (
    _mesh_boundary_model,
)
from tests.cases.model_inputs.dpa4c import (
    _config,
)
from tests.cases.reference.pt_expt.trained_dimer import (
    SOURCE,
    load_dimer,
)


def test_reciprocal_cell_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the original cell determines whether relative volume exceeds 1e-6."""
    monkeypatch.setattr(env, "GLOBAL_PT_FLOAT_PRECISION", torch.float32)
    model = _mesh_boundary_model()
    evaluate = execution.bind(
        model,
        execution.Request(("energy",)),
        execution.Target(torch.device("cpu")),
        graph_method="dense",
    )
    assert evaluate.frame_requirements.precision["cell"] == "float64"
    for sample in (sample_frames, verification_frames):
        example = sample(evaluate, periodic=True)
        assert example.positions.dtype == torch.float32
        assert example.cell.dtype == torch.float64
        assert sample(evaluate, periodic=False).cell is None

    # The large face heights keep the local image count small. The two
    # lattices round to the same invertible float32 cell below the threshold.
    cell = torch.tensor(
        [[1e7, 0, 0], [1e7, 10 + 2**-25, 0], [0, 0, 10]], dtype=torch.float64
    )
    positions = torch.tensor([[[1, 1, 1], [3, 1, 1]]], dtype=torch.float32)
    types = torch.tensor([[0, 1]])
    evaluate.prepare_graph(AtomicFrames(positions, types, pbc=True, cell=cell))
    with pytest.raises(ValueError, match="nearly singular"):
        evaluate.prepare_graph(
            AtomicFrames(positions, types, pbc=True, cell=cell.float())
        )


def test_periodic_candidates() -> None:
    """A shared search preserves image ties, vacancies and the hybrid cutoff."""
    model = checkpoint.read(SOURCE).restore().cpu().eval()
    coord, atype, cells, reference = load_dimer()
    positions = torch.tensor(coord)
    cell = torch.tensor(cells)
    types = torch.tensor(atype, dtype=torch.int64)
    expected = {key: torch.tensor(value) for key, value in reference.items()}
    positions[:, 1] += cell[:, 0]
    frames = AtomicFrames(positions, types, pbc=True, cell=cell)
    evaluate = execution.bind(
        model, execution.Request(tuple(expected)), execution.Target(positions.device)
    )
    with torch.inference_mode():
        offsets, source, shifts = build_candidates(frames, 7.0)
        result = with_candidates(evaluate, offsets, source, shifts)(frames)
    for name, value in expected.items():
        torch.testing.assert_close(result[name], value, atol=1e-11, rtol=1e-11)

    with pytest.raises(ValueError, match="cross frames"):
        with_candidates(evaluate, offsets, source.flip(0), shifts)(frames)

    # Repeated lattice rows can leave a nonzero floating determinant.
    bad = cell.clone()
    bad[-1] = cell.new_tensor([[2.6, 3.2, 4.3], [2.6, 3.2, 4.3], [2.3, 4.5, 1.4]])
    invalid = AtomicFrames(positions, types, pbc=True, cell=bad)
    for call in (evaluate, with_candidates(evaluate, offsets, source, shifts)):
        with pytest.raises(ValueError, match=f"periodic cell in frame {len(cell) - 1}"):
            call(invalid)
    with pytest.raises(ValueError, match="periodic cell"):
        build_candidates(invalid, 7.0)

    # Six equidistant self images compete for five slots. The second
    # atom slot is vacant, so its candidate row has zero length.
    frames = AtomicFrames(
        positions[:1], torch.tensor([0, -1]), pbc=True, cell=cell[:1] / 8
    )
    offsets, source, shifts = build_candidates(frames, 6.5)
    result = with_candidates(evaluate, offsets, source, shifts.flip(0))(frames)
    for name, value in evaluate(frames).items():
        torch.testing.assert_close(result[name], value, atol=1e-11, rtol=1e-11)
    assert not result.valid("force")[0, 1]


def test_full_search_inclusive_cutoff() -> None:
    """Keep exactly the two self images on the x faces across batch sizes."""
    model = build(_config()).to(DEVICE).eval()
    evaluate = execution.bind(
        model, execution.Request(("force",)), execution.Target(DEVICE)
    )
    cutoff = model.get_rcut()
    lengths = [cutoff, np.nextafter(cutoff, np.inf), 2 * cutoff]
    cell = torch.diag(torch.tensor(lengths, dtype=torch.float64, device=DEVICE))
    for count in (1, 2):
        positions = cell.new_zeros((count, 1, 3))
        types = torch.zeros((count, 1), dtype=torch.long, device=DEVICE)
        frames = AtomicFrames(positions, types, pbc=True, cell=cell.repeat(count, 1, 1))
        graph, _, _ = evaluate.computation.neighborhood(frames)
        vectors = graph.edge_vec[graph.edge_mask].abs()
        torch.testing.assert_close(
            vectors, cell[0].repeat(2 * count, 1), atol=0, rtol=0
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_periodic_cutoff_rounds_at_the_source_image(dtype: torch.dtype) -> None:
    """Adding the shift to the source can round only one direction onto the cutoff."""
    model = build(_config()).to(DEVICE).eval()
    evaluate = execution.bind(
        model, execution.Request(("force",)), execution.Target(DEVICE)
    )
    for count, length, steps in ((1, 10.0, 1), (2, 1024.0, 128)):
        # The error of the image sum scales with the cell, even at fixed cutoff.
        right = 2.0 + steps * 2.0 * torch.finfo(dtype).eps
        x = torch.tensor(
            [[length - 1, 0, 0], [right, 0, 0]], dtype=dtype, device=DEVICE
        )
        positions = x.repeat(count, 1, 1).requires_grad_()
        cell = (
            x.new_tensor([length, 10, 10]).diag().repeat(count, 1, 1).requires_grad_()
        )
        types = torch.zeros((count, 2), dtype=torch.long, device=DEVICE)
        frames = AtomicFrames(positions, types, pbc=True, cell=cell)
        graph, _, _ = evaluate.computation.neighborhood(frames)
        vectors = graph.edge_vec[graph.edge_mask]
        expected = positions[:, 1] + cell[:, 0] - positions[:, 0]
        torch.testing.assert_close(vectors, expected, atol=0, rtol=0)
        grads = torch.autograd.grad(vectors.sum(), (positions, cell))
        reference = torch.autograd.grad(expected.sum(), (positions, cell))
        torch.testing.assert_close(grads, reference, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bound_neighbor_precision(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A distance tie in float32 resolves to the opposite atom in float64."""
    model = (
        build(
            {
                "type_map": ["H"],
                "descriptor": {
                    "type": "se_e2_a",
                    "sel": [1],
                    "rcut": 1.8,
                    "rcut_smth": 1.5,
                    "neuron": [4, 8],
                    "axis_neuron": 4,
                    "precision": "float64",
                    "seed": 1,
                },
                "fitting_net": {
                    "type": "ener",
                    "neuron": [8],
                    "precision": "float64",
                    "seed": 1,
                },
            }
        )
        .to(DEVICE)
        .eval()
    )
    target = execution.Target(DEVICE, geometry_dtype=dtype)
    request = execution.Request(("energy", "force"))
    default = torch.float32 if dtype == torch.float64 else torch.float64
    monkeypatch.setattr(env, "GLOBAL_PT_FLOAT_PRECISION", default)
    implicit = execution.bind(model, request, execution.Target(DEVICE))
    assert implicit.target.geometry_dtype == default
    assert sample_frames(implicit, periodic=False).positions.dtype == default
    positions = torch.tensor(
        [[[0, 0, 0], [1, 2**-12, 0], [-1, 0, 0]]], dtype=torch.float32, device=DEVICE
    )
    types = torch.zeros((1, 3), dtype=torch.int64, device=DEVICE)
    reference = None
    for method in (None, "dense", "auto"):
        evaluate = execution.bind(model, request, target, graph_method=method)
        for sample in (sample_frames, verification_frames):
            example = sample(evaluate, periodic=True)
            assert example.positions.dtype == example.cell.dtype == dtype
        for source in (positions, positions.double()):
            frames = AtomicFrames(source, types)
            result = evaluate(frames)
            force = result["force"]
            assert force.dtype == dtype
            assert result["energy"].dtype == torch.float64
            assert (force[0, 0, 0] > 0) == (dtype == torch.float32)
            if reference is None:
                reference = force
            torch.testing.assert_close(force, reference)
            prepared = evaluate.prepare_graph(frames)
            reused = evaluate(frames, prepared_batch=prepared)
            torch.testing.assert_close(reused["force"], reference)
            torch.testing.assert_close(reused["energy"], result["energy"])
