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
    verification_neighbors,
)
from deepmd.execution.exchange.domain import (
    SamplePartition,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
    with_candidates,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.compositions.long_range import (
    _mesh_boundary_model,
)
from tests.cases.model_inputs.dpa4c import (
    _config,
)
from tests.cases.model_inputs.se_a import (
    model_params,
)
from tests.cases.reference.pt_expt.trained_dimer import (
    SOURCE,
    load_dimer,
)


def test_reciprocal_cell_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the original cell determines whether relative volume exceeds 1e-6."""
    monkeypatch.setenv("DP_INTERFACE_PREC", "low")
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


def test_domain_returns_owned_rows() -> None:
    """A copied endpoint contributes to its owner without adding a center."""
    model = build(model_params()).to(default_device()).eval()
    request = execution.Request(
        ("energy", "atom_energy", "force", "virial", "atom_virial")
    )
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.9, 0.1, 0.0], [1.0, 0.0, 0.0]]],
        device=default_device(),
        dtype=torch.float64,
    )
    types = torch.tensor([[0, 1, -1]], device=default_device())
    whole = execution.bind(model, request, execution.Target(default_device()))
    expected = whole(AtomicFrames(positions, types))
    domain = execution.bind(
        model, request, execution.Target(default_device(), "domain")
    )
    ids = types.new_tensor([0, 1, 2, 0])
    actual = domain(
        AtomicFrames(positions[:, ids], types[:, ids]),
        offsets=types.new_tensor([0, 1, 2, 2]),
        source=types.new_tensor([1, 3]),
        image_shifts=types.new_zeros((2, 3)),
        stable_ids=ids[None],
        partition=SamplePartition(3),
    )
    for name in request.outputs:
        torch.testing.assert_close(actual[name], expected[name])
        torch.testing.assert_close(actual.valid(name), expected.valid(name))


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
    model = build(_config()).to(default_device()).eval()
    evaluate = execution.bind(
        model, execution.Request(("force",)), execution.Target(default_device())
    )
    cutoff = model.get_rcut()
    lengths = [cutoff, np.nextafter(cutoff, np.inf), 2 * cutoff]
    cell = torch.diag(
        torch.tensor(lengths, dtype=torch.float64, device=default_device())
    )
    for count in (1, 2):
        positions = cell.new_zeros((count, 1, 3))
        types = torch.zeros((count, 1), dtype=torch.long, device=default_device())
        frames = AtomicFrames(positions, types, pbc=True, cell=cell.repeat(count, 1, 1))
        graph, _, _ = evaluate.computation.neighborhood(frames)
        vectors = graph.edge_vec[graph.edge_mask].abs()
        torch.testing.assert_close(
            vectors, cell[0].repeat(2 * count, 1), atol=0, rtol=0
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_periodic_cutoff_rounds_at_the_source_image(dtype: torch.dtype) -> None:
    """Adding the shift to the source can round only one direction onto the cutoff."""
    model = build(_config()).to(default_device()).eval()
    evaluate = execution.bind(
        model, execution.Request(("force",)), execution.Target(default_device())
    )
    for count, length, steps in ((1, 10.0, 1), (2, 1024.0, 128)):
        # The error of the image sum scales with the cell, even at fixed cutoff.
        right = 2.0 + steps * 2.0 * torch.finfo(dtype).eps
        x = torch.tensor(
            [[length - 1, 0, 0], [right, 0, 0]], dtype=dtype, device=default_device()
        )
        positions = x.repeat(count, 1, 1).requires_grad_()
        cell = (
            x.new_tensor([length, 10, 10]).diag().repeat(count, 1, 1).requires_grad_()
        )
        types = torch.zeros((count, 2), dtype=torch.long, device=default_device())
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
        .to(default_device())
        .eval()
    )
    target = execution.Target(default_device(), geometry_dtype=dtype)
    request = execution.Request(("energy", "force"))
    default = torch.float32 if dtype == torch.float64 else torch.float64
    monkeypatch.setenv(
        "DP_INTERFACE_PREC", "low" if default == torch.float32 else "high"
    )
    implicit = execution.bind(model, request, execution.Target(default_device()))
    assert implicit.target.geometry_dtype == default
    assert sample_frames(implicit, periodic=False).positions.dtype == default
    positions = torch.tensor(
        [[[0, 0, 0], [1, 2**-12, 0], [-1, 0, 0]]],
        dtype=torch.float32,
        device=default_device(),
    )
    types = torch.zeros((1, 3), dtype=torch.int64, device=default_device())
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_selected_periodic_slots(dtype: torch.dtype) -> None:
    """A hole changes per-column normalization without changing the endpoints."""
    config = model_params(rcut=1.8)
    config["descriptor"].update(sel=[1, 2], precision="float64")
    config["fitting_net"]["precision"] = "float64"
    model = build(config).to(default_device()).eval()
    _, scales = model.get_descriptor().get_stat_mean_and_stddev()
    scales[:, 2] = 2
    request = execution.Request(("energy", "force", "virial"))
    target = execution.Target(default_device(), layout="selected", geometry_dtype=dtype)
    evaluate = execution.bind(model, request, target)
    assert evaluate.neighbor_slots == (1, 2)
    assert not evaluate.domain_outputs
    assert tuple(evaluate.input_specs) == (
        "frames",
        "offsets",
        "source",
        "image_shifts",
    )

    positions = torch.tensor(
        [[[0.25, 0, 0], [3.25, 0, 0]]], dtype=torch.float64, device=default_device()
    )
    types = torch.tensor([[0, 1]], device=default_device())
    cell = torch.eye(3, dtype=positions.dtype, device=default_device())[None] * 4
    frames = AtomicFrames(positions, types, cell=cell, pbc=True)
    source = types.new_tensor([-1, -1, 1, 0, -1, -1])
    shifts = types.new_zeros((6, 3))
    shifts[2, 0], shifts[3, 0] = -1, 1
    rows = {
        "offsets": types.new_tensor([0, 3, 6]),
        "source": source,
        "image_shifts": shifts,
    }
    with pytest.raises(ValueError, match="stable_ids"):
        evaluate(frames, **rows, stable_ids=types)
    source[2] = 0
    with pytest.raises(ValueError, match="type"):
        evaluate(frames, **rows)
    source[2] = 1
    result = evaluate(frames, **rows)
    assert result["force"].dtype == dtype
    # The image lies one angstrom to the left. The strain derivative
    # includes the image shift even though the source is three units away.
    torch.testing.assert_close(
        result["virial"][0, 0, 0].to(dtype), -result["force"][0, 1, 0]
    )
    source[1:3] = source[1:3].flip(0)
    shifts[1:3] = shifts[1:3].flip(0)
    compact = evaluate(frames, **rows)
    padded = execution.bind(
        model, request, execution.Target(default_device(), geometry_dtype=dtype)
    )(frames)
    for name in request.outputs:
        assert not torch.allclose(result[name], compact[name])
        torch.testing.assert_close(compact[name], padded[name])


def test_selected_binding_contract() -> None:
    """The same bound model defines trace and verification rows."""
    target = execution.Target(default_device(), layout="selected")
    request = execution.Request(("energy",))
    with pytest.raises(ValueError, match="selected neighbor slots"):
        execution.bind(build(_config()).to(default_device()).eval(), request, target)
    model = build(model_params()).to(default_device()).eval()
    with pytest.raises(ValueError, match="force differences"):
        execution.bind(
            model,
            execution.Request(("hvp",), hvp_method="finite_difference", step=0.01),
            target,
        )
    with pytest.raises(ValueError, match="internal graph plan"):
        execution.bind(model, request, target, graph_method="dense")
    with pytest.raises(ValueError, match="internal graph plan"):
        execution.bind(model, request, target, compile=True)
    evaluate = execution.bind(model, request, target)
    for sample in (sample_frames, verification_frames):
        frames = sample(evaluate, periodic=True)
        rows = verification_neighbors(evaluate, frames)
        assert tuple(rows) == tuple(evaluate.neighbor_specs)
        assert (rows["offsets"].diff() == sum(model.get_sel())).all()
        source = rows["source"]
        assert (source == -1).any() and (source >= 0).any()
        width = frames.positions.shape[1]
        occupied = (source >= 0) & (source < width)
        source[occupied] += width
        with pytest.raises(ValueError, match="frame"):
            evaluate(frames, **rows)
        source[occupied] -= width
        assert torch.isfinite(evaluate(frames, **rows)["energy"]).all()
