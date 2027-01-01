# SPDX-License-Identifier: LGPL-3.0-or-later
"""Input identity across preparation and consumption of a neighborhood."""

from dataclasses import (
    replace,
)

import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.search.vesin import (
    is_vesin_torch_available,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.session.objective import (
    training_frames,
)
from tests.cases.compositions.virtual_spin import (
    SPIN_DATA,
)
from tests.cases.data.spin import (
    four_atom_spin_inputs,
)
from tests.cases.model_inputs.dpa4c import (
    _config,
)
from tests.cases.model_inputs.se_a import (
    energy_model_params,
    se_e2_a_child,
)


@pytest.mark.parametrize("method", ["auto", "vesin"])
def test_prepared_full_cutoff(method: str) -> None:
    """An exact pair survives the search, but a pair one ulp farther does not."""
    if method == "vesin" and not is_vesin_torch_available("cpu"):
        pytest.skip("Vesin is unavailable")
    model = build(_config()).cpu().eval()
    evaluate = execution.bind(
        model,
        execution.Request(("energy",)),
        execution.Target(torch.device("cpu"), geometry_dtype=torch.float64),
        graph_method=method,
    )
    coord = torch.zeros((3, 3), dtype=torch.float64)
    coord[1, 0] = model.get_rcut()
    coord[2, 0] = -torch.nextafter(coord[1, 0], coord.new_tensor(torch.inf))
    types = torch.tensor([0, 1, 1])
    for frames in (
        AtomicFrames(coord[None], types[None]),
        training_frames(model, coord, types, n_node=torch.tensor([3])),
        training_frames(model, coord, types, n_node=torch.tensor([0, 3])),
    ):
        graph = evaluate.prepare_graph(frames).batch.graph
        edges = graph.edge_index[:, graph.edge_mask].T.tolist()
        assert sorted(edges) == [[0, 1], [1, 0]]


def test_prepared_frame_boundaries() -> None:
    """Moving the third atom to the first frame adds its bond to the first atom."""
    model = build(_config()).to(default_device()).eval()
    evaluate = execution.bind(
        model,
        execution.Request(("energy",)),
        execution.Target(default_device()),
        graph_method="dense",
    )
    coord = torch.zeros((5, 3), dtype=torch.float64, device=default_device())
    coord[:, 0] = coord.new_tensor([0, 8, 1, 12, 13])
    types = torch.tensor([0, 1, 0, 1, 0], device=default_device())
    counts = torch.tensor([2, 3], device=default_device())
    frames = training_frames(model, coord, types, n_node=counts)
    prepared = evaluate.prepare_graph(frames)
    rebuilt = training_frames(model, coord, types, n_node=counts)
    frames.slot_offsets[1] = 3
    with pytest.raises(ValueError, match="frame boundaries"):
        evaluate(frames, prepared_batch=prepared)
    torch.testing.assert_close(
        evaluate(rebuilt, prepared_batch=prepared)["energy"],
        evaluate(rebuilt)["energy"],
    )


def test_prepared_condition_identity() -> None:
    """Condition names identify views independently of mapping insertion order."""
    model = build(energy_model_params()).to(default_device()).eval()
    evaluate = execution.bind(
        model,
        execution.Request(("energy",)),
        execution.Target(default_device()),
        graph_method="dense",
    )
    positions = torch.zeros((1, 2, 3), dtype=torch.float64, device=default_device())
    positions[0, 1, 0] = 1
    types = torch.tensor([[0, 1]], device=default_device())
    frame = positions.new_ones((1, 1))
    atoms = positions.new_zeros((1, 2, 1))
    frames = AtomicFrames(
        positions, types, conditions={"fparam": frame, "aparam": atoms}
    )
    prepared = evaluate.prepare_graph(frames)
    reordered = replace(frames, conditions={"aparam": atoms, "fparam": frame})
    assert prepared.consume(evaluate, reordered) is prepared.batch
    swapped = replace(frames, conditions={"aparam": frame, "fparam": atoms})
    with pytest.raises(ValueError, match="different binding or frame batch"):
        prepared.consume(evaluate, swapped)
    atoms.add_(1)
    with pytest.raises(ValueError, match="different binding or frame batch"):
        prepared.consume(evaluate, frames)


@pytest.mark.parametrize("outputs", [("force_mag",), ("force", "force_mag", "virial")])
def test_prepared_virtual_sites(outputs: tuple[str, ...]) -> None:
    """Strain moves both partners together while spin moves only the virtual one."""
    model = build(SPIN_DATA).cpu().eval()
    coord, types, spin, _ = map(torch.from_numpy, four_atom_spin_inputs())
    cell = torch.eye(3, dtype=coord.dtype) * 7
    coord[0, 2] += cell[1]
    frames = AtomicFrames(
        torch.cat((coord, coord * 1.01)),
        types[0],
        cell=cell,
        pbc=True,
        conditions={"spin": spin[0]},
    )
    evaluate = execution.bind(
        model,
        execution.Request(outputs, parameter_gradients=outputs),
        execution.Target(coord.device, geometry_dtype=coord.dtype),
    )
    prepared = evaluate.prepare_graph(frames)
    expected = evaluate(frames)
    actual = evaluate(frames, prepared_batch=prepared)
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    for name in outputs:
        torch.testing.assert_close(actual[name], expected[name])
        assert expected[name].count_nonzero()
    gradients = [
        torch.autograd.grad(
            sum(result[name].square().sum() for name in outputs),
            parameters,
            allow_unused=True,
        )
        for result in (actual, expected)
    ]
    assert any(g is not None and g.count_nonzero() for g in gradients[1])
    torch.testing.assert_close(*gradients)
    with pytest.raises(ValueError, match="cell gradients"):
        evaluate.prepare_graph(replace(frames, cell=cell.requires_grad_()))


def _density_model() -> torch.nn.Module:
    return (
        build(
            {
                "type_map": ["O", "X"],
                "descriptor": se_e2_a_child() | {"sel": [2, 0], "env_protection": 0.1},
                "fitting_net": {
                    "type": "density",
                    "neuron": [4],
                    "precision": "float64",
                    "seed": 17,
                },
            }
        )
        .cpu()
        .eval()
    )


@pytest.mark.parametrize(
    ("method", "compile"), [(None, False), ("dense", False), (None, True)]
)
def test_density_point_boundaries(method: str | None, compile: bool) -> None:
    """Two shared points per frame differ from two points in the second frame."""
    coord = torch.zeros((2, 1, 3), dtype=torch.float64)
    grid = torch.tensor([[1.2, 0.1, 0.2], [0.3, 1.1, 0.2]], dtype=coord.dtype)
    frames = AtomicFrames(coord, torch.tensor([0]), conditions={"grid": grid})
    evaluate = execution.bind(
        _density_model(),
        execution.Request(("density",)),
        execution.Target(coord.device, geometry_dtype=coord.dtype),
        graph_method=method,
        compile=compile,
    )
    segmented = replace(
        frames, conditions={"grid": grid}, point_offsets=torch.tensor([0, 0, 2])
    )
    with pytest.raises(ValueError, match="padded grids"):
        evaluate(segmented)
    with pytest.raises(ValueError, match="padded grids"):
        evaluate.prepare_graph(segmented)
    prepared = evaluate.prepare_graph(frames)
    assert evaluate(frames, prepared_batch=prepared)["density"].numel() == 4
    with pytest.raises(ValueError, match="padded grids"):
        evaluate(segmented, prepared_batch=prepared)


def test_prepared_density_coordinates() -> None:
    """The query center and the source atom retain independent derivatives."""
    model = _density_model()
    coord = torch.zeros((1, 1, 3), dtype=torch.float64, requires_grad=True)
    grid = torch.tensor([[1.2, 0.1, 0.2]], dtype=coord.dtype, requires_grad=True)
    frames = AtomicFrames(coord, torch.tensor([0]), conditions={"grid": grid})
    evaluate = execution.bind(
        model,
        execution.Request(("density",), parameter_gradients=("density",)),
        execution.Target(coord.device, geometry_dtype=coord.dtype),
    )
    prepared = evaluate.prepare_graph(frames)
    expected = evaluate(frames)["density"]
    actual = evaluate(frames, prepared_batch=prepared)["density"]
    torch.testing.assert_close(actual, expected)
    reference = torch.autograd.grad(expected.sum(), (coord, grid))
    assert reference[0].count_nonzero()
    torch.testing.assert_close(reference[0][0], -reference[1])
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (coord, grid)), reference
    )


def test_prepared_molecular_coordinates() -> None:
    """Attention and local edges use the same packed rows around a vacancy."""
    molecule = {
        "type": "unimol",
        "encoder_layers": 1,
        "encoder_embed_dim": 8,
        "encoder_ffn_embed_dim": 8,
        "encoder_attention_heads": 2,
        "max_atoms": 4,
        "single_precision_basis": False,
        "precision": "float64",
        "seed": 17,
    }
    model = (
        build(
            {
                "type_map": ["C", "N"],
                "descriptor": {"type": "hybrid", "list": [molecule, se_e2_a_child()]},
                "fitting_net": {"neuron": [4], "precision": "float64", "seed": 4},
            }
        )
        .cpu()
        .eval()
    )
    coord = torch.tensor(
        [[[0.2, 0, 0.1], [0, 0, 0], [0.9, 0, 0], [0.2, -1.8, 0.6]]],
        dtype=torch.float64,
    )
    frames = AtomicFrames(coord, torch.tensor([0, -1, 1, 0]))
    request = execution.Request(("force", "virial", "atom_virial"))
    evaluate = execution.bind(
        model, request, execution.Target(coord.device, geometry_dtype=coord.dtype)
    )
    expected = evaluate(frames)
    actual = evaluate(frames, prepared_batch=evaluate.prepare_graph(frames))
    for name in request.outputs:
        torch.testing.assert_close(actual[name], expected[name])
    torch.testing.assert_close(actual["atom_virial"].sum(1), actual["virial"])
