# SPDX-License-Identifier: LGPL-3.0-or-later
"""Electronic and magnetic reference states in DPA4 atomic energies."""

from pathlib import (
    Path,
)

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
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.representation.features import (
    GraphFeatures,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.binding.vacuum import (
    fused_atom_bias,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.runtime.target import (
    kernel_target,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.compositions.vacuum_reference import (
    BIAS,
    CONFIG,
    PRESET,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
    message_sensitive_descriptor,
)
from tests.support.deployment.artifacts.responses import (
    assert_energy_response,
)


def make_model(vacuum_ref: bool = True, **options: dict | None) -> EnergyModel:
    model = build(
        {
            **CONFIG,
            "fitting_net": {**CONFIG["fitting_net"], "vacuum_ref": vacuum_ref},
            "preset_out_bias": PRESET,
            **options,
        }
    )
    model.atomic_model.descriptor = message_sensitive_descriptor(
        model.get_descriptor(), seed=3
    )
    bias = model.get_fitting_net().bias_atom_e
    bias.copy_(torch.as_tensor(BIAS, device=bias.device))
    return model.eval()


def cluster() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pair distinct frame conditions with permutations of the same elements."""
    generator = torch.Generator(device=default_device()).manual_seed(4)
    coord = (
        torch.randn(
            2, 6, 3, generator=generator, device=default_device(), dtype=torch.float64
        )
        * 1.2
    )
    types = torch.tensor([[0, 1, 1, 0, 1, 0], [1, 1, 0, 0, 1, 0]], device=coord.device)
    state = coord.new_tensor([[0, 1], [1, 2]])
    spin = torch.randn(
        coord.shape, generator=generator, device=coord.device, dtype=coord.dtype
    )
    return coord, types, state, spin * (types == 0)[..., None]


def atom_energies(
    model: EnergyModel,
    coord: torch.Tensor,
    atype: torch.Tensor,
    charge_spin: torch.Tensor,
    spin: torch.Tensor,
) -> torch.Tensor:
    return forward_graph(
        model,
        coord,
        atype,
        charge_spin=charge_spin,
        spin=spin,
        request=frozenset({"atom_energy"}),
    )["atom_energy"][..., 0]


@pytest.mark.parametrize("vacuum_ref", [False, True])
def test_non_spin_atomic_model_ignores_unused_spin(vacuum_ref: bool) -> None:
    """The statistics graph ignores spin inputs unused by its descriptor."""
    model = make_model(
        vacuum_ref=vacuum_ref, descriptor={**CONFIG["descriptor"], "use_spin": None}
    )
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.tensor([[0, 1]], dtype=torch.int64, device=default_device())
    graph = build_neighbor_graph(coord, atype, None, model.get_rcut())
    graph.edge_vec.requires_grad_(True)
    atype = atype.reshape(-1)
    expected = model.atomic_model(graph, atype)
    actual = model.atomic_model(
        graph, atype, spin=torch.ones_like(coord).reshape(-1, 3)
    )
    torch.testing.assert_close(actual["energy"], expected["energy"], rtol=0, atol=0)
    expected_grad = torch.autograd.grad(expected["energy"].sum(), graph.edge_vec)[0]
    assert expected_grad[graph.edge_mask].norm(dim=-1).min() > 1e-6
    actual_grad = torch.autograd.grad(actual["energy"].sum(), graph.edge_vec)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def test_isolated_atoms_and_reference_subtraction() -> None:
    """Every site loses the isolated prediction at the model's default state."""
    coord, types, state, spin = cluster()
    isolated = coord.new_zeros(2, 1, 3)
    species = types.new_tensor([[0], [1]])
    default = coord.new_tensor([[0, 1], [0, 1]])
    # Neutral oxygen and hydrogen carry two and one unpaired electrons.
    ground = coord.new_tensor([[[0, 0, 2]], [[0, 0, 1]]])
    bias = torch.as_tensor(BIAS, device=coord.device)
    plain = make_model(False)
    direct = atom_energies(plain, coord, types, state, spin)
    reference = atom_energies(plain, isolated, species, default, ground)
    expected = direct - (reference - bias)[:, 0][types]
    assert (reference - bias).abs().max() > 1e-8

    model = make_model()
    for folded in (False, True):
        if folded:
            model.fold_vacuum_reference()
            assert not model.get_fitting_net().vacuum_ref
        actual = atom_energies(model, coord, types, state, spin)
        single = atom_energies(model, isolated, species, default, ground)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(single, bias, rtol=1e-10, atol=1e-10)

    # The fitted bias alone carries no reference, even if subtraction is requested.
    unreferenced = make_model(preset_out_bias=None)
    assert not unreferenced.get_fitting_net().needs_vacuum_descriptor()
    torch.testing.assert_close(
        atom_energies(unreferenced, coord, types, state, spin),
        direct,
        rtol=1e-12,
        atol=1e-12,
    )


def test_additive_bias_matches_folded_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fused evaluation subtracts independent site and on-site terms exactly once."""
    atomic = make_model().atomic_model
    descriptor = atomic.descriptor
    original = fused_atom_bias(atomic, atomic)
    call_graph = descriptor.call_graph

    def with_energy(
        graph: NeighborGraph, atype: torch.Tensor, **kwargs: object
    ) -> GraphFeatures:
        features = call_graph(graph, atype, **kwargs)
        return features._replace(
            site_energy=(atype[:, None] + 2).to(features.invariant)
        )

    monkeypatch.setattr(descriptor, "call_graph", with_energy)
    monkeypatch.setattr(descriptor, "has_onsite_spin_energy", lambda: True)
    monkeypatch.setattr(
        descriptor,
        "onsite_spin_energy",
        lambda spin, atype: spin.square().sum(dim=-1, keepdim=True),
    )
    expected = original - original.new_tensor([2 + 2**2, 3 + 1**2])
    torch.testing.assert_close(fused_atom_bias(atomic, atomic), expected)
    atomic.fold_vacuum_reference()
    torch.testing.assert_close(fused_atom_bias(atomic, atomic), expected)


def test_preset_conditions_survive_roundtrip_and_folding() -> None:
    """An isolated atom recovers its bias only at the specified state and moment."""
    preset = {
        "energy": {
            "O": {"value": -3.0, "charge": 0, "multiplicity": 3, "spin": 1.25},
            "H": {"value": 0.5, "charge": 0, "multiplicity": 2},
        }
    }
    model = make_model(preset_out_bias=preset)
    restored = EnergyModel.deserialize(model.serialize()).eval()
    bias = torch.as_tensor(BIAS, device=default_device())
    coord = bias.new_zeros(2, 1, 3)
    types = torch.tensor([[0], [1]], device=bias.device)
    state = bias.new_tensor([[0, 3], [0, 2]])
    # Isolated energy is independent of the direction of the reference moment.
    spin = bias.new_tensor([[[1.25, 0, 0]], [[0, 0, 1]]])
    torch.testing.assert_close(restored.atomic_model.vacuum_charge_spin, state)
    torch.testing.assert_close(
        restored.atomic_model.vacuum_spin[:, 2], spin.new_tensor([1.25, 1])
    )
    other = atom_energies(restored, coord, types, state.new_tensor([[0, 1]] * 2), spin)
    assert torch.all((other - bias).abs() > 1e-8)
    ground = spin.clone()
    ground[0, 0, 0] = 2.0
    other = atom_energies(restored, coord, types, state, ground)
    assert (other[0, 0] - bias[0, 0]).abs() > 1e-8
    restored.fold_vacuum_reference()
    for potential in (model, restored):
        energy = atom_energies(potential, coord, types, state, spin)
        torch.testing.assert_close(energy, bias, rtol=1e-10, atol=1e-10)


def test_default_reference_for_non_element_types() -> None:
    """An explicitly named moment supplies the spin for a non-element type."""
    config = {
        **CONFIG,
        "type_map": ["O", "Fe_U"],
        "descriptor": {**CONFIG["descriptor"], "ntypes": 2},
        "preset_out_bias": {
            "energy": {
                "O": float(BIAS[0, 0]),
                "Fe_U": {"value": float(BIAS[1, 0]), "spin": 4.0},
            }
        },
        "fitting_net": {**CONFIG["fitting_net"], "vacuum_ref": True},
    }
    model = build(config)
    state = model.atomic_model.vacuum_charge_spin
    spin = model.atomic_model.vacuum_spin
    torch.testing.assert_close(state, state.new_tensor([[0, 1], [0, 1]]))
    torch.testing.assert_close(spin[1], spin.new_tensor([0, 0, 4]))


def test_fold_after_removing_the_only_preset_element() -> None:
    """An element subset preserves the fitting's isolated-atom subtraction."""
    model = build(
        {
            **CONFIG,
            "descriptor": {**CONFIG["descriptor"], "precision": "float32"},
            "fitting_net": {**CONFIG["fitting_net"], "vacuum_ref": True},
            "preset_out_bias": {"energy": {"O": -3.0}},
        }
    ).eval()
    model.change_type_map(["H"])
    restored = EnergyModel.deserialize(model.serialize()).to(default_device()).eval()
    restored.fold_vacuum_reference()
    coord = torch.zeros((1, 1, 3), device=default_device(), dtype=torch.float64)
    energy = atom_energies(
        restored,
        coord,
        torch.zeros((1, 1), device=coord.device, dtype=torch.long),
        coord.new_tensor([[0, 1]]),
        torch.zeros_like(coord),
    )
    torch.testing.assert_close(energy, torch.zeros_like(energy), rtol=0, atol=1e-6)


def test_fold_vacuum_reference_keeps_cpu_residency() -> None:
    """The fold keeps the tracing model on CPU even under a different target."""
    model = make_model().cpu()
    with kernel_target(torch.device("meta")):
        model.fold_vacuum_reference()
    assert not model.get_fitting_net().vacuum_ref
    for name, tensor in (*model.named_parameters(), *model.named_buffers()):
        assert tensor.device.type == "cpu", name


def test_appended_and_isolated_frames_share_the_vacuum_descriptor() -> None:
    """The reference rows appended to a graph equal the single-atom-frame descriptor."""
    atomic = make_model().atomic_model
    coord, types, state, spin = cluster()
    graph = build_neighbor_graph(coord, types, None, atomic.get_rcut(), with_csr=True)
    graph, all_types, state, moments = atomic.append_vacuum_frames(
        graph, types.flatten(), state, spin.flatten(0, 1)
    )
    features = atomic.descriptor.call_graph(
        graph,
        all_types,
        type_embedding=atomic.descriptor.graph_type_embedding_table(),
        spin=moments,
        charge_spin=state,
    ).invariant
    torch.testing.assert_close(
        features[types.numel() :], atomic.vacuum_descriptor(), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("numb_fparam", [0, 1], ids=["static", "frame-conditioned"])
def test_export_vacuum_reference(numb_fparam: int, tmp_path: Path) -> None:
    """Export folds the static part of the reference and leaves the source intact."""
    config = dpa4_model_config()
    config["fitting_net"].update(vacuum_ref=True, numb_fparam=numb_fparam)
    model = make_model(
        descriptor=config["descriptor"], fitting_net=config["fitting_net"]
    )
    bias = torch.as_tensor(BIAS, device=default_device())
    # The first O-H pair interacts. The last two atoms lie outside every cutoff.
    coord = bias.new_tensor(
        [[[0, 0, 0], [1.2, 0.3, 0], [10, 0, 0], [20, 0, 0]]]
    ).repeat(2, 1, 1)
    types = torch.tensor([[0, 1, 0, 1]] * 2, device=coord.device)
    frame = coord.new_tensor([[0.3], [-1.1]]) if numb_fparam else None
    expected = forward_graph(model, coord, types, fparam=frame)
    path = tmp_path / "vacuum.pt2"
    outputs = ("energy", "atom_energy", "force", "virial")
    request = execution.Request(outputs=outputs)
    deploy.freeze(model, path, entries=((request, execution.Target(default_device())),))
    conditions = {} if frame is None else {"fparam": frame}
    with infer.open_session(path) as session:
        result = session.prepare(outputs=outputs)(
            AtomicFrames(coord, types, conditions=conditions)
        )
    assert_energy_response(result, expected, outputs)
    actual = result["atom_energy"].unsqueeze(-1)
    torch.testing.assert_close(actual, expected["atom_energy"], rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(
        actual[:, 2:], bias.expand(2, -1, -1), rtol=1e-8, atol=1e-8
    )
    if numb_fparam:
        assert not torch.allclose(actual[0, :2], actual[1, :2])
    fitting = model.get_fitting_net()
    assert fitting.needs_vacuum_descriptor()
    torch.testing.assert_close(fitting.bias_atom_e, bias, rtol=0, atol=0)


def test_reference_rows_follow_a_padded_node_axis() -> None:
    """Padding nodes after the real frames leave the reference conditioning intact."""
    coord, atype, charge_spin, spin = cluster()
    atomic_model = make_model().atomic_model
    graph = build_neighbor_graph(coord, atype, None, atomic_model.get_rcut())
    atype_flat = atype.reshape(-1)
    spin_flat = spin.reshape(-1, 3).requires_grad_()
    reference = atomic_model(
        graph, atype_flat, charge_spin=charge_spin, spin=spin_flat
    )["energy"]

    # None of the tail rows belongs to a frame, regardless of its stored type.
    atype_padded = torch.cat([atype_flat, atype_flat.new_tensor([0, -1, 17])]).to(
        torch.int8
    )
    spin_padded = torch.cat([spin_flat, spin_flat.new_full((3, 3), torch.nan)])
    padded = atomic_model(
        graph, atype_padded, charge_spin=charge_spin, spin=spin_padded
    )["energy"]
    count = atype_flat.numel()
    torch.testing.assert_close(padded[:count], reference, rtol=1e-12, atol=1e-12)
    assert not padded[count:].count_nonzero()
    (grad,) = torch.autograd.grad(reference.sum(), spin_flat)
    (padded_grad,) = torch.autograd.grad(padded.sum(), spin_padded)
    torch.testing.assert_close(padded_grad[:count], grad)
    assert not padded_grad[count:].count_nonzero()
