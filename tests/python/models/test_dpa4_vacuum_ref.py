# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolated-atom reference of a DPA4 model on the graph route.

Each reference atom uses the charge and multiplicity specified in the preset
or the model defaults. Unless the preset supplies a spin moment, the neutral
ground-state atom contributes one Bohr magneton per unpaired electron.
An isolated atom under these conditions contributes exactly its bias. A cluster
differs from the unreferenced model by the sum of isolated-atom predictions.
"""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.features import (
    GraphFeatures,
)
from deepmd.dpmodel.elements.vacuum_reference import (
    reference_spin,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_neighbor_graph,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.vacuum import (
    fused_atom_bias,
)
from deepmd.infer import (
    DeepPot,
)

from ...cases.models.vacuum_reference import (
    BIAS,
    CONFIG,
    PRESET,
    TYPE_MAP,
)
from ..support.dpa4_parity import (
    message_sensitive_descriptor,
)


def make_model(vacuum_ref: bool, preset: bool | dict = True) -> EnergyModel:
    config = {
        **CONFIG,
        "fitting_net": {**CONFIG["fitting_net"], "vacuum_ref": vacuum_ref},
    }
    if preset:
        config["preset_out_bias"] = PRESET if preset is True else preset
    return _initialized_model(config)


def _initialized_model(config: dict) -> EnergyModel:
    model = get_model(config)
    model.atomic_model.descriptor = message_sensitive_descriptor(
        model.atomic_model.descriptor, seed=3
    )
    fitting = model.atomic_model.fitting_net
    with torch.no_grad():
        fitting.bias_atom_e.copy_(
            torch.as_tensor(BIAS, dtype=fitting.bias_atom_e.dtype)
        )
    return model.to(env.DEVICE).eval()


def tensor(array: np.ndarray, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.as_tensor(array, dtype=dtype, device=env.DEVICE)


def atom_energies(
    model: EnergyModel,
    coord: np.ndarray,
    atype: np.ndarray,
    charge_spin: np.ndarray,
    spin: np.ndarray,
) -> np.ndarray:
    ret = model.call_common(
        tensor(coord),
        tensor(atype, torch.long),
        None,
        charge_spin=tensor(charge_spin),
        spin=tensor(spin),
    )
    return ret["energy"][..., 0].detach().cpu().numpy()


@pytest.mark.parametrize("vacuum_ref", [False, True])  # isolated-atom reference
def test_non_spin_atomic_model_ignores_unused_spin(vacuum_ref: bool) -> None:
    """The statistics graph ignores spin inputs unused by its descriptor."""
    config = {
        **CONFIG,
        "descriptor": {**CONFIG["descriptor"], "use_spin": None},
        "fitting_net": {**CONFIG["fitting_net"], "vacuum_ref": vacuum_ref},
        "preset_out_bias": PRESET,
    }
    model = _initialized_model(config)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64, device=env.DEVICE
    )
    atype = torch.tensor([[0, 1]], dtype=torch.int64, device=env.DEVICE)
    graph = build_neighbor_graph(coord, atype, None, model.get_rcut())
    graph.edge_vec.requires_grad_(True)
    atype = atype.reshape(-1)
    expected = model.atomic_model.forward_common_atomic_graph(graph, atype)
    actual = model.atomic_model.forward_common_atomic_graph(
        graph, atype, spin=torch.ones_like(coord).reshape(-1, 3)
    )
    torch.testing.assert_close(actual["energy"], expected["energy"], rtol=0, atol=0)
    expected_grad = torch.autograd.grad(expected["energy"].sum(), graph.edge_vec)[0]
    assert expected_grad[graph.edge_mask].norm(dim=-1).min() > 1e-6
    actual_grad = torch.autograd.grad(actual["energy"].sum(), graph.edge_vec)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def test_isolated_atoms_and_reference_subtraction() -> None:
    rng = np.random.default_rng(0)
    coord = rng.normal(size=(2, 6, 3)) * 1.2
    atype = np.array([[0, 1, 1, 0, 1, 0], [1, 1, 0, 0, 1, 0]])
    charge_spin = np.array([[0.0, 1.0], [1.0, 2.0]])
    spin = rng.normal(size=(2, 6, 3)) * (atype == 0)[..., None]
    iso_coord = np.zeros((2, 1, 3))
    iso_atype = np.array([[0], [1]])
    vac = make_model(True)
    ref = make_model(False)
    # the preset names no condition, so the reference is the default one
    iso_charge_spin = vac.atomic_model.vacuum_charge_spin.cpu().numpy()
    iso_spin = reference_spin(TYPE_MAP)[:, None, :]

    np.testing.assert_array_equal(iso_charge_spin, [[0.0, 1.0], [0.0, 1.0]])
    isolated = atom_energies(vac, iso_coord, iso_atype, iso_charge_spin, iso_spin)
    np.testing.assert_allclose(isolated, BIAS, rtol=1e-10, atol=1e-10)
    # the reference removes the isolated-atom network output of every atom,
    # whatever the charge, spin and geometry of the cluster
    e_vac = atom_energies(vac, coord, atype, charge_spin, spin)
    e_ref = atom_energies(ref, coord, atype, charge_spin, spin)
    iso_ref = atom_energies(ref, iso_coord, iso_atype, iso_charge_spin, iso_spin)[:, 0]
    expected = e_ref - (iso_ref - BIAS[:, 0])[atype]
    np.testing.assert_allclose(e_vac, expected, rtol=1e-10, atol=1e-10)
    # the conditioning is essential: a differently conditioned isolated atom
    # carries a learned deviation from the bias
    other = atom_energies(
        vac,
        iso_coord,
        iso_atype,
        np.array([[0.0, 1.0], [0.0, 1.0]]),
        np.zeros((2, 1, 3)),
    )
    assert np.abs(other[0, 0] - BIAS[0, 0]) > 1e-8

    vac.fold_vacuum_reference()
    assert not vac.atomic_model.fitting_net.vacuum_ref
    np.testing.assert_allclose(
        atom_energies(vac, coord, atype, charge_spin, spin),
        e_vac,
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        atom_energies(vac, iso_coord, iso_atype, iso_charge_spin, iso_spin),
        isolated,
        rtol=1e-10,
        atol=1e-10,
    )

    # A fitted bias carries no reference even when the feature is requested.
    unreferenced = make_model(True, preset=False)
    fitting = unreferenced.atomic_model.fitting_net
    assert not fitting.vacuum_ref and not fitting.needs_vacuum_descriptor()
    np.testing.assert_allclose(
        atom_energies(unreferenced, coord, atype, charge_spin, spin),
        e_ref,
        rtol=1e-12,
        atol=1e-12,
    )


def test_additive_bias_matches_folded_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fused evaluation subtracts independent site and on-site terms exactly once."""
    atomic = make_model(True).atomic_model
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


def test_reference_atom_takes_the_spin_moment_of_the_preset() -> None:
    """An isolated atom carries its preset energy at the moment named with it."""
    moment = 1.25
    preset = {"energy": {"O": {"value": float(BIAS[0, 0]), "spin": moment}, "H": 0.5}}
    model = make_model(True, preset)
    iso_coord = np.zeros((2, 1, 3))
    iso_atype = np.array([[0], [1]])
    iso_charge_spin = model.atomic_model.vacuum_charge_spin.cpu().numpy()
    # the direction of the moment is immaterial for an isolated atom
    named = np.array([[[moment, 0.0, 0.0]], [[0.0, 0.0, 0.0]]])
    ground = reference_spin(TYPE_MAP)[:, None, :]

    def energies(spin: np.ndarray) -> np.ndarray:
        return atom_energies(model, iso_coord, iso_atype, iso_charge_spin, spin)[:, 0]

    np.testing.assert_allclose(energies(named), BIAS[:, 0], rtol=1e-10, atol=1e-10)
    # the unpaired-electron count is another moment, with a learned deviation
    assert abs(energies(ground)[0] - BIAS[0, 0]) > 1e-8
    # the record keeps the moment, and the fold evaluates the reference at it
    restored = EnergyModel.deserialize(model.serialize()).to(env.DEVICE).eval()
    np.testing.assert_array_equal(
        restored.atomic_model.vacuum_spin.cpu().numpy()[:, 2], [moment, 1.0]
    )
    model.fold_vacuum_reference()
    np.testing.assert_allclose(energies(named), BIAS[:, 0], rtol=1e-10, atol=1e-10)


def test_reference_condition_named_by_the_preset() -> None:
    """A table that names the state of its isolated atoms sets the reference."""
    preset = {
        "energy": {
            "O": {"value": float(BIAS[0, 0]), "charge": 0, "multiplicity": 3},
            "H": {"value": float(BIAS[1, 0]), "charge": 0, "multiplicity": 2},
        }
    }
    model = make_model(True, preset)
    np.testing.assert_array_equal(
        model.atomic_model.vacuum_charge_spin.cpu().numpy(),
        [[0.0, 3.0], [0.0, 2.0]],
    )
    iso_coord = np.zeros((2, 1, 3))
    iso_atype = np.array([[0], [1]])
    iso_spin = reference_spin(TYPE_MAP)[:, None, :]
    # an isolated atom in the named state has exactly its preset energy
    np.testing.assert_allclose(
        atom_energies(
            model, iso_coord, iso_atype, np.array([[0.0, 3.0], [0.0, 2.0]]), iso_spin
        ),
        BIAS[:, 0][:, None],
        rtol=1e-10,
        atol=1e-10,
    )
    # the named state, not the frame condition, is the reference: a frame in
    # the default condition is a learned deviation from it
    other = atom_energies(
        model, iso_coord, iso_atype, np.array([[0.0, 1.0]] * 2), iso_spin
    )
    assert np.all(np.abs(other[:, 0] - BIAS[:, 0]) > 1e-8)
    # the record keeps the condition, so a rebuild references the same atoms
    restored = EnergyModel.deserialize(model.serialize()).to(env.DEVICE).eval()
    np.testing.assert_array_equal(
        restored.atomic_model.vacuum_charge_spin.cpu().numpy(),
        [[0.0, 3.0], [0.0, 2.0]],
    )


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
    model = get_model(config)
    np.testing.assert_array_equal(
        model.atomic_model.vacuum_charge_spin.cpu().numpy(),
        [[0.0, 1.0], [0.0, 1.0]],
    )
    np.testing.assert_array_equal(
        model.atomic_model.vacuum_spin[1].cpu().numpy(), [0.0, 0.0, 4.0]
    )


def test_fold_after_removing_the_only_preset_element() -> None:
    """An element subset preserves the fitting's isolated-atom subtraction."""
    model = get_model(
        {
            **CONFIG,
            "descriptor": {**CONFIG["descriptor"], "precision": "float32"},
            "fitting_net": {**CONFIG["fitting_net"], "vacuum_ref": True},
            "preset_out_bias": {"energy": {"O": -3.0}},
        }
    ).eval()
    model.change_type_map(["H"])
    restored = EnergyModel.deserialize(model.serialize()).to(env.DEVICE).eval()
    restored.fold_vacuum_reference()
    energy = atom_energies(
        restored,
        np.zeros((1, 1, 3)),
        np.array([[0]]),
        np.array([[0.0, 1.0]]),
        np.zeros((1, 1, 3)),
    )
    np.testing.assert_allclose(energy, 0.0, atol=1e-6)


def test_fold_vacuum_reference_keeps_cpu_residency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Folding on CPU must leave every parameter and buffer on CPU.

    Export moves the model to the CPU tracing device before folding. The fold
    replaces ``bias_atom_e`` (and may set ``vacuum_table``) through numpy
    assignment; those buffers must not jump back to ``env.DEVICE``.
    """
    model = make_model(True).to("cpu")
    monkeypatch.setattr(env, "DEVICE", torch.device("meta"))
    model.fold_vacuum_reference()
    assert not model.atomic_model.fitting_net.vacuum_ref
    for name, tensor in model.named_parameters():
        assert tensor.device.type == "cpu", name
    for name, tensor in model.named_buffers():
        if tensor is None:
            continue
        assert tensor.device.type == "cpu", name


def test_appended_and_isolated_frames_share_the_vacuum_descriptor() -> None:
    """The reference rows appended to a graph equal the single-atom-frame descriptor."""
    model = make_model(vacuum_ref=True)
    am = model.atomic_model
    rng = np.random.default_rng(5)
    coord = torch.as_tensor(
        rng.normal(size=(1, 4, 3)) * 1.2, dtype=torch.float64, device=env.DEVICE
    )
    atype = torch.as_tensor([[0, 1, 1, 0]], dtype=torch.long, device=env.DEVICE)
    graph = build_neighbor_graph(
        coord, atype, None, CONFIG["descriptor"]["rcut"], with_csr=True
    )
    charge_spin = torch.as_tensor([[0.0, 1.0]], dtype=torch.float64, device=env.DEVICE)
    spin = torch.as_tensor(
        rng.normal(size=(4, 3)), dtype=torch.float64, device=env.DEVICE
    )
    graph, atype_all, charge_spin, spin = am.append_vacuum_frames(
        graph, atype.reshape(-1), charge_spin, spin
    )
    gg = am.descriptor.call_graph(
        graph,
        atype_all,
        type_embedding=am.descriptor.graph_type_embedding_table(),
        spin=spin,
        charge_spin=charge_spin,
    ).invariant
    np.testing.assert_allclose(
        gg[4:].detach().cpu().numpy(),
        am.vacuum_descriptor().detach().cpu().numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def freeze_model(tmp_path: Path, numb_fparam: int) -> tuple[EnergyModel, Path]:
    """Freeze a vacuum-referenced model without charge/spin conditioning."""
    import copy

    from deepmd.execution.bindings.state import (
        ModelState,
    )
    from deepmd.export.checkpoint import (
        export_checkpoint,
    )

    config = copy.deepcopy(CONFIG)
    for key in ("use_spin", "add_chg_spin_ebd", "default_chg_spin"):
        config["descriptor"].pop(key)
    config["fitting_net"].update({"vacuum_ref": True, "numb_fparam": numb_fparam})
    config["preset_out_bias"] = PRESET
    model = _initialized_model(config)
    wrapper = ModelState(model, model_params=copy.deepcopy(config))
    ckpt = tmp_path / "vacuum.pt"
    torch.save({"model": wrapper.state_dict()}, ckpt)
    frozen = tmp_path / "vacuum.pte"
    export_checkpoint(model=str(ckpt), output=str(frozen))
    return model, frozen


def eager_energies(
    model: EnergyModel,
    coord: np.ndarray,
    atype: np.ndarray,
    fparam: np.ndarray | None = None,
) -> np.ndarray:
    kwargs = {}
    if fparam is not None:
        kwargs["fparam"] = tensor(fparam)
    ret = model.call_common(
        tensor(coord),
        tensor(atype[None], torch.long),
        None,
        **kwargs,
    )
    return ret["energy"][..., 0].detach().cpu().numpy().reshape(-1)


@pytest.mark.parametrize("numb_fparam", [0, 1])
def test_freeze_vacuum_reference(tmp_path: Path, numb_fparam: int) -> None:
    """The graph uses a static bias or a frame-conditioned reference table."""
    from deepmd.execution.bindings.models import (
        BaseModel,
    )
    from deepmd.export.serialization import (
        serialize_from_file,
    )

    model, frozen = freeze_model(tmp_path, numb_fparam)
    # The portable record must retain the original bias for subsequent exports.
    data = serialize_from_file(str(frozen))
    restored = BaseModel.deserialize(data["model"])
    fitting = restored.atomic_model.fitting_net
    assert fitting.needs_vacuum_descriptor()
    np.testing.assert_allclose(fitting.bias_atom_e.detach().cpu().numpy(), BIAS)

    coord = np.random.default_rng(2).normal(size=(1, 6, 3)) * 1.2
    atype = np.array([0, 1, 1, 0, 1, 0])
    conditions = (np.array([[0.3]]), np.array([[-1.1]])) if numb_fparam else (None,)
    with DeepPot(str(frozen)) as dp:
        assert dp.session.get_ntypes() == 2
        for fparam in conditions:
            for itype in range(2):
                _, _, _, atom_energy, _ = dp.eval(
                    np.zeros((1, 1, 3)),
                    None,
                    np.array([itype]),
                    atomic=True,
                    fparam=fparam,
                )
                np.testing.assert_allclose(
                    atom_energy.reshape(-1), BIAS[itype], rtol=1e-8, atol=1e-8
                )
            _, _, _, atom_energy, _ = dp.eval(
                coord, None, atype, atomic=True, fparam=fparam
            )
            np.testing.assert_allclose(
                atom_energy.reshape(-1),
                eager_energies(model, coord, atype, fparam),
                rtol=1e-8,
                atol=1e-8,
            )


def test_reference_rows_follow_a_padded_node_axis() -> None:
    """Padding nodes after the real frames leave the reference conditioning intact."""
    rng = np.random.default_rng(4)
    coord = tensor(rng.normal(size=(2, 6, 3)) * 1.2)
    atype = tensor(np.array([[0, 1, 1, 0, 1, 0], [1, 1, 0, 0, 1, 0]]), torch.long)
    charge_spin = tensor(np.array([[0.0, 1.0], [1.0, 2.0]]))
    spin = tensor(rng.normal(size=(2, 6, 3)) * (atype.cpu().numpy() == 0)[..., None])
    model = make_model(True)
    atomic_model = model.atomic_model
    graph = build_neighbor_graph(coord, atype, None, CONFIG["descriptor"]["rcut"])
    atype_flat = atype.reshape(-1)
    spin_flat = spin.reshape(-1, 3).requires_grad_()
    reference = atomic_model.forward_common_atomic_graph(
        graph, atype_flat, charge_spin=charge_spin, spin=spin_flat
    )["energy"]

    # None of the tail rows belongs to a frame, regardless of its stored type.
    atype_padded = torch.cat([atype_flat, atype_flat.new_tensor([0, -1, 17])]).to(
        torch.int8
    )
    spin_padded = torch.cat([spin_flat, spin_flat.new_full((3, 3), torch.nan)])
    padded = atomic_model.forward_common_atomic_graph(
        graph, atype_padded, charge_spin=charge_spin, spin=spin_padded
    )["energy"]
    count = atype_flat.numel()
    torch.testing.assert_close(padded[:count], reference, rtol=1e-12, atol=1e-12)
    assert not padded[count:].count_nonzero()
    (grad,) = torch.autograd.grad(reference.sum(), spin_flat)
    (padded_grad,) = torch.autograd.grad(padded.sum(), spin_padded)
    torch.testing.assert_close(padded_grad[:count], grad)
    assert not padded_grad[count:].count_nonzero()
