# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolated-atom reference of a DPA4 model on the pt_expt graph route.

The reference node of every type is conditioned as its reference atom: the
charge/spin condition the preset names or the default condition for the
charge/spin conditioning, and a spin vector of one Bohr magneton per unpaired
electron for the native spin. An isolated atom under these conditions
contributes exactly its bias, and any cluster differs from the unreferenced
model by the isolated-atom network output of its atoms.
"""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.make_base_descriptor import (
    GraphFeatures,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    NeighborGraph,
    build_neighbor_graph,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.pt_expt.model import (
    EnergyModel,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.make_model import (
    fused_atom_bias,
)
from deepmd.pt_expt.utils import (
    env,
)
from deepmd.utils.vacuum_reference import (
    reference_spin,
)

from ...dpa4_fixtures import (
    jitter_zero_arrays,
)

TYPE_MAP = ["O", "H"]
BIAS = np.array([[-3.0], [0.5]])
CONFIG = {
    "type": "dpa4",
    "type_map": TYPE_MAP,
    "descriptor": {
        "type": "dpa4",
        "sel": 20,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "precision": "float64",
        "seed": 1,
        "use_spin": [True, False],
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0, 1],
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [16],
        "precision": "float64",
        "seed": 1,
    },
}


PRESET = {"energy": {"O": float(BIAS[0, 0]), "H": float(BIAS[1, 0])}}


def make_model(vacuum_ref: bool, preset: bool | dict = True) -> EnergyModel:
    config = {
        **CONFIG,
        "fitting_net": {**CONFIG["fitting_net"], "vacuum_ref": vacuum_ref},
    }
    if preset:
        config["preset_out_bias"] = PRESET if preset is True else preset
    model = get_model(config)
    data = jitter_zero_arrays(
        model.atomic_model.descriptor.serialize(), np.random.default_rng(3)
    )
    model.atomic_model.descriptor = DescrptDPA4.deserialize(data)
    fitting = model.atomic_model.fitting_net
    with torch.no_grad():
        fitting.bias_atom_e.copy_(
            torch.as_tensor(BIAS, dtype=fitting.bias_atom_e.dtype)
        )
    return model.to(env.DEVICE).eval()


def atom_energies(
    model: EnergyModel,
    coord: np.ndarray,
    atype: np.ndarray,
    charge_spin: np.ndarray,
    spin: np.ndarray,
) -> np.ndarray:
    def tensor(array: np.ndarray, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        return torch.as_tensor(array, dtype=dtype, device=env.DEVICE)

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
    model = get_model(config).to(env.DEVICE).eval()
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

    # an isolated atom under its reference condition contributes exactly its bias
    np.testing.assert_allclose(
        atom_energies(vac, iso_coord, iso_atype, iso_charge_spin, iso_spin),
        BIAS[:, 0][:, None],
        rtol=1e-10,
        atol=1e-10,
    )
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


def test_compiled_graphs_follow_the_reference_moment() -> None:
    """Branches sharing their networks share a compiled graph only at equal moments."""
    from deepmd.pt_expt.train.training import (
        _get_model_structure_key,
    )

    def branch(moment: float) -> EnergyModel:
        return make_model(
            True, {"energy": {"O": {"value": -3.0, "spin": moment}, "H": 0.5}}
        )

    first, twin, other = branch(1.0), branch(1.0), branch(3.0)
    for model in (twin, other):
        model.atomic_model.descriptor = first.atomic_model.descriptor
        model.atomic_model.fitting_net = first.atomic_model.fitting_net
    assert _get_model_structure_key(twin) == _get_model_structure_key(first)
    assert _get_model_structure_key(other) != _get_model_structure_key(first)


def test_fold_reproduces_the_referenced_model() -> None:
    """Folding the reference into the bias keeps every energy and drops the rows."""
    rng = np.random.default_rng(1)
    coord = rng.normal(size=(2, 6, 3)) * 1.2
    atype = np.array([[0, 1, 1, 0, 1, 0], [1, 1, 0, 0, 1, 0]])
    charge_spin = np.array([[0.0, 1.0], [1.0, 2.0]])
    spin = rng.normal(size=(2, 6, 3)) * (atype == 0)[..., None]
    iso_coord = np.zeros((2, 1, 3))
    iso_atype = np.array([[0], [1]])
    model = make_model(True)
    iso_charge_spin = model.atomic_model.vacuum_charge_spin.cpu().numpy()
    iso_spin = reference_spin(TYPE_MAP)[:, None, :]
    e_cluster = atom_energies(model, coord, atype, charge_spin, spin)
    e_iso = atom_energies(model, iso_coord, iso_atype, iso_charge_spin, iso_spin)

    model.fold_vacuum_reference()
    assert not model.atomic_model.fitting_net.vacuum_ref
    np.testing.assert_allclose(
        atom_energies(model, coord, atype, charge_spin, spin),
        e_cluster,
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        atom_energies(model, iso_coord, iso_atype, iso_charge_spin, iso_spin),
        e_iso,
        rtol=1e-10,
        atol=1e-10,
    )


def test_reference_condition_named_by_the_preset() -> None:
    """A table that names the state of its isolated atoms sets the reference."""
    # the atom hydrogens of a table are doublets, the oxygens triplets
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


def test_reference_condition_of_a_table_without_one_is_the_default() -> None:
    """A table that names no state references the default condition."""
    # the preset of this module names no condition, so every type takes the
    # default condition of the descriptor, whatever its element
    model = make_model(True)
    np.testing.assert_array_equal(
        model.atomic_model.vacuum_charge_spin.cpu().numpy(),
        [[0.0, 1.0], [0.0, 1.0]],
    )
    iso_coord = np.zeros((2, 1, 3))
    iso_atype = np.array([[0], [1]])
    iso_spin = reference_spin(TYPE_MAP)[:, None, :]
    np.testing.assert_allclose(
        atom_energies(
            model, iso_coord, iso_atype, np.array([[0.0, 1.0]] * 2), iso_spin
        ),
        BIAS[:, 0][:, None],
        rtol=1e-10,
        atol=1e-10,
    )
    # a type that is no element needs no name either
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


def test_compiled_graphs_follow_the_reference_condition() -> None:
    """Branches sharing their networks share a graph only at equal references."""
    from deepmd.pt_expt.train.training import (
        _get_model_structure_key,
    )

    def branch(multiplicity: int) -> EnergyModel:
        return make_model(
            True,
            {
                "energy": {
                    "O": {
                        "value": float(BIAS[0, 0]),
                        "charge": 0,
                        "multiplicity": multiplicity,
                    },
                    "H": float(BIAS[1, 0]),
                }
            },
        )

    first, twin, other = branch(3), branch(3), branch(1)
    for model in (twin, other):
        model.atomic_model.descriptor = first.atomic_model.descriptor
        model.atomic_model.fitting_net = first.atomic_model.fitting_net
    assert _get_model_structure_key(twin) == _get_model_structure_key(first)
    assert _get_model_structure_key(other) != _get_model_structure_key(first)


def test_fold_vacuum_reference_keeps_cpu_residency(monkeypatch) -> None:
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


def test_dense_and_graph_routes_share_the_vacuum_descriptor() -> None:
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


def freeze_model(
    tmp_path, numb_fparam: int, suffix: str = ".pt2"
) -> tuple[EnergyModel, DeepPot]:
    """Freeze a vacuum-referenced model without charge/spin conditioning."""
    import copy

    from deepmd.pt_expt.entrypoints.main import (
        freeze,
    )
    from deepmd.pt_expt.train.wrapper import (
        ModelWrapper,
    )

    config = copy.deepcopy(CONFIG)
    for key in ("use_spin", "add_chg_spin_ebd", "default_chg_spin"):
        config["descriptor"].pop(key)
    config["fitting_net"].update({"vacuum_ref": True, "numb_fparam": numb_fparam})
    config["preset_out_bias"] = PRESET
    model = get_model(config)
    data = jitter_zero_arrays(
        model.atomic_model.descriptor.serialize(), np.random.default_rng(3)
    )
    model.atomic_model.descriptor = DescrptDPA4.deserialize(data)
    fitting = model.atomic_model.fitting_net
    with torch.no_grad():
        fitting.bias_atom_e.copy_(
            torch.as_tensor(BIAS, dtype=fitting.bias_atom_e.dtype)
        )
    model = model.to(env.DEVICE).eval()
    wrapper = ModelWrapper(model, model_params=copy.deepcopy(config))
    ckpt = tmp_path / "vacuum.pt"
    torch.save({"model": wrapper.state_dict()}, ckpt)
    frozen = tmp_path / f"vacuum_frozen{suffix}"
    freeze(model=str(ckpt), output=str(frozen))
    return model, DeepPot(str(frozen))


def eager_energies(
    model: EnergyModel, coord: np.ndarray, atype: np.ndarray, fparam=None
) -> np.ndarray:
    kwargs = {}
    if fparam is not None:
        kwargs["fparam"] = torch.as_tensor(
            fparam, dtype=torch.float64, device=env.DEVICE
        )
    ret = model.call_common(
        torch.as_tensor(coord, dtype=torch.float64, device=env.DEVICE),
        torch.as_tensor(atype[None], dtype=torch.long, device=env.DEVICE),
        None,
        **kwargs,
    )
    return ret["energy"][..., 0].detach().cpu().numpy().reshape(-1)


@pytest.mark.parametrize("suffix", [".pt2", ".pte"])  # compiled vs exported artifact
def test_freeze_folds_the_reference(tmp_path, suffix) -> None:
    """A frozen model reproduces the referenced model without reference atoms."""
    model, dp = freeze_model(tmp_path, numb_fparam=0, suffix=suffix)
    assert dp.deep_eval.get_ntypes() == 2
    rng = np.random.default_rng(2)
    coord = rng.normal(size=(1, 6, 3)) * 1.2
    atype = np.array([0, 1, 1, 0, 1, 0])
    for itype in range(2):
        _, _, _, atom_energy, _ = dp.eval(
            np.zeros((1, 1, 3)), None, np.array([itype]), atomic=True
        )
        np.testing.assert_allclose(
            atom_energy.reshape(-1), BIAS[itype], rtol=1e-8, atol=1e-8
        )
    _, _, _, atom_energy, _ = dp.eval(coord, None, atype, atomic=True)
    np.testing.assert_allclose(
        atom_energy.reshape(-1),
        eager_energies(model, coord, atype),
        rtol=1e-8,
        atol=1e-8,
    )

    if suffix == ".pt2":
        from deepmd.pt_expt.model.model import (
            BaseModel,
        )
        from deepmd.pt_expt.utils.serialization import (
            deserialize_to_file,
            serialize_from_file,
        )

        data = serialize_from_file(str(tmp_path / "vacuum_frozen.pt2"))
        restored = BaseModel.deserialize(data["model"])
        fitting = restored.atomic_model.fitting_net
        assert fitting.needs_vacuum_descriptor()
        np.testing.assert_allclose(fitting.bias_atom_e.detach().cpu().numpy(), BIAS)
        again = tmp_path / "vacuum_again.pt2"
        deserialize_to_file(str(again), data)
        dp_again = DeepPot(str(again))
        for itype in range(2):
            for evaluator in (dp, dp_again):
                _, _, _, atom_energy, _ = evaluator.eval(
                    np.zeros((1, 1, 3)), None, np.array([itype]), atomic=True
                )
                np.testing.assert_allclose(
                    atom_energy.reshape(-1), BIAS[itype], rtol=1e-8, atol=1e-8
                )


def test_freeze_keeps_the_reference_with_fparam(tmp_path) -> None:
    """With frame parameters the frozen model references from the stored vacuum table."""
    model, dp = freeze_model(tmp_path, numb_fparam=1)
    rng = np.random.default_rng(2)
    coord = rng.normal(size=(1, 6, 3)) * 1.2
    atype = np.array([0, 1, 1, 0, 1, 0])
    for fparam in (np.array([[0.3]]), np.array([[-1.1]])):
        for itype in range(2):
            _, _, _, atom_energy, _ = dp.eval(
                np.zeros((1, 1, 3)), None, np.array([itype]), atomic=True, fparam=fparam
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
    from deepmd.dpmodel.utils.neighbor_graph import (
        build_neighbor_graph,
    )

    def tensor(array: np.ndarray, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        return torch.as_tensor(array, dtype=dtype, device=env.DEVICE)

    rng = np.random.default_rng(4)
    coord = tensor(rng.normal(size=(2, 6, 3)) * 1.2)
    atype = tensor(np.array([[0, 1, 1, 0, 1, 0], [1, 1, 0, 0, 1, 0]]), torch.long)
    charge_spin = tensor(np.array([[0.0, 1.0], [1.0, 2.0]]))
    spin = tensor(rng.normal(size=(2, 6, 3)) * (atype.cpu().numpy() == 0)[..., None])
    model = make_model(True)
    atomic_model = model.atomic_model
    graph = build_neighbor_graph(coord, atype, None, CONFIG["descriptor"]["rcut"])
    atype_flat = atype.reshape(-1)
    spin_flat = spin.reshape(-1, 3)
    reference = atomic_model.forward_common_atomic_graph(
        graph, atype_flat, charge_spin=charge_spin, spin=spin_flat
    )["energy"]

    n_pad = 3
    atype_padded = torch.cat(
        [atype_flat, torch.full((n_pad,), -1, dtype=torch.long, device=env.DEVICE)]
    )
    spin_padded = torch.cat(
        [spin_flat, torch.zeros((n_pad, 3), dtype=torch.float64, device=env.DEVICE)]
    )
    padded = atomic_model.forward_common_atomic_graph(
        graph, atype_padded, charge_spin=charge_spin, spin=spin_padded
    )["energy"]
    np.testing.assert_allclose(
        padded[: atype_flat.shape[0]].detach().cpu().numpy(),
        reference.detach().cpu().numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    assert torch.all(padded[atype_flat.shape[0] :] == 0.0)


def test_without_preset_the_output_is_not_referenced() -> None:
    """A bias fitted from the data is no isolated-atom energy, so the output stays plain."""
    rng = np.random.default_rng(1)
    coord = rng.normal(size=(2, 6, 3)) * 1.2
    atype = np.array([[0, 1, 1, 0, 1, 0], [1, 1, 0, 0, 1, 0]])
    charge_spin = np.array([[0.0, 1.0], [1.0, 2.0]])
    spin = rng.normal(size=(2, 6, 3)) * (atype == 0)[..., None]
    plain = make_model(False)
    unreferenced = make_model(True, preset=False)
    fitting = unreferenced.atomic_model.fitting_net
    assert not fitting.vacuum_ref
    assert not fitting.needs_vacuum_descriptor()
    np.testing.assert_allclose(
        atom_energies(unreferenced, coord, atype, charge_spin, spin),
        atom_energies(plain, coord, atype, charge_spin, spin),
        rtol=1e-12,
        atol=1e-12,
    )
