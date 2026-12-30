# SPDX-License-Identifier: LGPL-3.0-or-later
"""Charge conditions, exclusions, energy composition and atomic reductions."""

import copy
import math

import numpy as np
import pytest
import torch

from deepmd.dpmodel.long_range import (
    COULOMB_CONSTANT,
)
from deepmd.dpmodel.model import BaseModel as BaseModelDP
from deepmd.dpmodel.neighbor.graph import (
    ALL_PAIRS,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.models.long_range import (
    _config,
)
from ...support.long_range import (
    OUTPUT_NAMES,
    _batch,
    _model,
    _set_constant_charges,
    _tensor,
    _vacuum_model,
)


@pytest.mark.parametrize(("kernel", "descriptor"), [("les", "dpa4c"), ("sog", "dpa4")])
def test_energy_matches_direct_pair_sum(kernel: str, descriptor: str) -> None:
    """With fixed charges the energy is the documented pair sum, attributed half per atom."""
    model = _model(kernel, constraint=None, descriptor=descriptor)
    _set_constant_charges(model.atomic_model, [1.0, -0.5])
    coord = np.array([[[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [0.0, 2.1, 0.4]]])
    atype = np.array([[0, 1, 1]])
    out = model(_tensor(coord), _tensor(atype, torch.int64))
    charge = np.array([1.0, -0.5, -0.5])
    expected = np.zeros(3)
    for i, j in zip(*np.triu_indices(3, k=1), strict=True):
        r = np.linalg.norm(coord[0, i] - coord[0, j])
        if kernel == "les":
            value = math.erf(0.8 * r) / r
        else:
            amplitude = np.array([0.7, -0.2, 0.1])
            width = np.array([0.8, 1.7, 3.2])
            value = np.sum(amplitude * np.exp(-(r**2) / (2 * width**2)))
        expected[[i, j]] += 0.5 * COULOMB_CONSTANT * charge[i] * charge[j] * value
    np.testing.assert_allclose(out["energy"].item(), expected.sum(), rtol=1e-12)
    np.testing.assert_allclose(
        out["atom_energy"].detach().cpu().numpy().ravel(),
        expected,
        rtol=1e-12,
        atol=1e-14,
    )


@pytest.mark.parametrize("condition", ["aparam", "case_embd"])
def test_charges_follow_the_fitting_conditions(condition: str) -> None:
    """The charge network reads the atomic parameters and the case of the energy fitting.

    The long-range energy is the model less the short-range model of the same
    seeds; it changes with the atomic parameters of the atoms and with the
    case that a multi-task model selects.
    """
    config = _config("les", constraint=None)
    # Two atomic parameters, or the one-hot embedding of two cases.
    key = "numb_aparam" if condition == "aparam" else "dim_case_embd"
    config["fitting_net"][key] = 2
    short_range_config = copy.deepcopy(config)
    short_range_config.pop("long_range")
    model = get_model(config).to(env.DEVICE).eval()
    short_range = get_model(short_range_config).to(env.DEVICE).eval()
    neutral = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in neutral.atomic_model.long_range.charge_net.parameters():
            parameter.zero_()
    coord, atype = _batch(seed=7)
    long_range_energy = []
    for value in (0, 1):
        kwargs = {}
        if condition == "aparam":
            kwargs["aparam"] = torch.full(
                (*atype.shape, 2), 1.5 * value, dtype=torch.float64, device=env.DEVICE
            )
        else:
            for each in (model, short_range, neutral):
                each.set_case_embd(value)
        energy = short_range(coord, atype, **kwargs)["energy"]
        # Without charges the long-range model is the short-range one.
        torch.testing.assert_close(neutral(coord, atype, **kwargs)["energy"], energy)
        long_range_energy.append(model(coord, atype, **kwargs)["energy"] - energy)
    difference = (long_range_energy[1] - long_range_energy[0]).abs()
    assert torch.all(difference > 1e-6), difference


def test_atomic_reductions_and_padding() -> None:
    """Padded, ragged and individual frames agree on every real atom."""
    model = _model("sog")
    coord, atype = _batch()
    out = model(coord, atype, do_atomic_virial=True)
    torch.testing.assert_close(out["atom_energy"].sum(1), out["energy"])
    torch.testing.assert_close(out["atom_virial"].sum(1), out["virial"])
    assert out["force"][1, 3:].abs().max() == 0
    moved = coord.clone()
    moved[1, 3:] += 50.0
    moved_out = model(moved, atype)
    torch.testing.assert_close(moved_out["energy"], out["energy"], rtol=0, atol=0)

    for frame, nloc in enumerate((6, 3, 5)):
        alone = model(coord[frame : frame + 1, :nloc], atype[frame : frame + 1, :nloc])
        torch.testing.assert_close(alone["energy"][0], out["energy"][frame])
        torch.testing.assert_close(
            alone["force"][0], out["force"][frame, :nloc], atol=1e-12, rtol=0
        )

    keep = atype.reshape(-1) >= 0
    ragged = model.forward_ragged(
        coord.reshape(-1, 3)[keep],
        atype.reshape(-1)[keep],
        torch.tensor([6, 3, 5], device=env.DEVICE),
    )
    torch.testing.assert_close(ragged["energy"], out["energy"])
    torch.testing.assert_close(ragged["force"], out["force"].reshape(-1, 3)[keep])


def test_empty_and_single_atom_frames() -> None:
    """Frames without pairs contribute no long-range energy and stay finite."""
    model = _model("les")
    coord = _tensor(np.random.default_rng(5).uniform(0.0, 3.0, (3, 2, 3)))
    atype = _tensor(np.array([[0, -1], [1, 0], [-1, -1]]), torch.int64)
    out = model(coord, atype)
    assert torch.isfinite(out["energy"]).all()
    assert torch.isfinite(out["force"]).all()
    single = model(coord[:1, :1], atype[:1, :1])
    torch.testing.assert_close(single["energy"][0], out["energy"][0])


def test_permutation_and_rigid_motion_invariance() -> None:
    """The energy is invariant under atom permutation, translation and rotation."""
    model = _model("sog")
    coord, atype = _batch()
    coord, atype = coord[:1], atype[:1]
    out = model(coord, atype)
    perm = torch.tensor([3, 0, 5, 1, 4, 2], device=env.DEVICE)
    permuted = model(coord[:, perm], atype[:, perm])
    torch.testing.assert_close(permuted["energy"], out["energy"])
    torch.testing.assert_close(permuted["force"], out["force"][:, perm])
    rotation, _ = torch.linalg.qr(
        _tensor(np.random.default_rng(13).normal(size=(3, 3)))
    )
    moved = model(coord @ rotation.T + 3.7, atype)
    torch.testing.assert_close(moved["energy"], out["energy"])
    torch.testing.assert_close(moved["force"], out["force"] @ rotation.T)


@pytest.mark.parametrize("source", ["charge_spin", "fparam"])
def test_constraint_default_matches_explicit_target(source: str) -> None:
    """An omitted frame condition takes its default for the constraint as well."""
    config = _config("les", constraint={"source": source, "fparam_index": 0})
    if source == "charge_spin":
        config["descriptor"]["add_chg_spin_ebd"] = True
        config["descriptor"]["default_chg_spin"] = [2.0, 1.0]
        explicit = {"charge_spin": _tensor(np.array([[2.0, 1.0], [2.0, 1.0]]))}
        other = {"charge_spin": _tensor(np.array([[0.0, 1.0], [0.0, 1.0]]))}
    else:
        config["fitting_net"]["numb_fparam"] = 1
        config["fitting_net"]["default_fparam"] = [2.0]
        explicit = {"fparam": _tensor(np.array([[2.0], [2.0]]))}
        other = {"fparam": _tensor(np.array([[0.0], [0.0]]))}
    model = get_model(config).to(env.DEVICE).eval()
    coord, atype = _batch()
    coord, atype = coord[:2], atype[:2]
    implicit_out = model(coord, atype)
    explicit_out = model(coord, atype, **explicit)
    torch.testing.assert_close(implicit_out["energy"], explicit_out["energy"])
    torch.testing.assert_close(implicit_out["force"], explicit_out["force"])
    other_out = model(coord, atype, **other)
    assert (other_out["energy"] - implicit_out["energy"]).abs().max() > 1e-6


def _assert_excluded_pair(model: torch.nn.Module, charge: float) -> None:
    """Only the two type-0 atoms interact after the cross-type exclusion."""
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]]))
    atype = _tensor(np.array([[0, 0, 1]]), torch.int64)
    out = model(coord, atype)
    expected = COULOMB_CONSTANT * charge**2 * math.erf(3.2) / 4.0
    np.testing.assert_allclose(out["energy"].item(), expected, rtol=1e-12)
    assert out["force"][0, 2].abs().max() == 0


def test_pair_exclusion_removes_the_interaction() -> None:
    """Neutrality counts the excluded type when shifting (1, 1, -1) by -1/3."""
    config = _config("les")
    config["pair_exclude_types"] = [[0, 1]]
    model = get_model(config).to(env.DEVICE).eval()
    _set_constant_charges(model.atomic_model, [1.0, -1.0])
    _assert_excluded_pair(model, 2.0 / 3.0)


@pytest.mark.parametrize("descriptor", ["dpa4c", "dpa4"])
def test_linear_composition_owns_pair_exclusions(descriptor: str) -> None:
    """A long-range child follows the pair exclusion of its composition.

    The children of a composition share its neighbor graph and pair topology,
    so the exclusions of the composition give the child the semantics of the
    same model alone, and an exclusion of the child itself is rejected.
    """
    child = _config("les", constraint=None, descriptor=descriptor)
    child.setdefault("type", "standard")
    composition = {
        "type": "linear_ener",
        "type_map": child["type_map"],
        "weights": "sum",
        "models": [child],
        "pair_exclude_types": [[0, 1]],
    }
    model = get_model(copy.deepcopy(composition)).to(env.DEVICE).eval()
    _set_constant_charges(model.atomic_model.models[0], [1.0, -1.0])
    _assert_excluded_pair(model, 1.0)
    for key, value, error, match in (
        ("pair_exclude_types", [[0, 1]], ValueError, "from the composition"),
        ("atom_exclude_types", [1], NotImplementedError, "atom_exclude_types"),
    ):
        config = copy.deepcopy(composition)
        config.pop("pair_exclude_types")
        config["models"][0][key] = value
        with pytest.raises(error, match=match):
            get_model(config)
    config = copy.deepcopy(composition)
    config.pop("pair_exclude_types")
    config["models"][0]["descriptor"]["exclude_types"] = [[0, 1]]
    local = get_model(config)
    assert not local.atomic_model.pair_exclude_types
    assert local.atomic_model.models[0].descriptor.exclude_types
    if descriptor == "dpa4":
        bridged = get_model(
            dict(config["models"][0], type_map=["O", "H"], bridging_method="ZBL")
        )
        restored = type(bridged).deserialize(bridged.serialize())
        assert not restored.atomic_model.pair_exclude_types
        assert restored.atomic_model.models[0].descriptor.exclude_types


def test_periodic_composition_restrictions() -> None:
    """Only cell-free terms can share a pair topology with exclusions."""
    child = _config("les", constraint=None)
    child["type"] = "standard"
    composition = {
        "type": "linear_ener",
        "type_map": child["type_map"],
        "weights": "sum",
    }
    periodic = copy.deepcopy(child)
    periodic["long_range"]["periodic"] = True
    for models in ([periodic, child], [periodic, periodic]):
        with pytest.raises(NotImplementedError, match="serves periodic systems"):
            get_model({**composition, "models": copy.deepcopy(models)})
    second = _config("sog", constraint=None)
    second["type_map"] = child["type_map"][::-1]
    shared = get_model(
        {**composition, "models": [child, second], "pair_exclude_types": [[0, 1]]}
    ).to(env.DEVICE)
    coord, _ = _batch()
    types = _tensor(np.array([0, 0, 1]), torch.int64)
    pairs = shared.atomic_model.build_topologies(
        coord[0, :3], types.new_tensor([3]), None, atype=types
    )[ALL_PAIRS]
    torch.testing.assert_close(pairs.index[:, pairs.mask], types.new_tensor([[0], [1]]))
    with pytest.raises(NotImplementedError, match="pair_exclude_types"):
        get_model(
            {
                **composition,
                "models": [copy.deepcopy(periodic)],
                "pair_exclude_types": [[0, 1]],
            }
        )
    with pytest.raises(NotImplementedError, match="pair_exclude_types"):
        get_model({**periodic, "pair_exclude_types": [[0, 1]]})


def test_vacuum_reference_with_long_range() -> None:
    """An isolated atom keeps its reference energy and contributes no pair terms."""
    model = _vacuum_model()
    assert model.get_fitting_net().needs_vacuum_descriptor()
    rng = np.random.default_rng(11)
    coord = _tensor(rng.uniform(0.0, 2.5, (2, 4, 3)))
    atype = _tensor(np.array([[0, 1, 1, 0], [1, 0, -1, -1]]), torch.int64)
    out = model(coord, atype)
    for frame in range(2):
        alone = model(coord[frame : frame + 1], atype[frame : frame + 1])
        torch.testing.assert_close(alone["energy"][0], out["energy"][frame])
    # The output statistics set the bias; an atom without neighbors and in
    # its reference state then has exactly the bias of its type.
    bias = model.atomic_model.out_bias.clone()
    bias[0, :, 0] = torch.tensor([-3.0, 0.5])
    model.atomic_model.set_out_bias(bias)
    isolated = model(
        coord[:1, :1],
        atype[:1, :1],
        charge_spin=_tensor(np.array([[0.0, 3.0]])),
    )
    torch.testing.assert_close(
        isolated["energy"].reshape(()),
        torch.tensor(-3.0, dtype=torch.float64, device=env.DEVICE),
        rtol=0,
        atol=1e-12,
    )


def test_linear_composition_combines_complete_energies() -> None:
    """A shorter local term retains its own exclusions beside a periodic term."""
    periodic = _config("les")
    periodic["type"] = "standard"
    local = copy.deepcopy(periodic)
    local.pop("long_range")
    local["descriptor"].update(seed=31, rcut=2.5)
    local["pair_exclude_types"] = [[0, 1]]
    periodic["long_range"].update(periodic=True, k_grid_mode="ragged")
    weights = [0.3, 1.4]
    terms = [local, periodic]
    composition = (
        get_model(
            {
                "type": "linear_ener",
                "type_map": periodic["type_map"],
                "weights": weights,
                "models": terms,
            }
        )
        .to(env.DEVICE)
        .eval()
    )
    standalone = [get_model(term).to(env.DEVICE).eval() for term in terms]
    record = standalone[0].serialize()
    assert record["@version"] == 2
    assert "long_range" not in record
    assert not standalone[0].atomic_model.has_long_range()
    for index, model in enumerate(standalone):
        model.atomic_model.load_state_dict(
            composition.atomic_model.models[index].state_dict()
        )
    coord, atype = _batch()
    cells = _tensor(np.stack([np.eye(3) * a for a in (6.5, 7.0, 7.5)]))
    for box in (None, cells):
        out = composition(coord, atype, box=box, do_atomic_virial=True)
        children = [
            model(coord, atype, box=box, do_atomic_virial=True) for model in standalone
        ]
        for name in OUTPUT_NAMES:
            expected = sum(
                weight * child[name]
                for weight, child in zip(weights, children, strict=True)
            )
            torch.testing.assert_close(out[name], expected)


def test_constraint_removes_the_common_charge_bias() -> None:
    """A uniform shift of the raw charges of the constrained channel changes nothing.

    The constraint subtracts the mean shift of every frame, so the output bias
    of that channel leaves energy and force unchanged, while that of another
    channel does not.
    """
    model = _model("sog")
    coord, atype = _batch()
    reference = model(coord, atype)
    bias = model.atomic_model.long_range.charge_net.nets[0].layers[-1].b
    for channel in range(bias.shape[-1]):
        with torch.no_grad():
            bias[..., channel] += 0.3
        out = model(coord, atype)
        with torch.no_grad():
            bias[..., channel] -= 0.3
        if channel == 0:
            torch.testing.assert_close(out["energy"], reference["energy"])
            torch.testing.assert_close(out["force"], reference["force"])
        else:
            assert (out["energy"] - reference["energy"]).abs().max() > 1e-6


def test_serialization_round_trip() -> None:
    """The portable record and the state dict preserve the perturbed charge network."""
    model = _model("sog")
    rng = np.random.default_rng(5)
    with torch.no_grad():
        for parameter in model.atomic_model.long_range.parameters():
            parameter.add_(0.01 * _tensor(rng.normal(size=tuple(parameter.shape))))
    coord, atype = _batch()
    expected = model(coord, atype)
    record = model.serialize()
    assert record["@version"] == 3
    restored = type(model).deserialize(copy.deepcopy(record)).to(env.DEVICE).eval()
    torch.testing.assert_close(restored(coord, atype)["energy"], expected["energy"])
    rebuilt = _model("sog")
    rebuilt.load_state_dict(model.state_dict())
    torch.testing.assert_close(rebuilt(coord, atype)["force"], expected["force"])

    reference = BaseModelDP.deserialize(record)
    ret = reference.call_common(
        coord.cpu().numpy(), atype.cpu().numpy(), neighbor_graph_method="dense"
    )
    for key, name, shape in (
        ("energy_redu", "energy", (len(atype),)),
        ("energy", "atom_energy", atype.shape),
    ):
        np.testing.assert_allclose(
            ret[key].reshape(shape),
            expected[name].detach().cpu().numpy().reshape(shape),
            rtol=1e-12,
            atol=1e-12,
        )


def test_construction_is_reproducible() -> None:
    """Without a seed of its own the charge network follows the fitting seed."""
    config = _config("les")
    del config["long_range"]["charge_net"]["seed"]

    def charge_parameters() -> dict[str, torch.Tensor]:
        model = get_model(copy.deepcopy(config))
        return dict(model.atomic_model.long_range.charge_net.named_parameters())

    first = charge_parameters()
    torch.testing.assert_close(first, charge_parameters(), rtol=0, atol=0)
    config["fitting_net"]["seed"] += 1
    changed = charge_parameters()
    assert any(not torch.equal(weight, changed[key]) for key, weight in first.items())


def test_unsupported_combinations_fail() -> None:
    """Unsupported inputs, routes, combinations and descriptors are rejected."""
    model = _model("les")
    coord, atype = _batch()
    box = 10.0 * torch.eye(3, dtype=torch.float64, device=env.DEVICE).reshape(1, 9)
    with pytest.raises(NotImplementedError, match="non-periodic"):
        model(coord[:1], atype[:1], box=box)
    batch = build_batch_graph(model, "dense", coord, atype, None, None)
    with pytest.raises(ValueError, match=ALL_PAIRS):
        model.atomic_model.forward_common_atomic_graph(batch.graph, batch.atype)
    config = _config("les")
    config["spin"] = {"use_spin": [True, False], "scheme": "native"}
    with pytest.raises(NotImplementedError):
        get_model(config)
    config = _config("les")
    config["use_srtab"] = "table.txt"
    config["sw_rmin"], config["sw_rmax"] = 0.5, 1.0
    with pytest.raises(NotImplementedError, match="ZBL"):
        get_model(config)
    config = _config("les")
    config["atom_exclude_types"] = [1]
    with pytest.raises(NotImplementedError, match="atom_exclude_types"):
        get_model(config)
    child = _config("les")
    child["type"] = "standard"
    with pytest.raises(NotImplementedError, match="atom_exclude_types"):
        get_model(
            {
                "type": "linear_ener",
                "type_map": child["type_map"],
                "weights": "sum",
                "models": [child],
                "atom_exclude_types": [1],
            }
        )
    config = _config("les")
    config["descriptor"] = {
        "type": "se_e2_a",
        "rcut": 3.0,
        "rcut_smth": 2.0,
        "sel": [8, 8],
    }
    with pytest.raises(NotImplementedError, match="DPA4 and DPA4C"):
        get_model(config)
