# SPDX-License-Identifier: LGPL-3.0-or-later
"""Charge conditions, exclusions, energy composition and atomic reductions."""

import copy
import math

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
)
from deepmd.dpmodel.neighbor.topology.geometry import (
    build_topologies,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    PME_MESH,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.compositions.long_range import (
    KERNELS,
    _batch,
    _config,
    _model,
    _periodic_model,
    _set_constant_charges,
    _tensor,
    _vacuum_model,
)
from tests.python.models.long_range.reference import (
    COULOMB_CONSTANT,
)
from tests.python.models.long_range.systems import (
    CHARGES,
)
from tests.support.deployment.artifacts.responses import (
    ENERGY_OUTPUTS,
)


@pytest.mark.parametrize(("kernel", "descriptor"), [("les", "dpa4c"), ("sog", "dpa4")])
def test_energy_matches_direct_pair_sum(kernel: str, descriptor: str) -> None:
    """With fixed charges the energy is the documented pair sum, attributed half per atom."""
    model = _model(kernel, constraint=None, descriptor=descriptor)
    charges = CHARGES[kernel]
    _set_constant_charges(model.atomic_model, charges)
    coord = np.array([[[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [0.0, 2.1, 0.4]]])
    atype = np.array([[0, 1, 1]])
    out = forward_graph(model, _tensor(coord), _tensor(atype, torch.int64))
    charge = charges[atype[0]]
    expected = np.zeros(len(charge))
    for i, j in zip(*np.triu_indices(len(charge), k=1), strict=True):
        r = np.linalg.norm(coord[0, i] - coord[0, j])
        if kernel == "les":
            value = math.erf(KERNELS[kernel]["alpha"] * r) / r
        else:
            amplitude = np.asarray(KERNELS[kernel]["amplitude"])
            width = np.asarray(KERNELS[kernel]["width"])
            value = np.sum(amplitude * np.exp(-(r**2) / (2 * width**2)))
        expected[[i, j]] += 0.5 * COULOMB_CONSTANT * charge[i].dot(charge[j]) * value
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
    model = build(config).to(default_device()).eval()
    short_range = build(short_range_config).to(default_device()).eval()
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
                (*atype.shape, 2),
                1.5 * value,
                dtype=torch.float64,
                device=default_device(),
            )
        else:
            for each in (model, short_range, neutral):
                each.set_case_embd(value)
        energy = forward_graph(short_range, coord, atype, **kwargs)["energy"]
        # Without charges the long-range model is the short-range one.
        torch.testing.assert_close(
            forward_graph(neutral, coord, atype, **kwargs)["energy"], energy
        )
        long_range_energy.append(
            forward_graph(model, coord, atype, **kwargs)["energy"] - energy
        )
    difference = (long_range_energy[1] - long_range_energy[0]).abs()
    assert torch.all(difference > 1e-6), difference


def test_long_range_exclusions_are_checked_before_replacement() -> None:
    """Rejected exclusions leave the fitting, the graph and the record consistent."""
    model = _periodic_model("les")
    atomic = model.atomic_model
    coord, atype = _batch()
    reference = forward_graph(model, coord, atype)
    with pytest.raises(NotImplementedError, match="atom_exclude_types"):
        atomic.reinit_atom_exclude([0])
    with pytest.raises(NotImplementedError, match="pair_exclude_types"):
        atomic.reinit_pair_exclude([(0, 1)])
    for target in (
        model,
        type(model).deserialize(model.serialize()).to(default_device()),
    ):
        actual = forward_graph(target, coord, atype)
        for key in ("energy", "force", "mask"):
            torch.testing.assert_close(actual[key], reference[key])


def test_atomic_reductions_and_padding() -> None:
    """Padded, ragged and individual frames agree on every real atom."""
    model = _model("sog")
    coord, atype = _batch()
    out = forward_graph(model, coord, atype, do_atomic_virial=True)
    torch.testing.assert_close(out["atom_energy"].sum(1), out["energy"])
    torch.testing.assert_close(out["atom_virial"].sum(1), out["virial"])
    atomic = ("force", "atom_energy", "atom_virial")
    keep = atype >= 0
    for key in atomic:
        assert not out[key][~keep].count_nonzero()
    moved = coord.clone()
    moved[~keep] += 50.0
    moved_out = forward_graph(model, moved, atype)
    torch.testing.assert_close(moved_out["energy"], out["energy"], rtol=0, atol=0)

    counts = (6, 3, 5)
    for frame, nloc in enumerate(counts):
        alone = forward_graph(
            model,
            coord[frame : frame + 1, :nloc],
            atype[frame : frame + 1, :nloc],
            do_atomic_virial=True,
        )
        for key in ENERGY_OUTPUTS:
            expected = out[key][frame]
            if key in atomic:
                expected = expected[:nloc]
            torch.testing.assert_close(alone[key][0], expected, atol=1e-12, rtol=0)

    ragged = forward_graph(
        model,
        coord[keep],
        atype[keep],
        n_node=torch.tensor(counts, device=default_device()),
        do_atomic_virial=True,
    )
    for key in ENERGY_OUTPUTS:
        expected = out[key][keep] if key in atomic else out[key]
        torch.testing.assert_close(ragged[key], expected)


def test_empty_and_single_atom_frames() -> None:
    """Frames without pairs contribute no long-range energy and stay finite."""
    model = _model("les")
    coord = _tensor(np.random.default_rng(5).uniform(0.0, 3.0, (3, 2, 3)))
    atype = _tensor(np.array([[0, -1], [1, 0], [-1, -1]]), torch.int64)
    out = forward_graph(model, coord, atype)
    assert torch.isfinite(out["energy"]).all()
    assert torch.isfinite(out["force"]).all()
    single = forward_graph(model, coord[:1, :1], atype[:1, :1])
    torch.testing.assert_close(single["energy"][0], out["energy"][0])

    charged = _model("les", constraint=None)
    _set_constant_charges(charged.atomic_model, CHARGES["les"])
    isolated = forward_graph(charged, coord, atype)
    assert not isolated["energy"][[0, 2]].count_nonzero()
    assert not isolated["force"][[0, 2]].count_nonzero()
    assert isolated["energy"][1].abs().item() > 1e-6


def test_permutation_and_rigid_motion_invariance() -> None:
    """The energy is invariant under atom permutation, translation and rotation."""
    model = _model("sog")
    coord, atype = _batch()
    coord, atype = coord[:1], atype[:1]
    out = forward_graph(model, coord, atype)
    perm = torch.tensor([3, 0, 5, 1, 4, 2], device=default_device())
    permuted = forward_graph(model, coord[:, perm], atype[:, perm])
    torch.testing.assert_close(permuted["energy"], out["energy"])
    torch.testing.assert_close(permuted["force"], out["force"][:, perm])
    rotation, _ = torch.linalg.qr(
        _tensor(np.random.default_rng(13).normal(size=(3, 3)))
    )
    moved = forward_graph(model, coord @ rotation.T + 3.7, atype)
    torch.testing.assert_close(moved["energy"], out["energy"])
    torch.testing.assert_close(moved["force"], out["force"] @ rotation.T)


@pytest.mark.parametrize("source", ["charge_spin", "fparam"])
def test_constraint_default_matches_explicit_target(source: str) -> None:
    """An omitted frame condition takes its default for the constraint as well."""
    column = 0 if source == "charge_spin" else 1
    config = _config("les", constraint={"source": source, "fparam_index": column})
    if source == "charge_spin":
        default = [2.0, 1.0]
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=default)
    else:
        default = [5.0, 2.0]
        config["fitting_net"].update(numb_fparam=2, default_fparam=default)
    explicit = _tensor(np.array([default, default]))
    other = explicit.clone()
    other[1, column] = 0.0
    model = build(config).to(default_device()).eval()
    _set_constant_charges(model.atomic_model, np.zeros((2, 1)))
    coord, atype = _batch()
    coord, atype = coord[:2], atype[:2]
    implicit_out = forward_graph(model, coord, atype)
    explicit_out = forward_graph(model, coord, atype, **{source: explicit})
    other_out = forward_graph(model, coord, atype, **{source: other})
    assert implicit_out["energy"].abs().min() > 1e-6
    for key in ("energy", "force"):
        torch.testing.assert_close(implicit_out[key], explicit_out[key])
        torch.testing.assert_close(other_out[key][0], implicit_out[key][0])
        assert not other_out[key][1].count_nonzero()


def _assert_excluded_pair(model: torch.nn.Module, charge: float) -> None:
    """Only the two type-0 atoms interact after the cross-type exclusion."""
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]]))
    atype = _tensor(np.array([[0, 0, 1]]), torch.int64)
    out = forward_graph(model, coord, atype)
    expected = (
        COULOMB_CONSTANT * charge**2 * math.erf(4.0 * KERNELS["les"]["alpha"]) / 4.0
    )
    np.testing.assert_allclose(out["energy"].item(), expected, rtol=1e-12)
    assert out["force"][0, 2].abs().max() == 0


def test_pair_exclusion_removes_the_interaction() -> None:
    """Neutrality counts the excluded type when shifting (1, 1, -1) by -1/3."""
    config = _config("les")
    config["pair_exclude_types"] = [[0, 1]]
    model = build(config).to(default_device()).eval()
    model.atomic_model.reinit_pair_exclude([])
    model.atomic_model.reinit_pair_exclude([(0, 1)])
    _set_constant_charges(model.atomic_model, np.array([[1.0], [-1.0]]))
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
    model = build(copy.deepcopy(composition)).to(default_device()).eval()
    _set_constant_charges(model.atomic_model.models[0], np.array([[1.0], [-1.0]]))
    _assert_excluded_pair(model, 1.0)
    model.atomic_model.models[0].reinit_pair_exclude([(1, 0)])
    with pytest.raises(ValueError, match="from the composition"):
        model.atomic_model.reinit_pair_exclude([])
    _assert_excluded_pair(model, 1.0)
    with pytest.raises(NotImplementedError, match="atom_exclude_types"):
        build({**composition, "atom_exclude_types": [1]})
    for key, value, error, match in (
        ("pair_exclude_types", [[0, 1]], ValueError, "from the composition"),
        ("atom_exclude_types", [1], NotImplementedError, "atom_exclude_types"),
    ):
        config = copy.deepcopy(composition)
        config.pop("pair_exclude_types")
        config["models"][0][key] = value
        with pytest.raises(error, match=match):
            build(config)
    config = copy.deepcopy(composition)
    config.pop("pair_exclude_types")
    config["models"][0]["descriptor"]["exclude_types"] = [[0, 1]]
    local = build(config)
    assert not local.atomic_model.pair_exclude_types
    assert local.atomic_model.models[0].descriptor.exclude_types
    if descriptor == "dpa4":
        bridged = build(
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
            build({**composition, "models": copy.deepcopy(models)})
    second = _config("sog", constraint=None)
    second["type_map"] = child["type_map"][::-1]
    shared = build(
        {**composition, "models": [child, second], "pair_exclude_types": [[0, 1]]}
    ).to(default_device())
    coord, _ = _batch()
    types = _tensor(np.array([0, 0, 1]), torch.int64)
    pairs = build_topologies(
        shared.atomic_model.required_topologies(),
        coord[0, :3],
        types.new_tensor([3]),
        atype=types,
        pair_excl=shared.atomic_model.pair_excl,
    )[ALL_PAIRS]
    torch.testing.assert_close(pairs.index[:, pairs.mask], types.new_tensor([[0], [1]]))
    with pytest.raises(NotImplementedError, match="pair_exclude_types"):
        build(
            {
                **composition,
                "models": [copy.deepcopy(periodic)],
                "pair_exclude_types": [[0, 1]],
            }
        )
    with pytest.raises(NotImplementedError, match="pair_exclude_types"):
        build({**periodic, "pair_exclude_types": [[0, 1]]})


def test_vacuum_reference_with_long_range() -> None:
    """An isolated atom keeps its reference energy and contributes no pair terms."""
    model = _vacuum_model()
    assert model.get_fitting_net().needs_vacuum_descriptor()
    rng = np.random.default_rng(11)
    coord = _tensor(rng.uniform(0.0, 2.5, (2, 4, 3)))
    atype = _tensor(np.array([[0, 1, 1, 0], [1, 0, -1, -1]]), torch.int64)
    out = forward_graph(model, coord, atype)
    for frame in range(2):
        alone = forward_graph(model, coord[frame : frame + 1], atype[frame : frame + 1])
        torch.testing.assert_close(alone["energy"][0], out["energy"][frame])
    # The output statistics set the bias; an atom without neighbors and in
    # its reference state then has exactly the bias of its type.
    bias = model.atomic_model.out_bias.clone()
    bias[0, :, 0] = torch.tensor([-3.0, 0.5])
    model.atomic_model.set_out_bias(bias)
    isolated = forward_graph(
        model,
        coord[:1, :1],
        atype[:1, :1],
        charge_spin=_tensor(np.array([[0.0, 3.0]])),
    )
    torch.testing.assert_close(
        isolated["energy"].reshape(()),
        torch.tensor(-3.0, dtype=torch.float64, device=default_device()),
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
        build(
            {
                "type": "linear_ener",
                "type_map": periodic["type_map"],
                "weights": weights,
                "models": terms,
            }
        )
        .to(default_device())
        .eval()
    )
    standalone = [build(term).to(default_device()).eval() for term in terms]
    for index, model in enumerate(standalone):
        model.atomic_model.load_state_dict(
            composition.atomic_model.models[index].state_dict()
        )
    coord, atype = _batch()
    cells = _tensor(np.stack([np.eye(3) * a for a in (6.5, 7.0, 7.5)]))
    for box in (None, cells):
        out = forward_graph(composition, coord, atype, box=box, do_atomic_virial=True)
        children = [
            forward_graph(model, coord, atype, box=box, do_atomic_virial=True)
            for model in standalone
        ]
        for name in ENERGY_OUTPUTS:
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
    reference = forward_graph(model, coord, atype)
    bias = model.atomic_model.long_range.charge_net.nets[0].layers[-1].b
    for channel in range(bias.shape[-1]):
        with torch.no_grad():
            bias[..., channel] += 0.3
        out = forward_graph(model, coord, atype)
        with torch.no_grad():
            bias[..., channel] -= 0.3
        if channel == 0:
            torch.testing.assert_close(out["energy"], reference["energy"])
            torch.testing.assert_close(out["force"], reference["force"])
        else:
            assert (out["energy"] - reference["energy"]).abs().max() > 1e-6


def test_serialization_round_trip() -> None:
    """The portable record and the state dict preserve the perturbed charge network."""
    local_config = _config("sog")
    del local_config["long_range"]
    local = build(local_config)
    local_record = local.serialize()
    assert local_record["@version"] == 2
    assert "long_range" not in local_record
    assert not local.atomic_model.has_long_range()

    model = _model("sog")
    rng = np.random.default_rng(5)
    with torch.no_grad():
        for parameter in model.atomic_model.long_range.parameters():
            parameter.add_(0.01 * _tensor(rng.normal(size=tuple(parameter.shape))))
    coord, atype = _batch()
    expected = forward_graph(model, coord, atype)
    record = model.serialize()
    assert record["@version"] == 3
    assert "long_range" in record and model.atomic_model.has_long_range()
    restored = (
        type(model).deserialize(copy.deepcopy(record)).to(default_device()).eval()
    )
    rebuilt = _model("sog")
    rebuilt.load_state_dict(model.state_dict())
    for candidate in (restored, rebuilt):
        torch.testing.assert_close(
            forward_graph(candidate, coord, atype), expected, rtol=1e-12, atol=1e-12
        )


def test_construction_is_reproducible() -> None:
    """Without a seed of its own the charge network follows the fitting seed."""
    config = _config("les")
    del config["long_range"]["charge_net"]["seed"]

    def charge_parameters() -> dict[str, torch.Tensor]:
        model = build(copy.deepcopy(config))
        return dict(model.atomic_model.long_range.charge_net.named_parameters())

    first = charge_parameters()
    torch.testing.assert_close(first, charge_parameters(), rtol=0, atol=0)
    config["fitting_net"]["seed"] += 1
    changed = charge_parameters()
    assert any(not torch.equal(weight, changed[key]) for key, weight in first.items())


def test_incompatible_cell_and_missing_topologies() -> None:
    model = _model("les")
    coord, atype = _batch()
    box = 10.0 * torch.eye(3, dtype=torch.float64, device=default_device()).reshape(
        1, 9
    )
    with pytest.raises(NotImplementedError, match="non-periodic"):
        forward_graph(model, coord[:1], atype[:1], box=box)
    batch = build_batch_graph(model, "dense", coord, atype, None, None)
    with pytest.raises(ValueError, match=ALL_PAIRS):
        model.atomic_model.forward_common_atomic_graph(batch.graph, batch.atype)

    atomic = _periodic_model("les", "pme").atomic_model
    xyz, types = coord[0], atype[0]
    counts = types.new_tensor([len(types)])
    topologies = build_topologies(
        atomic.required_topologies(),
        xyz,
        counts,
        box,
        atype=types,
        topology_params=atomic.topology_params(),
    )
    assert set(topologies) == {ALL_PAIRS, PME_MESH}
    periodic_batch = build_batch_graph(
        _periodic_model("les", "pme"), "dense", coord[:1], atype[:1], box, None
    )
    with pytest.raises(NotImplementedError, match="single domain"):
        atomic.forward_common_atomic_graph(
            periodic_batch.graph,
            periodic_batch.atype,
            comm_dict={},
            topologies=topologies,
        )
    del topologies[PME_MESH]
    with pytest.raises(ValueError, match=PME_MESH):
        atomic.forward_common_atomic_graph(
            periodic_batch.graph, periodic_batch.atype, topologies=topologies
        )
    module = atomic.long_range
    features = xyz.new_zeros((len(types), module.charge_net.dim_descrpt))
    with pytest.raises(KeyError, match=PME_MESH):
        module(features, types, types >= 0, counts, topologies)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"spin": {"use_spin": [True, False], "scheme": "native"}},
            "native spin is not supported for a model with a long-range module",
        ),
        ({"use_srtab": "table.txt", "sw_rmin": 0.5, "sw_rmax": 1.0}, "use_srtab"),
        ({"atom_exclude_types": [1]}, "atom_exclude_types"),
        (
            {
                "descriptor": {
                    "type": "se_e2_a",
                    "rcut": 3.0,
                    "rcut_smth": 2.0,
                    "sel": [8, 8],
                }
            },
            "DPA4 and DPA4C",
        ),
        (
            {
                "descriptor": {
                    "type": "hybrid",
                    "list": [
                        {"type": "dpa4c", "rcut": 3.0, "channels": 8, "lmax": 2},
                        {"type": "dpa4c", "rcut": 3.0, "channels": 8, "lmax": 2},
                    ],
                }
            },
            "DPA4 and DPA4C",
        ),
    ],
)
def test_unsupported_model_options(options: dict, message: str) -> None:
    with pytest.raises(NotImplementedError, match=message):
        build({**_config("les"), **options})
