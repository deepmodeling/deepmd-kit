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
    PME_MESH,
    segment_sum,
)
from deepmd.execution.bindings.atomic_model import (
    DPAtomicModel,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.interactions import (
    BaseLongRange,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.models.long_range import (
    KERNELS,
    _config,
)
from ...support.energy import (
    OUTPUT_NAMES,
)
from ...support.long_range import (
    _assert_energy_derivatives,
    _batch,
    _model,
    _periodic_model,
    _set_constant_charges,
    _tensor,
    _vacuum_model,
)


@pytest.mark.parametrize(("kernel", "descriptor"), [("les", "dpa4c"), ("sog", "dpa4")])
def test_energy_matches_direct_pair_sum(kernel: str, descriptor: str) -> None:
    """With fixed charges the energy is the documented pair sum, attributed half per atom."""
    model = _model(kernel, constraint=None, descriptor=descriptor)
    charges = [1.0, -0.5]
    _set_constant_charges(model.atomic_model, charges)
    coord = np.array([[[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [0.0, 2.1, 0.4]]])
    atype = np.array([[0, 1, 1]])
    out = model(_tensor(coord), _tensor(atype, torch.int64))
    charge = np.asarray(charges)[atype[0]]
    expected = np.zeros_like(charge)
    for i, j in zip(*np.triu_indices(len(charge), k=1), strict=True):
        r = np.linalg.norm(coord[0, i] - coord[0, j])
        if kernel == "les":
            value = math.erf(KERNELS[kernel]["alpha"] * r) / r
        else:
            amplitude = np.asarray(KERNELS[kernel]["amplitude"])
            width = np.asarray(KERNELS[kernel]["width"])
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
    atomic = ("force", "atom_energy", "atom_virial")
    keep = atype >= 0
    for key in atomic:
        assert not out[key][~keep].count_nonzero()
    moved = coord.clone()
    moved[~keep] += 50.0
    moved_out = model(moved, atype)
    torch.testing.assert_close(moved_out["energy"], out["energy"], rtol=0, atol=0)

    counts = (6, 3, 5)
    for frame, nloc in enumerate(counts):
        alone = model(
            coord[frame : frame + 1, :nloc],
            atype[frame : frame + 1, :nloc],
            do_atomic_virial=True,
        )
        for key in OUTPUT_NAMES:
            expected = out[key][frame]
            if key in atomic:
                expected = expected[:nloc]
            torch.testing.assert_close(alone[key][0], expected, atol=1e-12, rtol=0)

    ragged = model.forward_ragged(
        coord[keep],
        atype[keep],
        torch.tensor(counts, device=env.DEVICE),
        do_atomic_virial=True,
    )
    for key in OUTPUT_NAMES:
        expected = out[key][keep] if key in atomic else out[key]
        torch.testing.assert_close(ragged[key], expected)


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

    charged = _model("les", constraint=None)
    _set_constant_charges(charged.atomic_model, [1.0, -0.5])
    isolated = charged(coord, atype)
    assert not isolated["energy"][[0, 2]].count_nonzero()
    assert not isolated["force"][[0, 2]].count_nonzero()
    assert isolated["energy"][1].abs().item() > 1e-6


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
    model = get_model(config).to(env.DEVICE).eval()
    _set_constant_charges(model.atomic_model, [0.0, 0.0])
    coord, atype = _batch()
    coord, atype = coord[:2], atype[:2]
    implicit_out = model(coord, atype)
    explicit_out = model(coord, atype, **{source: explicit})
    other_out = model(coord, atype, **{source: other})
    assert implicit_out["energy"].abs().min() > 1e-6
    for key in ("energy", "force"):
        torch.testing.assert_close(implicit_out[key], explicit_out[key])
        torch.testing.assert_close(other_out[key][0], implicit_out[key][0])
        assert not other_out[key][1].count_nonzero()


def _assert_excluded_pair(model: torch.nn.Module, charge: float) -> None:
    """Only the two type-0 atoms interact after the cross-type exclusion."""
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]]))
    atype = _tensor(np.array([[0, 0, 1]]), torch.int64)
    out = model(coord, atype)
    expected = (
        COULOMB_CONSTANT * charge**2 * math.erf(4.0 * KERNELS["les"]["alpha"]) / 4.0
    )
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
    with pytest.raises(NotImplementedError, match="atom_exclude_types"):
        get_model({**composition, "atom_exclude_types": [1]})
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
    local_config = _config("sog")
    del local_config["long_range"]
    local = get_model(local_config)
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
    expected = model(coord, atype)
    record = model.serialize()
    assert record["@version"] == 3
    assert "long_range" in record and model.atomic_model.has_long_range()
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


def test_incompatible_cell_and_missing_topologies() -> None:
    model = _model("les")
    coord, atype = _batch()
    box = 10.0 * torch.eye(3, dtype=torch.float64, device=env.DEVICE).reshape(1, 9)
    with pytest.raises(NotImplementedError, match="non-periodic"):
        model(coord[:1], atype[:1], box=box)
    batch = build_batch_graph(model, "dense", coord, atype, None, None)
    with pytest.raises(ValueError, match=ALL_PAIRS):
        model.atomic_model.forward_common_atomic_graph(batch.graph, batch.atype)

    atomic = _periodic_model("les", "pme").atomic_model
    xyz, types = coord[0], atype[0]
    counts = types.new_tensor([len(types)])
    topologies = atomic.build_topologies(xyz, counts, box, atype=types)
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
        get_model({**_config("les"), **options})


class _ContractLongRange(BaseLongRange):
    """Minimal long-range module exercising feature, topology and derivative contracts."""

    def __init__(
        self,
        *,
        topologies: tuple[str, ...] = (ALL_PAIRS,),
        l1: bool = False,
        bad_shape: bool = False,
    ) -> None:
        super().__init__()
        self._topologies = topologies
        self._l1 = l1
        self._bad_shape = bad_shape

    def required_topologies(self) -> tuple[str, ...]:
        return self._topologies

    def requires_invariant(self) -> bool:
        return False

    def requires_l1(self) -> bool:
        return self._l1

    def uses_charge_spin(self) -> bool:
        return False

    def call(
        self,
        descriptor: torch.Tensor,
        atype: torch.Tensor,
        node_mask: torch.Tensor,
        n_node: torch.Tensor,
        topologies: dict,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        l1: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pairs = topologies[ALL_PAIRS]
        n = descriptor.shape[0]
        if self._bad_shape:
            return descriptor.new_zeros((n,))
        assert l1 is not None
        dipole = l1.to(pairs.vec.dtype).sum(dim=-1)
        dipole = torch.where(node_mask[:, None], dipole, torch.zeros_like(dipole))
        src, dst = pairs.index[0], pairs.index[1]
        r_sq = (pairs.vec * pairs.vec).sum(dim=-1)
        weight = torch.exp(-0.1 * r_sq)
        pi, pj = dipole[src], dipole[dst]
        e_pair = weight * (
            (pi * pj).sum(dim=-1)
            + 0.3 * (pi * pairs.vec).sum(dim=-1) * (pj * pairs.vec).sum(dim=-1)
        )
        half = 0.5 * torch.where(pairs.mask, e_pair, torch.zeros_like(e_pair))
        energy = segment_sum(half, src, n) + segment_sum(half, dst, n)
        return energy.reshape(n, 1)

    def serialize(self) -> dict:
        return {"type": "contract_probe"}


def test_vector_only_readout() -> None:
    """The pair response needs no scalar features or scalar cotangents."""
    from deepmd.execution.programs.long_range import (
        prepare_long_range,
    )

    model = _model("les")
    learned = model.atomic_model
    learned.long_range = _ContractLongRange(l1=True)
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [1.35, 0.1, 0.2]]]))
    atype = _tensor(np.array([[0, 1]]), torch.int64)
    graph, types, _ = build_batch_graph(model, "dense", coord, atype, None, None)
    topology = learned.build_topologies(coord[0], graph.n_node, None, atype=types)
    batch = prepare_long_range(
        learned, graph, types, types >= 0, None, None, None, topology
    )
    vectors = _tensor(np.array([[0.1, 0.3, 0.5], [0.7, 0.5, 0.4]])).requires_grad_()
    result = batch.evaluate(vectors.new_zeros((2, 4)), vectors.unsqueeze(-1))
    r = (coord[0, 1] - coord[0, 0]).requires_grad_()
    p, q = vectors.unbind()
    energy = torch.exp(-0.1 * r.dot(r)) * (p.dot(q) + 0.3 * p.dot(r) * q.dot(r))
    g, grad = torch.autograd.grad(energy, (r, vectors), create_graph=True)
    assert result.invariant is None
    torch.testing.assert_close(result.l1, grad.unsqueeze(-1))
    torch.testing.assert_close(result.force, torch.stack((g, -g)))
    torch.testing.assert_close(result.virial, -torch.outer(g, r).reshape(1, 9))
    torch.testing.assert_close(
        torch.autograd.grad(result.force.square().sum(), vectors),
        torch.autograd.grad(2 * g.square().sum(), vectors),
    )


def test_long_range_public_support_and_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public descriptor opt-in is distinct from topology, l=1, condition, graph and vacuum checks."""
    base_config = _config("les")
    base_config.pop("long_range")
    base = get_model(base_config).to(env.DEVICE).eval()
    descriptor = base.atomic_model.descriptor
    fitting = base.atomic_model.fitting_net

    # Non-energy and intensive heads are rejected before component assembly.
    prop_config = copy.deepcopy(base_config)
    prop_config["fitting_net"] = {"type": "property", "task_dim": 1, "neuron": [8]}
    prop_model = get_model(prop_config)
    with pytest.raises(ValueError, match="extensive, differentiable scalar energy"):
        DPAtomicModel(
            prop_model.atomic_model.descriptor,
            prop_model.atomic_model.fitting_net,
            ["A", "B"],
            long_range=_ContractLongRange(),
        )

    # Topology declarations must be non-empty, unique and known.
    for bad_topologies, match in (
        ((), "at least one required topology"),
        ((ALL_PAIRS, ALL_PAIRS), "duplicate required topologies"),
        (("unknown_topology",), "unknown topology"),
    ):
        with pytest.raises(ValueError, match=match):
            DPAtomicModel(
                descriptor,
                fitting,
                ["A", "B"],
                long_range=_ContractLongRange(topologies=bad_topologies),
            )

    # DPA4 with lmax=0 stays within public support for scalar long-range,
    # but fails the separate l=1 requirement.
    dpa4_l0_config = _config("les", descriptor="dpa4")
    dpa4_l0_config["descriptor"].update(lmax=0, mmax=0, kmax=0)
    dpa4_l0 = get_model(dpa4_l0_config)
    assert dpa4_l0.atomic_model.descriptor.supports_long_range()
    assert dpa4_l0.atomic_model.descriptor.get_l1_channels() == 0
    with pytest.raises(ValueError, match="degree-one"):
        DPAtomicModel(
            dpa4_l0.atomic_model.descriptor,
            dpa4_l0.atomic_model.fitting_net,
            ["A", "B"],
            long_range=_ContractLongRange(l1=True),
        )

    # The descriptor and the charge constraint must fold the same state.
    cs_config = _config("les", constraint={"source": "charge_spin"})
    with pytest.raises(ValueError, match="add_chg_spin_ebd"):
        get_model(cs_config)
    cs_config["descriptor"].update(
        n_radial=8,
        precision="float32",
        add_chg_spin_ebd=True,
        default_chg_spin=[0.0, 1.0],
    )
    cs_config["fitting_net"]["precision"] = "float32"
    conditioned = get_model(cs_config).eval().atomic_model
    conditioned.descriptor.enable_compression(0.5)
    with pytest.raises(ValueError, match="folds the charge/spin condition"):
        DPAtomicModel(
            conditioned.descriptor,
            conditioned.fitting_net,
            ["A", "B"],
            long_range=conditioned.long_range,
        )

    # Graph-domain invariants hold independently of public descriptor opt-in.
    for attr, value in (
        ("uses_graph_lower", lambda: False),
        ("uses_neighbor_slots", True),
        ("mixed_types", lambda: False),
        ("requires_complete_frames", lambda: True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(descriptor, attr, value)
            with pytest.raises(NotImplementedError, match="NeighborGraph"):
                DPAtomicModel(
                    descriptor, fitting, ["A", "B"], long_range=_ContractLongRange()
                )

    # Active vacuum_ref requires graph-native isolated references.
    vac_atomic = _vacuum_model().atomic_model
    with monkeypatch.context() as patch:
        patch.setattr(vac_atomic.descriptor, "supports_graph_vacuum", lambda: False)
        with pytest.raises(ValueError, match="isolated reference atoms on the graph"):
            DPAtomicModel(
                vac_atomic.descriptor,
                copy.deepcopy(vac_atomic.fitting_net),
                vac_atomic.type_map,
                preset_out_bias=vac_atomic.preset_out_bias,
                long_range=_ContractLongRange(),
            )

    # Ownership and full-neighborhood capabilities, plus output shape validation.
    valid = DPAtomicModel(
        descriptor,
        fitting,
        ["A", "B"],
        long_range=_ContractLongRange(bad_shape=True),
    ).to(env.DEVICE)
    assert valid.requires_full_neighbor_list()
    assert not valid.supports_ranked_graph()
    assert not valid.supports_edge_parallel()
    coord, atype = _batch()
    batch = build_batch_graph(
        EnergyModel(atomic_model_=valid).eval(),
        "dense",
        coord[:1],
        atype[:1],
        None,
        None,
    )
    tops = valid.build_topologies(coord[0], batch.graph.n_node, None, atype=batch.atype)
    with pytest.raises(ValueError, match="Expected long-range energy with shape"):
        valid.forward_common_atomic_graph(batch.graph, batch.atype, topologies=tops)


@pytest.mark.parametrize("descriptor_kind", ["dpa4", "dpa4c"])
def test_l1_long_range_vacuum_derivatives_and_short_range_isolation(
    descriptor_kind: str,
) -> None:
    """Short-range paths do not materialize l=1; l=1 long-range preserves vacuum and 1st/2nd derivatives."""
    config = _config("les", constraint=None, descriptor=descriptor_kind)
    config.pop("long_range")
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    config["descriptor"].update(
        add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0], precision="float64"
    )
    if descriptor_kind == "dpa4":
        config["descriptor"].update(random_gamma=False)
    config["fitting_net"].update(precision="float64", vacuum_ref=True)

    short_range = get_model(config).to(env.DEVICE).eval()
    sr_bias = short_range.atomic_model.out_bias.clone()
    sr_bias[0, :, 0] = torch.tensor([-3.0, 0.5], dtype=torch.float64, device=env.DEVICE)
    short_range.atomic_model.set_out_bias(sr_bias)

    coord_np = np.random.default_rng(42).uniform(0.0, 2.5, (1, 3, 3))
    atype_np = np.array([[0, 1, 1]], dtype=np.int64)
    coord = _tensor(coord_np)
    atype = _tensor(atype_np, torch.int64)

    # Short-range evaluation never requests or materializes degree-one vectors.
    seen_l1: list[tuple[bool, object]] = []
    sr_desc = short_range.atomic_model.descriptor
    orig_call_graph = sr_desc.call_graph

    def spy_call_graph(*args: object, **kwargs: object) -> object:
        features = orig_call_graph(*args, **kwargs)
        seen_l1.append((bool(kwargs.get("return_l1", False)), features.l1))
        return features

    sr_desc.call_graph = spy_call_graph
    sr_out = short_range(coord, atype)
    sr_desc.call_graph = orig_call_graph
    assert seen_l1 and all(not requested and l1 is None for requested, l1 in seen_l1)

    # Assemble the l=1 long-range model on the same vacuum-referenced backbone.
    atomic = DPAtomicModel(
        descriptor=copy.deepcopy(sr_desc),
        fitting=copy.deepcopy(short_range.atomic_model.fitting_net),
        type_map=["O", "H"],
        preset_out_bias=short_range.atomic_model.preset_out_bias,
        long_range=_ContractLongRange(l1=True),
    ).to(env.DEVICE)
    atomic.set_out_bias(sr_bias.clone())
    model = EnergyModel(atomic_model_=atomic).to(env.DEVICE).eval()

    out = model(coord, atype, do_atomic_virial=True)
    assert (out["energy"] - sr_out["energy"]).abs().item() > 1e-4

    # Vacuum reference: isolated atom keeps its reference bias and folds exactly.
    isolated = model(
        coord[:, :1], atype[:, :1], charge_spin=_tensor(np.array([[0.0, 1.0]]))
    )
    torch.testing.assert_close(
        isolated["energy"].reshape(()),
        torch.tensor(-3.0, dtype=torch.float64, device=env.DEVICE),
        rtol=0,
        atol=1e-12,
    )
    folded = copy.deepcopy(model)
    folded.fold_vacuum_reference()
    torch.testing.assert_close(
        folded(coord, atype)["energy"], out["energy"], atol=1e-12, rtol=0
    )

    _assert_energy_derivatives(
        model,
        coord_np,
        atype_np,
        output=out,
        step=1e-6,
        force_atol=1e-7,
        virial_atol=1e-7,
        hessian_atol=1e-6,
    )
    torch.testing.assert_close(
        out["atom_virial"].sum(1), out["virial"], atol=1e-11, rtol=0
    )
