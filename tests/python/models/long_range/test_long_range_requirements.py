# SPDX-License-Identifier: LGPL-3.0-or-later
"""Long-range topology, vector features and derivative contracts."""

import copy

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.long_range import (
    BaseLongRange,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
)
from deepmd.dpmodel.neighbor.topology.geometry import (
    build_topologies,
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
from deepmd.tensors.segments import (
    segment_sum,
)
from tests.cases.compositions.long_range import (
    _batch,
    _config,
    _model,
    _tensor,
    _vacuum_model,
)
from tests.python.models.long_range.derivatives import (
    _assert_energy_derivatives,
)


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

    def forward(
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
    from deepmd.execution.response.long_range import (
        prepare_long_range,
    )

    model = _model("les")
    learned = model.atomic_model
    learned.long_range = _ContractLongRange(l1=True)
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [1.35, 0.1, 0.2]]]))
    atype = _tensor(np.array([[0, 1]]), torch.int64)
    graph, types, _ = build_batch_graph(model, "dense", coord, atype, None, None)
    topology = build_topologies(
        learned.required_topologies(), coord[0], graph.n_node, None, atype=types
    )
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


@pytest.fixture
def short_range() -> DPAtomicModel:
    config = _config("les")
    config.pop("long_range")
    return build(config).to(default_device()).eval().atomic_model


def test_long_range_component_requirements(short_range: DPAtomicModel) -> None:
    """Check the energy head, topology and degree-one features at assembly."""
    prop_config = _config("les")
    prop_config.pop("long_range")
    prop_config["fitting_net"] = {"type": "property", "task_dim": 1, "neuron": [8]}
    prop_model = build(prop_config)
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
                short_range.descriptor,
                short_range.fitting_net,
                ["A", "B"],
                long_range=_ContractLongRange(topologies=bad_topologies),
            )

    # DPA4 with lmax=0 stays within public support for scalar long-range,
    # but fails the separate l=1 requirement.
    dpa4_l0_config = _config("les", descriptor="dpa4")
    dpa4_l0_config["descriptor"].update(lmax=0, mmax=0, kmax=0)
    dpa4_l0 = build(dpa4_l0_config)
    assert dpa4_l0.atomic_model.descriptor.supports_long_range()
    assert dpa4_l0.atomic_model.descriptor.get_l1_channels() == 0
    with pytest.raises(ValueError, match="degree-one"):
        DPAtomicModel(
            dpa4_l0.atomic_model.descriptor,
            dpa4_l0.atomic_model.fitting_net,
            ["A", "B"],
            long_range=_ContractLongRange(l1=True),
        )


def test_compression_requires_the_same_folded_charge_state() -> None:
    """The descriptor and the charge constraint must fold the same state."""
    cs_config = _config("les", constraint={"source": "charge_spin"})
    with pytest.raises(ValueError, match="add_chg_spin_ebd"):
        build(cs_config)
    cs_config["descriptor"].update(
        n_radial=8,
        precision="float32",
        add_chg_spin_ebd=True,
        default_chg_spin=[0.0, 1.0],
    )
    cs_config["fitting_net"]["precision"] = "float32"
    conditioned = build(cs_config).eval().atomic_model
    conditioned.descriptor.enable_compression(0.5)
    with pytest.raises(ValueError, match="folds the charge/spin condition"):
        DPAtomicModel(
            conditioned.descriptor,
            conditioned.fitting_net,
            ["A", "B"],
            long_range=conditioned.long_range,
        )


def test_long_range_graph_requirements(
    short_range: DPAtomicModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both real atoms and vacuum references require graph-native features."""
    descriptor = short_range.descriptor
    fitting = short_range.fitting_net
    for attr, value in (
        ("uses_full_neighbors", lambda: False),
        ("uses_ranked_neighbors", lambda: True),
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


def test_long_range_atomic_output_shape(short_range: DPAtomicModel) -> None:
    """Full neighborhoods must return one scalar per atom with a channel axis."""
    valid = DPAtomicModel(
        short_range.descriptor,
        short_range.fitting_net,
        ["A", "B"],
        long_range=_ContractLongRange(bad_shape=True),
    ).to(default_device())
    assert valid.requires_full_neighbors()
    assert not valid.supports_ranked_neighbors()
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
    tops = build_topologies(
        valid.required_topologies(),
        coord[0],
        batch.graph.n_node,
        None,
        atype=batch.atype,
    )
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

    short_range = build(config).to(default_device()).eval()
    sr_bias = short_range.atomic_model.out_bias.clone()
    sr_bias[0, :, 0] = torch.tensor(
        [-3.0, 0.5], dtype=torch.float64, device=default_device()
    )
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
    sr_out = forward_graph(short_range, coord, atype)
    sr_desc.call_graph = orig_call_graph
    assert seen_l1 and all(not requested and l1 is None for requested, l1 in seen_l1)

    # Assemble the l=1 long-range model on the same vacuum-referenced backbone.
    atomic = DPAtomicModel(
        descriptor=copy.deepcopy(sr_desc),
        fitting=copy.deepcopy(short_range.atomic_model.fitting_net),
        type_map=["O", "H"],
        preset_out_bias=short_range.atomic_model.preset_out_bias,
        long_range=_ContractLongRange(l1=True),
    ).to(default_device())
    atomic.set_out_bias(sr_bias.clone())
    model = EnergyModel(atomic_model_=atomic).to(default_device()).eval()

    out = forward_graph(model, coord, atype, do_atomic_virial=True)
    assert (out["energy"] - sr_out["energy"]).abs().item() > 1e-4

    # Vacuum reference: isolated atom keeps its reference bias and folds exactly.
    isolated = forward_graph(
        model, coord[:, :1], atype[:, :1], charge_spin=_tensor(np.array([[0.0, 1.0]]))
    )
    torch.testing.assert_close(
        isolated["energy"].reshape(()),
        torch.tensor(-3.0, dtype=torch.float64, device=default_device()),
        rtol=0,
        atol=1e-12,
    )
    folded = copy.deepcopy(model)
    folded.fold_vacuum_reference()
    torch.testing.assert_close(
        forward_graph(folded, coord, atype)["energy"], out["energy"], atol=1e-12, rtol=0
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
