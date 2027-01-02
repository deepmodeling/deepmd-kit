# SPDX-License-Identifier: LGPL-3.0-or-later
"""Communication, edge precision and export capabilities of composed models."""

import copy

import pytest

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.terms.inner_potential import (
    InnerPotentialAtomicModel,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from tests.cases.compositions.bridging import (
    TYPE_MAP,
    ZBL_CONFIG,
)


def _inner_potential(
    *,
    precision: str = "float64",
    pair_exclude_types: list[tuple[int, int]] | None = None,
) -> InnerPotentialAtomicModel:
    """Simplest concrete BaseAtomicModel: no descriptor at all."""
    return InnerPotentialAtomicModel(
        type_map=TYPE_MAP,
        rcut=4.0,
        sel=[8],
        precision=precision,
        pair_exclude_types=pair_exclude_types or [],
    )


def _dp_atomic_model(descriptor) -> DPAtomicModel:
    fitting = InvarFitting(
        "energy",
        len(TYPE_MAP),
        descriptor.get_dim_out(),
        1,
        mixed_types=descriptor.mixed_types(),
    )
    return DPAtomicModel(descriptor, fitting, type_map=TYPE_MAP)


def _dpa4_descriptor(bridging: bool, *, precision: str | None = None) -> DescrptDPA4:
    kwargs = dict(ZBL_CONFIG["descriptor"], type_map=TYPE_MAP)
    del kwargs["type"]
    kwargs["ntypes"] = len(TYPE_MAP)
    if precision is not None:
        kwargs["precision"] = precision
    if bridging:
        kwargs["contact_clamp"] = 0.75
    return DescrptDPA4(**kwargs)


def test_analytical_edges() -> None:
    """Edge precision and compact-graph support follow the pair table precision."""
    fp64 = _inner_potential()
    assert not fp64.has_message_passing_across_ranks()
    assert fp64.supports_edge_parallel()
    assert fp64.supports_graph_export()
    assert fp64.graph_edge_dtype() == "float64"
    assert not fp64.supports_canonical_graph()

    for precision in ("float32", "float16", "bfloat16"):
        fp32 = _inner_potential(precision=precision)
        assert fp32.graph_edge_dtype() == "float32"
        assert fp32.supports_canonical_graph()

    excluded = _inner_potential(precision="float32", pair_exclude_types=[(0, 1)])
    assert excluded.graph_edge_dtype() == "float32"
    assert not excluded.supports_canonical_graph()

    # A shared edge tensor uses float32 only when every child accepts it.
    fp32 = _inner_potential(precision="float32")
    unanimous = LinearEnergyAtomicModel([fp32, fp32], type_map=TYPE_MAP, weights="sum")
    assert unanimous.graph_edge_dtype() == "float32"
    assert unanimous.supports_canonical_graph()
    for pair in ([fp32, fp64], [fp64, fp32]):
        mixed = LinearEnergyAtomicModel(pair, type_map=TYPE_MAP, weights="sum")
        assert mixed.graph_edge_dtype() == "float64"
        assert not mixed.supports_canonical_graph()


def test_dp_atomic_model_delegates_to_descriptor() -> None:
    """DPAtomicModel answers every capability from its own descriptor."""
    bridged = _dp_atomic_model(_dpa4_descriptor(bridging=True))
    plain = _dp_atomic_model(_dpa4_descriptor(bridging=False))
    local_only = _dp_atomic_model(DescrptSeA(rcut=4.0, rcut_smth=3.5, sel=[8, 8]))
    assert bridged.has_message_passing_across_ranks() is True
    assert bridged.supports_edge_parallel() is True
    assert plain.has_message_passing_across_ranks() is True
    assert plain.supports_edge_parallel() is True
    assert local_only.has_message_passing_across_ranks() is False
    assert local_only.supports_edge_parallel() is True
    assert plain.graph_edge_dtype() == "float64"
    assert plain.supports_graph_export() is True


def test_hybrid_descriptor_aggregates_communication() -> None:
    """A hybrid exchanges features when any child needs remote nodes."""
    from deepmd.dpmodel.descriptor.representation.hybrid import (
        DescrptHybrid,
    )
    from deepmd.dpmodel.descriptor.unimol.descriptor import (
        DescrptUniMol,
    )

    dpa4 = _dpa4_descriptor(bridging=False)
    sea = DescrptSeA(rcut=4.0, rcut_smth=3.5, sel=[8, 8], type_map=TYPE_MAP)

    with pytest.raises(ValueError, match="cannot update the contact clamp"):
        DescrptHybrid(list=[_dpa4_descriptor(bridging=True), sea])
    mixed = DescrptHybrid(list=[dpa4, sea])
    assert not mixed.uses_full_neighbors()
    assert mixed.has_message_passing_across_ranks()
    assert mixed.supports_edge_parallel()
    global_attention = DescrptUniMol(
        type_map=TYPE_MAP,
        encoder_layers=1,
        encoder_embed_dim=8,
        encoder_attention_heads=1,
        encoder_ffn_embed_dim=8,
        gaussian_kernels=4,
    )
    for children in ([dpa4, global_attention], [global_attention, dpa4]):
        hybrid = DescrptHybrid(list=children)
        assert hybrid.has_message_passing_across_ranks()
        assert not hybrid.supports_edge_parallel()
    assert not DescrptHybrid(list=[sea]).has_message_passing_across_ranks()


def test_bridged_graph_capabilities() -> None:
    """The learned term requires halo exchange and double-precision edges."""
    atomic = build(copy.deepcopy(ZBL_CONFIG)).atomic_model
    assert atomic.has_message_passing_across_ranks()
    assert atomic.supports_edge_parallel()
    assert atomic.supports_graph_export()
    assert atomic.graph_edge_dtype() == "float64"
    assert not atomic.supports_canonical_graph()
    assert not atomic.get_intensive()

    fp32_cfg = copy.deepcopy(ZBL_CONFIG)
    fp32_cfg["descriptor"]["precision"] = "float32"
    fp32_cfg["fitting_net"]["precision"] = "float32"
    bridged_fp32 = build(fp32_cfg).atomic_model
    assert bridged_fp32.graph_edge_dtype() == "float64"
    assert bridged_fp32.supports_canonical_graph()

    dpa4_fp32 = _dp_atomic_model(_dpa4_descriptor(bridging=False, precision="float32"))
    inner_fp64 = InnerPotentialAtomicModel(
        type_map=TYPE_MAP, rcut=dpa4_fp32.get_rcut(), sel=[8], precision="float64"
    )
    mixed = LinearEnergyAtomicModel(
        [dpa4_fp32, inner_fp64], type_map=TYPE_MAP, weights="sum"
    )
    assert mixed.graph_edge_dtype() == "float64"
    assert not mixed.supports_canonical_graph()


def test_linear_aggregation_mixed_children(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every child must permit export, and any can request per-type calibration."""
    first, second = _inner_potential(), _inner_potential()
    monkeypatch.setattr(first, "get_compute_stats_distinguish_types", lambda: False)
    shared = LinearEnergyAtomicModel([first, first], type_map=TYPE_MAP, weights="sum")
    assert not shared.get_compute_stats_distinguish_types()
    assert shared.supports_graph_export()
    monkeypatch.setattr(second, "supports_graph_export", lambda: False)
    for pair in ([first, second], [second, first]):
        mixed = LinearEnergyAtomicModel(pair, type_map=TYPE_MAP, weights="sum")
        assert mixed.get_compute_stats_distinguish_types()
        assert not mixed.supports_graph_export()
