# SPDX-License-Identifier: LGPL-3.0-or-later
"""Communication, edge precision and export capabilities of composed models."""

import copy

import pytest

from deepmd.config.factory import (
    get_model,
)
from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.inner_potential import (
    InnerPotentialAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.descriptor import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)

from ...cases.models.bridging import (
    TYPE_MAP,
    ZBL_CONFIG,
)


def _inner_potential() -> InnerPotentialAtomicModel:
    """Simplest concrete BaseAtomicModel: no descriptor at all."""
    return InnerPotentialAtomicModel(type_map=TYPE_MAP, rcut=4.0, sel=[8])


def _dp_atomic_model(descriptor) -> DPAtomicModel:
    fitting = InvarFitting(
        "energy",
        len(TYPE_MAP),
        descriptor.get_dim_out(),
        1,
        mixed_types=descriptor.mixed_types(),
    )
    return DPAtomicModel(descriptor, fitting, type_map=TYPE_MAP)


def _dpa4_descriptor(bridging: bool) -> DescrptDPA4:
    kwargs = dict(ZBL_CONFIG["descriptor"])
    del kwargs["type"]
    kwargs["ntypes"] = len(TYPE_MAP)
    if bridging:
        kwargs.update(type_map=TYPE_MAP, contact_clamp=0.75)
    return DescrptDPA4(**kwargs)


def test_analytical_edges() -> None:
    """A local term accepts single-precision edges and requires no halo exchange."""
    model = _inner_potential()
    assert not model.has_message_passing_across_ranks()
    assert model.supports_edge_parallel()
    assert not model.uses_compact_edge_pairs()
    assert model.supports_graph_export()
    assert model.graph_edge_dtype() == "float32"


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
    assert plain.uses_compact_edge_pairs() is bool(
        plain.descriptor.uses_compact_edge_pairs()
    )


def test_hybrid_descriptor_aggregates_communication() -> None:
    """A hybrid exchanges features when any child needs remote nodes."""
    from deepmd.dpmodel.descriptor.hybrid import (
        DescrptHybrid,
    )

    dpa4 = _dpa4_descriptor(bridging=False)
    sea = DescrptSeA(rcut=4.0, rcut_smth=3.5, sel=[8, 8])

    with pytest.raises(ValueError, match="cannot update the contact clamp"):
        DescrptHybrid(list=[_dpa4_descriptor(bridging=True), sea])
    mixed = DescrptHybrid(list=[dpa4, sea])
    assert not mixed.uses_graph_lower()
    assert mixed.has_message_passing_across_ranks()
    assert mixed.supports_edge_parallel()
    local = DescrptHybrid(list=[sea, DescrptSeA(rcut=4.0, rcut_smth=3.5, sel=[8, 8])])
    assert not local.has_message_passing_across_ranks()


def test_bridged_graph_capabilities() -> None:
    """The learned term requires halo exchange and double-precision edges."""
    atomic = get_model(copy.deepcopy(ZBL_CONFIG)).atomic_model
    assert atomic.has_message_passing_across_ranks()
    assert atomic.supports_edge_parallel()
    assert atomic.supports_graph_export()
    assert atomic.graph_edge_dtype() == "float64"
    assert not atomic.get_intensive()
    assert atomic.get_compute_stats_distinguish_types() == any(
        child.get_compute_stats_distinguish_types() for child in atomic.models
    )


def test_linear_aggregation_mixed_children(monkeypatch: pytest.MonkeyPatch) -> None:
    """A single child can require communication, veto parallelism or require FP64."""
    first, second = _inner_potential(), _inner_potential()
    pair = LinearEnergyAtomicModel([first, second], type_map=TYPE_MAP, weights="sum")
    assert not pair.has_message_passing_across_ranks()
    assert not pair.uses_compact_edge_pairs()
    assert pair.supports_edge_parallel()
    assert pair.supports_graph_export()
    assert pair.graph_edge_dtype() == "float32"
    monkeypatch.setattr(second, "has_message_passing_across_ranks", lambda: True)
    monkeypatch.setattr(second, "uses_compact_edge_pairs", lambda: True)
    monkeypatch.setattr(second, "supports_edge_parallel", lambda: False)
    monkeypatch.setattr(second, "supports_graph_export", lambda: False)
    monkeypatch.setattr(second, "graph_edge_dtype", lambda: "float64")
    mixed = LinearEnergyAtomicModel([first, second], type_map=TYPE_MAP, weights="sum")
    assert mixed.has_message_passing_across_ranks()
    assert mixed.uses_compact_edge_pairs()
    assert not mixed.supports_edge_parallel()
    assert not mixed.supports_graph_export()
    assert mixed.graph_edge_dtype() == "float64"
