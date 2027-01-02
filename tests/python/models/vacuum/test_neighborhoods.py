# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph-native isolated references must not allocate a dense sel-sized list."""

import dataclasses
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.descriptor.representation.features import (
    GraphFeatures,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.python.models.vacuum.inputs import (
    BIAS,
    make_model,
    make_model_with_nonzero_mean,
)


def bounded_reference(
    model: DPAtomicModel,
) -> tuple[torch.Tensor, NeighborGraph, torch.Tensor, dict[str, torch.Tensor]]:
    """Use two explicitly bounded dense slots, never the descriptor's sel.

    The native-spin interface is graph-only, so adapt the dense quartet and
    pass spin on its flat node axis. Nonmagnetic models also evaluate
    the supplied slots directly.
    """
    dtype = model.fitting_net.bias_atom_e.dtype
    coord = torch.zeros((2, 1, 3), dtype=dtype, device=default_device())
    atype = torch.arange(2, dtype=torch.int64, device=default_device()).reshape(2, 1)
    nlist = torch.full((2, 1, 2), -1, dtype=torch.int64, device=default_device())
    mapping = torch.zeros((2, 1), dtype=torch.int64, device=default_device())
    graph, flat_atype = graph_from_dense_quartet(coord, atype, nlist, mapping)
    # Neutral O and H atoms have two and one unpaired electrons, respectively.
    conditions = {}
    if model.add_chg_spin_ebd:
        conditions["charge_spin"] = torch.tensor(
            [[0, 3], [0, 2]], dtype=dtype, device=default_device()
        )
    if model.add_spin_ebd:
        conditions["spin"] = torch.tensor(
            [[0, 0, 2], [0, 0, 1]], dtype=dtype, device=default_device()
        )
    descriptor = model.descriptor
    expected = descriptor.call_graph(
        graph,
        flat_atype,
        type_embedding=descriptor.graph_type_embedding_table(),
        **conditions,
    ).invariant
    if not model.add_spin_ebd:
        dense = descriptor(coord, atype, nlist, mapping=mapping, **conditions)[0]
        rtol, atol = (1e-7, 2e-6) if dtype == torch.float32 else (1e-12, 1e-12)
        torch.testing.assert_close(
            dense.reshape(expected.shape), expected, rtol=rtol, atol=atol
        )
    return expected, graph, flat_atype, conditions


@pytest.mark.parametrize("kind", ["dpa4", "dpa4c"])
@pytest.mark.parametrize(
    "charge,spin,precision",
    [
        (False, False, "float64"),
        (True, False, "float32"),
        (False, True, "float32"),
        (True, True, "float64"),
        (True, True, "float32"),
    ],
)
def test_vacuum_uses_bounded_graph(
    kind: str, charge: bool, spin: bool, precision: str
) -> None:
    tol = 2e-6 if precision == "float32" else 1e-12
    model = make_model(kind, charge, spin, precision)
    expected, *_ = bounded_reference(model)
    descriptor = model.descriptor
    with (
        mock.patch.object(
            descriptor, "get_nnei", side_effect=AssertionError("dense capacity queried")
        ),
        mock.patch.object(
            descriptor, "call", side_effect=AssertionError("dense adapter called")
        ),
    ):
        actual = model.vacuum_descriptor()
    assert actual.shape == (2, descriptor.get_dim_out())
    assert actual.dtype == model.fitting_net.bias_atom_e.dtype
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    assert torch.max(torch.abs(actual)) > 1e-5
    assert not torch.allclose(actual[0], actual[1])


@pytest.mark.parametrize("kind", ["dpa4", "dpa4c"])
def test_empty_and_masked_edges_preserve_conditions(kind: str) -> None:
    model = make_model(kind, charge=True, spin=True)
    expected, dense_graph, atype, conditions = bounded_reference(model)
    torch.testing.assert_close(model.vacuum_descriptor(), expected, atol=1e-12, rtol=0)
    for nedges in (0, 1, 7):
        graph = dataclasses.replace(
            dense_graph,
            edge_index=atype.new_tensor([[1], [0]]).expand(2, nedges),
            edge_vec=torch.ones(
                (nedges, 3), dtype=torch.float64, device=default_device()
            ),
            edge_mask=torch.zeros(nedges, dtype=torch.bool, device=default_device()),
            destination_order=None,
            destination_row_ptr=None,
            source_order=None,
            source_row_ptr=None,
        )
        actual = model.descriptor.call_graph(graph, atype, **conditions).invariant
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
    for other in (
        {"spin": conditions["spin"]},
        {**conditions, "spin": torch.zeros_like(conditions["spin"])},
    ):
        actual = model.descriptor.call_graph(dense_graph, atype, **other).invariant
        assert torch.max(torch.abs(actual - expected)) > 1e-7


def test_dense_forward_keeps_its_own_reference_semantics() -> None:
    """A nonzero vacant-slot contribution cancels on isolated atoms."""
    model = make_model_with_nonzero_mean("dpa1")
    descriptor = model.descriptor
    coord = torch.zeros((2, 1, 3), dtype=torch.float64, device=default_device())
    atype = torch.arange(2, dtype=torch.int64, device=default_device()).reshape(2, 1)
    nlist = torch.full((2, 1, 2), -1, dtype=torch.int64, device=default_device())
    mapping = torch.zeros((2, 1), dtype=torch.int64, device=default_device())
    expected = descriptor(coord, atype, nlist, mapping=mapping)[0][:, 0]
    with mock.patch.object(
        descriptor, "call_graph", wraps=descriptor.call_graph
    ) as evaluate:
        torch.testing.assert_close(
            model.vacuum_descriptor(), expected, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            evaluate.call_args.kwargs["type_embedding"],
            descriptor.graph_type_embedding_table(),
            rtol=0,
            atol=0,
        )
        evaluate.reset_mock()
        descriptor.select_ranked_neighbors()
        torch.testing.assert_close(
            model.vacuum_descriptor(), expected, rtol=1e-12, atol=1e-12
        )
        assert evaluate.called
        assert evaluate.call_args.args[0].selection is not None
    before = model.forward_atomic(coord, atype, nlist, mapping=mapping)["energy"]
    torch.testing.assert_close(
        before[:, 0], model.fitting_net.bias_atom_e, rtol=1e-12, atol=1e-12
    )
    model.fold_vacuum_reference()
    after = model.forward_atomic(coord, atype, nlist, mapping=mapping)["energy"]
    torch.testing.assert_close(after, before, rtol=1e-12, atol=1e-12)


def test_full_neighbor_hybrid_preserves_isolated_reference() -> None:
    """A hybrid cannot slice or pad a graph-only child's unbounded selection."""
    from deepmd.dpmodel.descriptor.representation.hybrid import (
        DescrptHybrid,
    )

    model = make_model("dpa4c")
    child = model.descriptor
    expected = model.vacuum_descriptor()
    with mock.patch.object(
        child, "get_nsel", side_effect=AssertionError("dense capacity queried")
    ):
        model.descriptor = DescrptHybrid(list=[child])
        torch.testing.assert_close(
            model.vacuum_descriptor(), expected, rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize(
    "kind,spin,numb_fparam",
    [("dpa1", False, 0), ("dpa4", False, 0), ("dpa4", True, 0), ("dpa4", True, 1)],
)
def test_additive_reference(
    monkeypatch: pytest.MonkeyPatch, kind: str, spin: bool, numb_fparam: int
) -> None:
    """The fitted, site and on-site terms each lose their own isolated value."""
    model = make_model(kind, spin=spin, numb_fparam=numb_fparam)
    model.fitting_net.bias_atom_e.copy_(model.fitting_net.bias_atom_e.new_tensor(BIAS))
    descriptor = model.descriptor

    def site_features(
        graph: NeighborGraph, atype: torch.Tensor, **kwargs: object
    ) -> GraphFeatures:
        if kind == "dpa1":
            assert graph.selection is not None
        # Constant features cancel the fitting except for its type bias.
        degree = torch.bincount(
            graph.edge_index[1, graph.edge_mask], minlength=len(atype)
        )
        site = (atype.to(graph.edge_vec.dtype) + 2.0) * (degree + 1)
        features = graph.edge_vec.new_zeros((len(atype), descriptor.get_dim_out()))
        return GraphFeatures(features, site_energy=site[:, None])

    monkeypatch.setattr(descriptor, "call_graph", site_features)
    monkeypatch.setattr(descriptor, "has_additive_energy", lambda: True)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.tensor([[1, 0, -1]], device=default_device())
    nlist = torch.tensor([[[1], [0], [-1]]], device=default_device())
    if kind == "dpa1":
        graph = build_bounded_graph(
            coord,
            atype,
            None,
            model.get_rcut(),
            model.get_nsel(),
            edge_dtype=coord.dtype,
        )
        types = atype.ravel()
    else:
        graph, types = graph_from_dense_quartet(coord, atype, nlist, None)
    fparam = (
        torch.tensor([[0.7]], dtype=torch.float64, device=default_device())
        if numb_fparam
        else None
    )
    moments = None
    expected = torch.tensor(
        [BIAS[1][0] + 3, BIAS[0][0] + 2, 0.0],
        dtype=torch.float64,
        device=default_device(),
    )
    if spin:
        if numb_fparam:
            model.fitting_net.reinit_exclude([1])
        else:
            model.reinit_atom_exclude([1])
        monkeypatch.setattr(descriptor, "has_onsite_spin_energy", lambda: True)
        monkeypatch.setattr(
            descriptor,
            "onsite_spin_energy",
            lambda spin, atype: spin.square().sum(dim=-1, keepdim=True),
        )
        moments = torch.tensor(
            [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
            dtype=torch.float64,
            device=default_device(),
        )
        expected[0] = 0.0
        expected[1] += 3**2 - 2**2  # Oxygen's reference moment is two.

    def check() -> None:
        result = model.forward_common_atomic_graph(
            graph, types, fparam=fparam, spin=moments
        )
        torch.testing.assert_close(
            result["energy"][:, 0], expected, rtol=1e-12, atol=1e-12
        )
        if kind == "dpa4" and not spin:
            with pytest.raises(NotImplementedError, match="full neighbor list"):
                model.forward_common_atomic(coord, atype, nlist)

    check()
    model.fold_vacuum_reference()
    assert not model.fitting_net.needs_vacuum_descriptor()
    check()


def test_advertised_energy_requires_its_evaluator() -> None:
    """An advertised site term requires graph features carrying its energy."""
    model = make_model("dpa1")
    descriptor = model.descriptor
    with (
        mock.patch.object(descriptor, "has_additive_energy", return_value=True),
        pytest.raises(NotImplementedError, match="additive site energies"),
    ):
        model.forward_atomic(
            torch.zeros((1, 1, 3), dtype=torch.float64, device=default_device()),
            torch.zeros((1, 1), dtype=torch.int64, device=default_device()),
            torch.full((1, 1, 2), -1, device=default_device()),
        )
    with mock.patch.object(descriptor, "has_onsite_spin_energy", return_value=True):
        with pytest.raises(NotImplementedError, match="onsite_spin_energy"):
            model.fold_vacuum_reference()
        # Implemented hooks may contribute nothing at the reference moment.
        with mock.patch.object(descriptor, "onsite_spin_energy", return_value=None):
            model.fold_vacuum_reference()


@pytest.mark.parametrize(
    "kind,charge,spin",
    [
        ("dpa4", False, False),
        ("dpa4", True, True),
        ("dpa4c", False, False),
        ("dpa4c", True, True),
    ],
)
def test_folding_matches_appended_reference_frames(
    kind: str, charge: bool, spin: bool
) -> None:
    """Folding must match reference nodes carried alongside a real cluster."""
    model = make_model(kind, charge, spin)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.2, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.tensor([[0, 1]], dtype=torch.int64, device=default_device())
    nlist = torch.tensor(
        [[[1, -1], [0, -1]]], dtype=torch.int64, device=default_device()
    )
    graph, atype = graph_from_dense_quartet(coord, atype, nlist, None)
    conditions = {}
    if charge:
        conditions["charge_spin"] = torch.tensor(
            [[1.0, 2.0]], dtype=torch.float64, device=default_device()
        )
    if spin:
        conditions["spin"] = torch.tensor(
            [[0.2, 0.4, 1.0], [0.0, 0.0, 0.0]],
            dtype=torch.float64,
            device=default_device(),
        )
    before = model.forward_atomic_graph(graph, atype, **conditions)["energy"]
    model.fold_vacuum_reference()
    assert not model.fitting_net.needs_vacuum_descriptor()
    after = model.forward_atomic_graph(graph, atype, **conditions)["energy"]
    torch.testing.assert_close(after, before, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", ["dpa1", "dpa2"])
@pytest.mark.parametrize(
    "numb_fparam,numb_aparam", [(0, 0), (1, 0), (0, 1)]
)  # bias folding or conditioned reference table
def test_full_graph_uses_ranked_vacuum_reference(
    kind: str, numb_fparam: int, numb_aparam: int
) -> None:
    """A full graph retains the fitted reference from the bounded neighborhood."""
    model = make_model_with_nonzero_mean(
        kind, numb_fparam=numb_fparam, numb_aparam=numb_aparam
    )
    descriptor = model.descriptor
    assert descriptor.uses_full_neighbors()
    assert not descriptor.supports_graph_vacuum()
    iso_coord = torch.zeros((2, 1, 3), dtype=torch.float64, device=default_device())
    iso_atype = torch.arange(2, dtype=torch.int64, device=default_device()).reshape(
        2, 1
    )
    iso_nlist = torch.full((2, 1, 2), -1, dtype=torch.int64, device=default_device())
    iso_graph, iso_atype = graph_from_dense_quartet(
        iso_coord, iso_atype, iso_nlist, None
    )
    graph_reference = descriptor.call_graph(
        iso_graph, iso_atype, type_embedding=descriptor.graph_type_embedding_table()
    ).invariant
    dense_reference = descriptor(
        iso_coord,
        iso_atype[:, None],
        iso_nlist,
        mapping=torch.zeros_like(iso_nlist[..., 0]),
    )[0][:, 0]
    assert torch.max(torch.abs(graph_reference - dense_reference)) > 1e-7
    torch.testing.assert_close(
        model.vacuum_descriptor(), dense_reference, rtol=1e-12, atol=1e-12
    )

    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.2, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.tensor([[0, 1]], dtype=torch.int64, device=default_device())
    nlist = torch.tensor(
        [[[1, -1], [0, -1]]], dtype=torch.int64, device=default_device()
    )
    graph, atype = graph_from_dense_quartet(coord, atype, nlist, None)
    fparam = (
        torch.tensor([[0.7]], dtype=torch.float64, device=default_device())
        if numb_fparam
        else None
    )
    aparam = (
        torch.tensor([[0.2], [0.6]], dtype=torch.float64, device=default_device())
        if numb_aparam
        else None
    )
    gg = descriptor.call_graph(
        graph, atype, type_embedding=descriptor.graph_type_embedding_table()
    ).invariant
    expected = model.fitting_net.call_graph(
        gg,
        atype,
        fparam=fparam.expand(2, -1) if numb_fparam else None,
        aparam=aparam,
        vacuum_descriptor=dense_reference,
    )["energy"]
    with mock.patch.object(
        descriptor, "call", side_effect=AssertionError("dense adapter called")
    ):
        before = model.forward_atomic_graph(graph, atype, fparam=fparam, aparam=aparam)[
            "energy"
        ]
    torch.testing.assert_close(before, expected, rtol=1e-12, atol=1e-12)
    model.fold_vacuum_reference()
    assert not model.fitting_net.needs_vacuum_descriptor()
    after = model.forward_atomic_graph(graph, atype, fparam=fparam, aparam=aparam)[
        "energy"
    ]
    torch.testing.assert_close(after, before, rtol=1e-12, atol=1e-12)
