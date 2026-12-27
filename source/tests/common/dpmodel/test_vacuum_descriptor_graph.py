# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph-native isolated references must not allocate a dense sel-sized list."""

import dataclasses
from unittest import (
    mock,
)

import numpy as np
import pytest

from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.dpa2 import (
    DescrptDPA2,
)
from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    graph_from_dense_quartet,
)

from ...dpa4_fixtures import (
    jitter_zero_arrays,
)

TYPE_MAP = ["O", "H"]
BIAS = [[-3.0], [0.5]]


def make_model(
    kind: str,
    charge: bool = False,
    spin: bool = False,
    precision: str = "float64",
    numb_fparam: int = 0,
    numb_aparam: int = 0,
) -> DPAtomicModel:
    """Activate learned condition heads so missing inputs cannot pass by chance."""
    if kind == "dpa1":
        descriptor = DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[2],
            ntypes=2,
            attn_layer=0,
            axis_neuron=2,
            neuron=[4, 8],
            precision=precision,
            seed=3,
        )
    elif kind == "dpa2":
        descriptor = DescrptDPA2(
            ntypes=2,
            repinit={
                "rcut": 4.0,
                "rcut_smth": 0.5,
                "nsel": 2,
                "neuron": [4, 8],
                "axis_neuron": 2,
            },
            repformer={
                "rcut": 3.0,
                "rcut_smth": 0.5,
                "nsel": 1,
                "nlayers": 1,
                "g1_dim": 8,
                "g2_dim": 4,
                "axis_neuron": 2,
                "update_g1_has_attn": False,
            },
            precision=precision,
            seed=3,
        )
    else:
        cls = DescrptDPA4 if kind == "dpa4" else DescrptDPA4C
        kwargs = {
            "ntypes": 2,
            "rcut": 4.0,
            "channels": 8,
            "n_radial": 4,
            "lmax": 2,
            "precision": precision,
            "seed": 3,
            "add_chg_spin_ebd": charge,
            "default_chg_spin": [0, 1] if charge else None,
            "use_spin": [True, False] if spin else None,
        }
        if kind == "dpa4":
            kwargs.update(sel=8, mmax=1, n_blocks=1)
        descriptor = cls(**kwargs)
        descriptor = cls.deserialize(
            jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(7))
        )
        if kind == "dpa4c" and spin:
            descriptor.spin.spin_gate[...] = 1.0
    fitting = InvarFitting(
        "energy",
        2,
        descriptor.get_dim_out(),
        1,
        neuron=[8],
        mixed_types=descriptor.mixed_types(),
        precision=precision,
        vacuum_ref=True,
        numb_fparam=numb_fparam,
        numb_aparam=numb_aparam,
        seed=1,
    )
    return DPAtomicModel(
        descriptor,
        fitting,
        type_map=TYPE_MAP,
        preset_out_bias={"energy": BIAS},
    )


def bounded_reference(model: DPAtomicModel):
    """Use two explicitly bounded dense slots, never the descriptor's sel.

    The native-spin interface is graph-only, so adapt the dense quartet and
    pass spin on its flat node axis. Spin-less models also exercise the
    descriptor's dense compatibility adapter directly.
    """
    dtype = model.fitting_net.bias_atom_e.dtype
    coord = np.zeros((2, 1, 3), dtype=dtype)
    atype = np.arange(2, dtype=np.int64).reshape(2, 1)
    nlist = np.full((2, 1, 2), -1, dtype=np.int64)
    mapping = np.zeros((2, 1), dtype=np.int64)
    graph, flat_atype = graph_from_dense_quartet(coord, atype, nlist, mapping)
    conditions = {
        key: np.asarray(value, dtype=dtype)
        for key, value in model.vacuum_conditions().items()
    }
    descriptor = model.descriptor
    expected = descriptor.call_graph(
        graph,
        flat_atype,
        type_embedding=descriptor.graph_type_embedding_table(),
        **conditions,
    ).invariant
    if not model.add_spin_ebd:
        dense = descriptor(coord, atype, nlist, mapping=mapping, **conditions)[0]
        rtol, atol = (1e-7, 2e-6) if dtype == np.float32 else (1e-12, 1e-12)
        np.testing.assert_allclose(
            dense.reshape(expected.shape), expected, rtol=rtol, atol=atol
        )
    return expected, graph, flat_atype, conditions


@pytest.mark.parametrize("kind", ["dpa4", "dpa4c"])
def test_cartesian_node_features(kind: str) -> None:
    """Requesting final vectors preserves scalar features under rigid rotation."""
    descriptor = make_model(kind).descriptor
    coord = np.array([[[0.0, 0.0, 0.0], [1.2, 0.3, -0.6]]])
    atype = np.array([[0, 1]], dtype=np.int64)
    graph, types = graph_from_dense_quartet(coord, atype, np.array([[[1], [0]]]), None)
    plain = descriptor.call_graph(graph, types)
    assert plain.l1 is None
    features = descriptor.call_graph(graph, types, return_l1=True)
    assert features.rot_mat is None
    assert features.l1.shape == (2, 3, descriptor.get_l1_channels())
    assert np.linalg.norm(features.l1) > 1e-8
    np.testing.assert_array_equal(features.invariant, plain.invariant)
    rotation, _ = np.linalg.qr(np.random.default_rng(71).normal(size=(3, 3)))
    rotated = descriptor.call_graph(
        dataclasses.replace(graph, edge_vec=graph.edge_vec @ rotation),
        types,
        return_l1=True,
    )
    np.testing.assert_allclose(rotated.l1, rotation.T @ features.l1, atol=1e-11)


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
def test_vacuum_uses_bounded_graph(kind, charge, spin, precision) -> None:
    tol = 2e-6 if precision == "float32" else 1e-12
    model = make_model(kind, charge, spin, precision)
    expected, _, _, conditions = bounded_reference(model)
    descriptor = model.descriptor
    assert descriptor.supports_graph_vacuum()
    if kind == "dpa4c":
        assert descriptor.get_sel() == [999999]
    call_graph = descriptor.call_graph

    def checked_graph(graph, atype, **kwargs):
        np.testing.assert_array_equal(graph.n_node, [1, 1])
        np.testing.assert_array_equal(atype, [0, 1])
        assert graph.edge_index.shape == (2, 2)
        assert graph.edge_vec.shape == (2, 3)
        assert graph.edge_mask.shape == (2,)
        assert not graph.edge_mask.any()
        assert graph.edge_vec.dtype == model.fitting_net.bias_atom_e.dtype
        assert set(kwargs) == {"type_embedding", *conditions}
        for name, value in conditions.items():
            np.testing.assert_array_equal(kwargs[name], value)
        return call_graph(graph, atype, **kwargs)

    # Fail before allocation if the implementation attempts the dense route.
    # Repeat with a larger sentinel to prove that the graph is sel-independent.
    with (
        mock.patch.object(
            descriptor, "get_nnei", side_effect=AssertionError("dense capacity queried")
        ),
        mock.patch.object(
            descriptor, "call", side_effect=AssertionError("dense adapter called")
        ),
        mock.patch.object(
            descriptor, "call_graph", side_effect=checked_graph
        ) as graph_call,
    ):
        for sentinel in (999999, 1999999):
            with mock.patch.object(descriptor, "get_sel", return_value=[sentinel]):
                actual = model.vacuum_descriptor()
            assert actual.shape == (2, descriptor.get_dim_out())
            assert actual.dtype == model.fitting_net.bias_atom_e.dtype
            np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)
        assert graph_call.call_count == 2
    assert np.max(np.abs(actual)) > 1e-5
    assert not np.allclose(actual[0], actual[1])


@pytest.mark.parametrize("kind", ["dpa4", "dpa4c"])
def test_empty_and_masked_edges_preserve_conditions(kind) -> None:
    model = make_model(kind, charge=True, spin=True)
    expected, dense_graph, atype, conditions = bounded_reference(model)
    np.testing.assert_allclose(model.vacuum_descriptor(), expected, atol=1e-12)
    for nedges in (0, 1, 7):
        graph = dataclasses.replace(
            dense_graph,
            edge_index=np.tile(np.array([[1], [0]], dtype=np.int64), (1, nedges)),
            edge_vec=np.ones((nedges, 3)),
            edge_mask=np.zeros(nedges, dtype=bool),
            destination_order=None,
            destination_row_ptr=None,
            source_order=None,
            source_row_ptr=None,
        )
        actual = model.descriptor.call_graph(graph, atype, **conditions).invariant
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    # The reference is the stored condition of each type, not zero and not
    # the descriptor default, even when no real edges exist.
    for name in conditions:
        other = {**conditions, name: np.zeros_like(conditions[name])}
        if name == "charge_spin":
            # a charged, higher-multiplicity state differs from the stored one
            other[name][:, 0] = 1.0
            other[name][:, 1] = 2.0
        actual = model.descriptor.call_graph(dense_graph, atype, **other).invariant
        assert np.max(np.abs(actual - expected)) > 1e-7, name


def test_graph_descriptor_receives_its_type_embedding() -> None:
    """An opted-in descriptor receives its external type-embedding table."""
    model = make_model("dpa1")
    assert not model.descriptor.supports_graph_vacuum()
    expected, _, _, _ = bounded_reference(model)
    with (
        mock.patch.object(model.descriptor, "supports_graph_vacuum", return_value=True),
        mock.patch.object(
            model.descriptor, "call", side_effect=AssertionError("dense adapter called")
        ),
    ):
        actual = model.vacuum_descriptor()
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_dense_forward_keeps_its_own_reference_semantics() -> None:
    """DPA1's legacy padding residual must cancel on its dense path too."""
    model = make_model("dpa1")
    model.descriptor.se_atten.mean[...] = 0.3
    coord = np.zeros((2, 1, 3))
    atype = np.arange(2, dtype=np.int64).reshape(2, 1)
    nlist = np.full((2, 1, 2), -1, dtype=np.int64)
    mapping = np.zeros((2, 1), dtype=np.int64)
    assert model.descriptor.uses_graph_lower()
    assert not model.descriptor.supports_graph_vacuum()
    graph, flat_atype = graph_from_dense_quartet(coord, atype, nlist, mapping)
    graph_reference = model.descriptor.call_graph(
        graph,
        flat_atype,
        type_embedding=model.descriptor.graph_type_embedding_table(),
    ).invariant
    dense_reference = model.vacuum_descriptor()
    assert np.max(np.abs(graph_reference - dense_reference)) > 1e-7
    before = model.forward_atomic(coord, atype, nlist, mapping=mapping)["energy"]
    np.testing.assert_allclose(
        before[:, 0], model.fitting_net.bias_atom_e, rtol=1e-12, atol=1e-12
    )
    # Graph support alone must not silently change the legacy reference.
    model.fold_vacuum_reference()
    after = model.forward_atomic(coord, atype, nlist, mapping=mapping)["energy"]
    np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-12)


def test_disabled_graph_lower_keeps_dense_reference() -> None:
    """An explicit lower opt-out still selects the dense compatibility path."""
    model = make_model("dpa1")
    expected = model.vacuum_descriptor()
    model.descriptor.disable_graph_lower()
    with (
        mock.patch.object(model.descriptor, "supports_graph_vacuum", return_value=True),
        mock.patch.object(
            model.descriptor, "call", wraps=model.descriptor.call
        ) as call,
    ):
        actual = model.vacuum_descriptor()
    call.assert_called_once()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_full_neighbor_hybrid_rejects_bounded_reference() -> None:
    """A hybrid cannot slice or pad a graph-only child's unbounded selection."""
    from deepmd.dpmodel.descriptor.hybrid import (
        DescrptHybrid,
    )

    model = make_model("dpa4c")
    child = model.descriptor
    with mock.patch.object(
        child, "get_nsel", side_effect=AssertionError("dense capacity queried")
    ):
        model.descriptor = DescrptHybrid(list=[child])
        with pytest.raises(NotImplementedError, match="full neighbor list"):
            model.vacuum_descriptor()


@pytest.mark.parametrize("spin,numb_fparam", [(False, 0), (True, 0), (True, 1)])
def test_additive_reference(
    monkeypatch: pytest.MonkeyPatch, spin: bool, numb_fparam: int
) -> None:
    """The fitted, site and on-site terms each lose their own isolated value."""
    model = make_model("dpa4", spin=spin, numb_fparam=numb_fparam)
    model.fitting_net["bias_atom_e"] = np.asarray(BIAS)
    descriptor = model.descriptor

    def site_features(
        graph: NeighborGraph, atype: np.ndarray, **kwargs: object
    ) -> tuple[np.ndarray, None, np.ndarray]:
        # Constant features cancel the fitting except for its type bias.
        degree = np.bincount(graph.edge_index[1, graph.edge_mask], minlength=len(atype))
        site = (atype + 2.0) * (degree + 1)
        return np.zeros((len(atype), descriptor.get_dim_out())), None, site[:, None]

    monkeypatch.setattr(descriptor, "_run_graph", site_features)
    monkeypatch.setattr(descriptor, "has_additive_energy", lambda: True)
    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    atype = np.array([[1, 0, -1]])
    nlist = np.array([[[1], [0], [-1]]])
    graph, types = graph_from_dense_quartet(coord, atype, nlist, None)
    fparam = np.array([[0.7]]) if numb_fparam else None
    moments = None
    expected = np.array([BIAS[1][0] + 3, BIAS[0][0] + 2, 0.0])
    if spin:
        if numb_fparam:
            model.fitting_net.reinit_exclude([1])
        else:
            model.reinit_atom_exclude([1])
        monkeypatch.setattr(descriptor, "has_onsite_spin_energy", lambda: True)
        monkeypatch.setattr(
            descriptor,
            "onsite_spin_energy",
            lambda spin, atype: np.sum(spin**2, axis=-1, keepdims=True),
        )
        moments = np.array([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
        expected[0] = 0.0
        expected[1] += 3**2 - 2**2  # Oxygen's reference moment is two.

    def check() -> None:
        result = model.forward_common_atomic_graph(
            graph, types, fparam=fparam, spin=moments
        )
        np.testing.assert_allclose(
            result["energy"][:, 0], expected, rtol=1e-12, atol=1e-12
        )
        if not spin:
            with pytest.raises(NotImplementedError, match="full neighbor list"):
                model.forward_common_atomic(coord, atype, nlist)

    check()
    model.fold_vacuum_reference()
    assert not model.fitting_net.needs_vacuum_descriptor()
    check()


def test_bounded_additive_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dense descriptor's site energies retain their reference and atom mask."""
    model = make_model("dpa1")
    model.fitting_net["bias_atom_e"] = np.asarray(BIAS)
    descriptor = model.descriptor

    def site_features(
        coord: np.ndarray, atype: np.ndarray, nlist: np.ndarray, **kwargs: object
    ) -> tuple[np.ndarray, None, None, None, None, np.ndarray]:
        degree = (nlist >= 0).sum(axis=-1)
        site = (atype + 2.0) * (degree + 1)
        features = np.zeros((*atype.shape, descriptor.get_dim_out()))
        return features, None, None, None, None, site[..., None]

    monkeypatch.setattr(descriptor, "has_additive_energy", lambda: True)
    monkeypatch.setattr(descriptor, "call_with_energy", site_features)
    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    atype = np.array([[1, 0, -1]])
    nlist = np.array([[[1], [0], [-1]]])
    expected = np.array([BIAS[1][0] + 3, BIAS[0][0] + 2, 0.0])
    before = model.forward_common_atomic(coord, atype, nlist)
    model.fold_vacuum_reference()
    after = model.forward_common_atomic(coord, atype, nlist)
    for result in (before, after):
        np.testing.assert_allclose(
            result["energy"][0, :, 0], expected, rtol=1e-12, atol=1e-12
        )


def test_advertised_energy_requires_its_evaluator() -> None:
    """Optional hooks may be absent until a descriptor advertises their energy."""
    model = make_model("dpa1")
    descriptor = model.descriptor
    with (
        mock.patch.object(descriptor, "has_additive_energy", return_value=True),
        pytest.raises(NotImplementedError, match="call_with_energy"),
    ):
        model.vacuum_descriptor()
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
def test_folding_matches_appended_reference_frames(kind, charge, spin) -> None:
    """Folding must match reference nodes carried alongside a real cluster."""
    model = make_model(kind, charge, spin)
    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.2, 0.0]]])
    atype = np.array([[0, 1]], dtype=np.int64)
    nlist = np.array([[[1, -1], [0, -1]]], dtype=np.int64)
    graph, atype = graph_from_dense_quartet(coord, atype, nlist, None)
    conditions = {}
    if charge:
        conditions["charge_spin"] = np.array([[1.0, 2.0]])
    if spin:
        conditions["spin"] = np.array([[0.2, 0.4, 1.0], [0.0, 0.0, 0.0]])
    before = model.forward_atomic_graph(graph, atype, **conditions)["energy"]
    model.fold_vacuum_reference()
    assert not model.fitting_net.needs_vacuum_descriptor()
    after = model.forward_atomic_graph(graph, atype, **conditions)["energy"]
    np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", ["dpa1", "dpa2"])  # legacy descriptor
@pytest.mark.parametrize(
    "numb_fparam,numb_aparam", [(0, 0), (1, 0), (0, 1)]
)  # bias folding or conditioned reference table
def test_legacy_graph_uses_dense_vacuum_reference(
    kind, numb_fparam, numb_aparam
) -> None:
    """Graph inference and folding must subtract the same legacy reference."""
    model = make_model(kind, numb_fparam=numb_fparam, numb_aparam=numb_aparam)
    descriptor = model.descriptor
    blocks = (
        [descriptor.se_atten]
        if kind == "dpa1"
        else [descriptor.repinit, descriptor.repformers]
    )
    for block in blocks:
        block.mean[...] = 0.3
    assert descriptor.uses_graph_lower()
    assert not descriptor.supports_graph_vacuum()
    iso_coord = np.zeros((2, 1, 3))
    iso_atype = np.arange(2, dtype=np.int64).reshape(2, 1)
    iso_nlist = np.full((2, 1, 2), -1, dtype=np.int64)
    iso_graph, iso_atype = graph_from_dense_quartet(
        iso_coord, iso_atype, iso_nlist, None
    )
    graph_reference = descriptor.call_graph(
        iso_graph, iso_atype, type_embedding=descriptor.graph_type_embedding_table()
    ).invariant
    dense_reference = model.vacuum_descriptor()
    assert np.max(np.abs(graph_reference - dense_reference)) > 1e-7

    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.2, 0.0]]])
    atype = np.array([[0, 1]], dtype=np.int64)
    nlist = np.array([[[1, -1], [0, -1]]], dtype=np.int64)
    graph, atype = graph_from_dense_quartet(coord, atype, nlist, None)
    fparam = np.array([[0.7]]) if numb_fparam else None
    aparam = np.array([[0.2], [0.6]]) if numb_aparam else None
    gg = descriptor.call_graph(
        graph, atype, type_embedding=descriptor.graph_type_embedding_table()
    ).invariant
    expected = model.fitting_net.call_graph(
        gg,
        atype,
        fparam=np.repeat(fparam, 2, axis=0) if numb_fparam else None,
        aparam=aparam,
        vacuum_descriptor=dense_reference,
    )["energy"]
    with (
        mock.patch.object(
            model, "append_vacuum_frames", wraps=model.append_vacuum_frames
        ) as append,
        mock.patch.object(descriptor, "call", wraps=descriptor.call) as reference,
    ):
        before = model.forward_atomic_graph(graph, atype, fparam=fparam, aparam=aparam)[
            "energy"
        ]
    np.testing.assert_allclose(before, expected, rtol=1e-12, atol=1e-12)
    append.assert_not_called()
    reference.assert_called_once()
    model.fold_vacuum_reference()
    assert not model.fitting_net.needs_vacuum_descriptor()
    after = model.forward_atomic_graph(graph, atype, fparam=fparam, aparam=aparam)[
        "energy"
    ]
    np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-12)
