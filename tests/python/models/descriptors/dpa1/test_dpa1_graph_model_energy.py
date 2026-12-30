# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 energy with full cutoff graphs and bounded neighbor lists.

For attention-free models the two routes agree when all neighbors fit in
the selection. A binding selection distinguishes their inference semantics.
"""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.fitting import (
    EnergyFittingNet,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyModel,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
)
from deepmd.infer import (
    DeepPot,
)

from .....cases.data.graphs import (
    atomic_energy_reference,
)


def _make_model(sel: list[int]) -> EnergyModel:
    ds = DescrptDPA1(
        rcut=4.0,
        rcut_smth=0.5,
        sel=sel,
        ntypes=2,
        attn_layer=0,
        axis_neuron=2,
        neuron=[6, 12],
        seed=1,
    )
    ft = EnergyFittingNet(
        2,
        ds.get_dim_out(),
        mixed_types=ds.mixed_types(),
        seed=2,
    )
    return EnergyModel(ds, ft, type_map=["foo", "bar"])


@pytest.mark.parametrize("method", ["dense", "ase"])
@pytest.mark.parametrize("periodic", [True, False])
def test_energy_parity_non_binding_sel(method: str, periodic: bool) -> None:
    """A full graph matches explicit slots when all neighbors fit."""
    if method == "ase":
        pytest.importorskip("ase")
    rng = np.random.default_rng(0)
    nloc = 6
    coord = rng.normal(size=(1, nloc, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
    box = None
    if periodic:
        # large box so the cell is essentially non-periodic for rcut=4.0
        box = np.eye(3).reshape(1, 9) * 20.0
    # LARGE sel -> non-binding (no truncation)
    model = _make_model([200])

    dense = atomic_energy_reference(model, coord, atype, box)
    graph = model.call_common(coord, atype, box, neighbor_graph_method=method)

    # dense energy keys: ``energy_redu`` (reduced, nf x 1) and ``energy``
    # (per-atom, nf x nloc x 1). Compare matching keys.
    np.testing.assert_allclose(
        graph["energy_redu"], dense["energy_redu"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(graph["energy"], dense["energy"], rtol=1e-12, atol=1e-12)
    # mask must match the dense all-ones (nf, nloc) int mask
    np.testing.assert_array_equal(graph["mask"], dense["mask"])


@pytest.mark.parametrize("method", ["dense", "ase"])
def test_energy_parity_multiframe_periodic(method: str) -> None:
    """Periodic images and reductions stay within their own frame."""
    if method == "ase":
        pytest.importorskip("ase")
    rng = np.random.default_rng(3)
    nf, nloc = 2, 6
    # distinct coordinates per frame (not a broadcast of one frame)
    coord = rng.normal(size=(nf, nloc, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]] * nf, dtype=np.int64)
    # large box so the cell is essentially non-periodic for rcut=4.0
    box = np.tile(np.eye(3).reshape(1, 9) * 20.0, (nf, 1))
    # LARGE sel -> non-binding (no truncation)
    model = _make_model([200])

    dense = atomic_energy_reference(model, coord, atype, box)
    graph = model.call_common(coord, atype, box, neighbor_graph_method=method)

    np.testing.assert_allclose(
        graph["energy_redu"], dense["energy_redu"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(graph["energy"], dense["energy"], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(graph["mask"], dense["mask"])
    # the two frames must produce DIFFERENT energies (genuine nf>1 test, not a
    # broadcast of one frame); they differ here by ~1e-5.
    assert not np.array_equal(dense["energy_redu"][0], dense["energy_redu"][1])


def test_virtual_atom_masked() -> None:
    """Padding with type -1 contributes neither energy nor a valid mask."""
    method = "dense"
    rng = np.random.default_rng(7)
    nloc = 6
    coord = rng.normal(size=(1, nloc, 3)) * 1.5
    # one local virtual atom (atype == -1); the rest are real
    atype = np.array([[0, 1, -1, 1, 0, 1]], dtype=np.int64)
    box = None
    # LARGE sel -> non-binding (no truncation) so dense == graph on real atoms
    model = _make_model([200])

    dense = atomic_energy_reference(model, coord, atype, box)
    graph = model.call_common(coord, atype, box, neighbor_graph_method=method)

    # graph energy (reduced + per-atom) must match the dense path exactly
    np.testing.assert_allclose(
        graph["energy_redu"], dense["energy_redu"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(graph["energy"], dense["energy"], rtol=1e-12, atol=1e-12)
    # the virtual atom (index 2) contributes ZERO per-atom energy
    np.testing.assert_allclose(graph["energy"][0, 2], 0.0, rtol=0, atol=0)
    # mask must be 0 at the virtual atom and match the dense int mask
    assert int(graph["mask"][0, 2]) == 0
    np.testing.assert_array_equal(graph["mask"], dense["mask"])
    expected_mask = np.array([[1, 1, 0, 1, 1, 1]], dtype=np.int32)
    np.testing.assert_array_equal(graph["mask"], expected_mask)


def test_binding_sel_preserves_neighbor_selection(tmp_path: Path) -> None:
    """A portable graph model keeps every neighbor even when sel is binding."""
    rng = np.random.default_rng(1)
    nloc = 14
    # a dense cluster: many atoms well within rcut=4.0 of each other
    coord = rng.normal(size=(1, nloc, 3)) * 0.8
    atype = np.array([[0, 1] * 7], dtype=np.int64)
    box = None
    # Only four neighbors per atom fit into the selected slots.
    model = _make_model([4])

    bounded = atomic_energy_reference(model, coord, atype, box)
    full = model.call_common(coord, atype, box, neighbor_graph_method="dense")
    assert not np.allclose(full["energy_redu"], bounded["energy_redu"])

    for kind, selected, expected in (
        (None, None, bounded),
        ("nlist", None, bounded),
        ("graph", None, full),
        ("graph", True, bounded),
        ("graph", False, full),
    ):
        path = str(tmp_path / f"{kind}-{selected}.dp")
        record: dict = {"model": model.serialize()}
        if kind is not None:
            record["lower_input_kind"] = kind
        if selected is not None:
            record["bounded_neighbors"] = selected
        save_dp_model(path, record)
        energy, _, _, atomic_energy, _ = DeepPot(path).eval(
            coord, box, atype[0], atomic=True
        )
        np.testing.assert_allclose(energy, expected["energy_redu"])
        np.testing.assert_allclose(atomic_energy, expected["energy"])


def test_neighbor_list_conflicts_with_graph_method() -> None:
    """An external provider and an explicit full search are mutually exclusive."""
    from deepmd.dpmodel.neighbor.default import (
        DefaultNeighborList,
    )

    rng = np.random.default_rng(2)
    nloc = 6
    coord = rng.normal(size=(1, nloc, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
    model = _make_model([200])

    with pytest.raises(ValueError, match="cannot be combined"):
        model.call_common(
            coord,
            atype,
            None,
            neighbor_list=DefaultNeighborList(),
            neighbor_graph_method="dense",
        )


def test_external_neighbor_list_matches_atomic_reference() -> None:
    """The default provider reproduces the explicit atomic neighbor slots."""
    from deepmd.dpmodel.neighbor.default import (
        DefaultNeighborList,
    )

    rng = np.random.default_rng(3)
    nloc = 6
    coord = rng.normal(size=(1, nloc, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
    box = np.eye(3).reshape(1, 9) * 20.0
    model = _make_model([200])

    reference = atomic_energy_reference(model, coord, atype, box)
    with_nlist = model.call_common(
        coord, atype, box, neighbor_list=DefaultNeighborList()
    )
    np.testing.assert_allclose(
        with_nlist["energy_redu"], reference["energy_redu"], rtol=1e-12, atol=1e-12
    )


def test_graph_lower_invariant_to_charge_spin() -> None:
    """DPA1 has no charge or spin embedding and ignores both conditions."""
    from deepmd.dpmodel.neighbor.graph import (
        build_neighbor_graph,
    )

    rng = np.random.default_rng(4)
    nloc = 6
    coord = rng.normal(size=(1, nloc, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
    box = np.eye(3).reshape(1, 9) * 20.0
    model = _make_model([200])
    assert model.get_descriptor().get_dim_chg_spin() == 0  # dpa1: no chg/spin

    ng = build_neighbor_graph(coord, atype, box, model.get_rcut())
    atype_flat = atype.reshape(-1)
    base = model.call_lower_graph(
        atype_flat, ng.n_node, ng.edge_index, ng.edge_vec, ng.edge_mask
    )
    # arbitrary non-None charge/spin -> must NOT change the dpa1 graph output
    cs = np.array([[1.0, 2.0]], dtype=coord.dtype)
    with_cs = model.call_lower_graph(
        atype_flat,
        ng.n_node,
        ng.edge_index,
        ng.edge_vec,
        ng.edge_mask,
        charge_spin=cs,
    )
    assert set(base) == set(with_cs)
    for k, v in base.items():
        if v is None:
            assert with_cs[k] is None
        else:
            np.testing.assert_array_equal(with_cs[k], v)


def test_graph_type_embedding_table_matches_type_embedding() -> None:
    # The seam hook must return exactly the descriptor's full tebd table.
    dd = _make_model([200]).get_descriptor()
    np.testing.assert_array_equal(
        np.asarray(dd.graph_type_embedding_table()),
        np.asarray(dd.type_embedding.call()),
    )
