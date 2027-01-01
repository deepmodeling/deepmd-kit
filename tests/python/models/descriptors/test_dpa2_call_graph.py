# SPDX-License-Identifier: LGPL-3.0-or-later
"""Repformer and DPA2 descriptor parity on periodic systems.

The graph addresses local owners directly. The dense path maps ghost
atoms to their local owners at each message-passing layer.
"""

import copy
import dataclasses
from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa2 import (
    DescrptDPA2,
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.repformers import (
    DescrptBlockRepformers,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyModel,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    NeighborSelection,
    build_bounded_graph,
    build_neighbor_graph,
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    mixed_slots,
)
from deepmd.dpmodel.neighbor.nlist import (
    build_multiple_neighbor_list,
    extend_input_and_build_neighbor_list,
)

from ....cases.data.graphs import (
    atomic_energy_reference,
)


def _make_block(
    cls: type = DescrptBlockRepformers, **kwargs: Any
) -> DescrptBlockRepformers:
    cfg = {
        "rcut": 4.0,
        "rcut_smth": 0.5,
        "sel": 24,
        "ntypes": 2,
        "nlayers": 2,
        "g1_dim": 6,
        "g2_dim": 4,
        "axis_neuron": 2,
        "attn1_hidden": 4,
        "attn1_nhead": 2,
        "attn2_hidden": 4,
        "attn2_nhead": 2,
        "precision": "float64",
        "seed": 42,
    }
    cfg.update(kwargs)
    return cls(**cfg)


def _system(
    seed: int = 0, *, nloc: int, box_size: float, nf: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Small 2-type periodic system."""
    rng = np.random.default_rng(seed)
    coord = rng.random((nf, nloc, 3)) * box_size
    atype = rng.integers(0, 2, size=(nf, nloc)).astype(np.int64)
    box = np.tile((np.eye(3) * box_size).reshape(1, 9), (nf, 1))
    return coord, atype, box


def _dense_quartet(
    block: DescrptBlockRepformers | DescrptDPA2,
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return extend_input_and_build_neighbor_list(
        coord,
        atype,
        block.get_rcut(),
        block.get_sel(),
        mixed_types=block.mixed_types(),
        box=box,
    )


def _ranked_from_quartet(
    ext_coord: np.ndarray,
    ext_atype: np.ndarray,
    nlist: np.ndarray,
    mapping: np.ndarray | None,
) -> tuple[NeighborGraph, np.ndarray]:
    graph, types = graph_from_dense_quartet(ext_coord, ext_atype, nlist, mapping)
    nf, nloc, nnei = nlist.shape
    centers = ext_coord.reshape(nf, -1, 3)[:, :nloc, :].reshape(nf * nloc, 3)
    ranked = dataclasses.replace(
        graph,
        selection=NeighborSelection(nnei, centers, None, preserve_holes=True),
        destination_sorted=True,
    )
    return ranked, types


def _block_inputs(
    block: DescrptBlockRepformers, seed: int
) -> tuple[tuple[np.ndarray, ...], NeighborGraph, np.ndarray, np.ndarray]:
    quartet = _dense_quartet(block, *_system(seed, nloc=6, box_size=8.0))
    ext_coord, ext_atype, mapping, nlist = quartet
    graph, types = _ranked_from_quartet(ext_coord, ext_atype, nlist, mapping)
    g1 = np.random.default_rng(seed + 1).normal(size=(types.size, block.g1_dim))
    return quartet, graph, types, g1


def _assert_block_parity(block: DescrptBlockRepformers) -> None:
    quartet, graph, types, g1 = _block_inputs(block, seed=7)
    ext_coord, ext_atype, mapping, nlist = quartet
    nf, nloc, _ = nlist.shape
    # Each message-passing layer gathers current owner features for each image.
    extended = np.zeros((*ext_atype.shape, block.g1_dim))
    extended[:, :nloc] = g1.reshape(nf, nloc, -1)
    dense = block.call(
        nlist, ext_coord, ext_atype, atype_embd_ext=extended, mapping=mapping
    )
    slots = mixed_slots(graph, types.size)
    actual = block.call_graph(graph, types, g1, slots=slots)
    # Dense and ranked graph paths agree on node outputs and occupied edges.
    occupied = (nlist != -1) & block.emask(nlist, ext_atype).astype(bool)
    for index, (result, reference) in enumerate(zip(actual, dense, strict=True)):
        if index in (1, 2, 4):
            reference = reference[occupied]
        else:
            result = result.reshape(reference.shape)
        np.testing.assert_allclose(
            result, reference, rtol=1e-12, atol=1e-12, equal_nan=False
        )
    np.testing.assert_array_equal(dense[-1][~occupied], 0.0)


class TestRepformersBlockCallGraphParity:
    @pytest.mark.parametrize(
        "smooth,use_sqrt_nnei,direct_dist",
        [
            (True, True, True),
            (True, False, False),
            (False, True, False),
            (False, False, True),
        ],
    )
    def test_block_graph_equals_dense(self, smooth, use_sqrt_nnei, direct_dist):
        block = _make_block(
            smooth=smooth, use_sqrt_nnei=use_sqrt_nnei, direct_dist=direct_dist
        )
        _assert_block_parity(block)

    def test_padded_centers_have_no_element_statistics(self) -> None:
        """A padding sentinel never selects a real element by negative index."""
        block = _make_block(sel=2)
        block.mean[1, :, :] = 0.5
        coord = np.zeros((1, 2, 3))
        nlist = np.full((1, 2, 2), -1, dtype=np.int64)
        graph, types = _ranked_from_quartet(
            coord, np.array([[-1, -3]]), nlist, np.array([[0, 1]])
        )
        g1 = np.ones((2, block.g1_dim))
        slots = mixed_slots(graph, types.size)
        actual = block.call_graph(graph, types, g1, slots=slots)
        expected = block.call_graph(graph, np.zeros_like(types), g1, slots=slots)
        for result, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(result, reference)

    def test_block_graph_equals_dense_exclude_types(self):
        block = _make_block(exclude_types=[[0, 1]])
        _assert_block_parity(block)

    def test_h2_update_requires_edge_pairs(self) -> None:
        """The vector update consumes edge pairs even without scalar attention."""
        _assert_block_parity(_make_block(update_g2_has_attn=False, update_h2=True))

    def test_graph_requires_backend_for_exchange(self) -> None:
        block = _make_block()
        coord, atype, box = _system(nloc=6, box_size=8.0)
        graph = build_neighbor_graph(coord, atype, box, block.get_rcut())
        g1 = np.zeros((atype.size, block.g1_dim))
        with pytest.raises(NotImplementedError, match="halo exchange"):
            block.call_graph(graph, atype.reshape(-1), g1, comm_dict={})
        local = _make_block(
            nlayers=1,
            update_g1_has_conv=False,
            update_g1_has_attn=False,
            update_g1_has_drrd=False,
        )
        assert not local.has_message_passing_across_ranks()
        local.call_graph(graph, atype.reshape(-1), g1, comm_dict={})


class TestRepformersBlockCallGraphTorch:
    @pytest.mark.parametrize("direct_dist", [False, True])
    def test_tensor_features_and_derivatives(self, direct_dist: bool) -> None:
        import torch

        from deepmd.execution.descriptors.dpa2 import (
            DescrptBlockRepformers as TorchBlock,
        )

        block = _make_block(direct_dist=direct_dist)
        quartet, graph, atype_local, g1_input = _block_inputs(block, seed=11)
        nnei = quartet[-1].shape[-1]
        slots = mixed_slots(graph, atype_local.size)
        ref = block.call_graph(graph, atype_local, g1_input, slots=slots)

        assert graph.selection is not None
        t_graph = type(graph)(
            n_node=torch.from_numpy(np.asarray(graph.n_node)),
            edge_index=torch.from_numpy(np.asarray(graph.edge_index)),
            edge_vec=torch.from_numpy(np.asarray(graph.edge_vec)),
            edge_mask=torch.from_numpy(np.asarray(graph.edge_mask)),
            selection=NeighborSelection(
                nnei,
                torch.from_numpy(np.asarray(graph.selection.centers)),
                None,
                preserve_holes=True,
            ),
            destination_sorted=True,
        )
        tensor_block = _make_block(TorchBlock, direct_dist=direct_dist).cpu()
        t_graph.edge_vec.requires_grad_()
        t_slots = mixed_slots(t_graph, atype_local.size)
        got = tensor_block.call_graph(
            t_graph,
            torch.from_numpy(np.asarray(atype_local)),
            torch.from_numpy(g1_input),
            slots=t_slots,
        )
        for r, g in zip(ref, got, strict=True):
            torch.testing.assert_close(g, torch.from_numpy(r), rtol=1e-12, atol=1e-12)
        (gradient,) = torch.autograd.grad(got[0].sum(), t_graph.edge_vec)
        assert torch.isfinite(gradient).all() and gradient.count_nonzero()


class TestRepformersBlockSlotIndependence:
    def test_mean_stddev_slot_independent(self):
        """The first slot represents all slots because each type shares its statistics."""
        block = _make_block(set_davg_zero=False)
        coord, atype, box = _system(3, nloc=8, box_size=8.0)
        sample = {"coord": coord, "atype": atype, "box": box}
        block.compute_input_stats([sample])

        mean = np.asarray(block.mean)
        stddev = np.asarray(block.stddev)
        assert mean.shape == (block.ntypes, block.nnei, 4)
        assert stddev.shape == (block.ntypes, block.nnei, 4)
        radial = mean[:, 0, 0]
        assert np.all(radial > 0) and not np.isclose(*radial)
        for i in range(block.nnei):
            np.testing.assert_array_equal(mean[:, i, :], mean[:, 0, :])
            np.testing.assert_array_equal(stddev[:, i, :], stddev[:, 0, :])


def _make_dpa2(
    *,
    repinit_nsel: int = 32,
    repformer_nsel: int = 12,
    use_three_body: bool = False,
    g1_attn: bool = True,
    g2_attn: bool = True,
    g1_dim: int = 6,
) -> DescrptDPA2:
    repinit_kwargs = {
        "rcut": 4.0,
        "rcut_smth": 0.5,
        "nsel": repinit_nsel,
        "neuron": [6, 12],
        "axis_neuron": 2,
        "tebd_dim": 4,
        "use_three_body": use_three_body,
    }
    if use_three_body:
        # Neighborhood capacity is nondecreasing with the cutoff.
        repinit_kwargs.update(
            three_body_rcut=1.0,
            three_body_rcut_smth=0.3,
            three_body_sel=5,
            three_body_neuron=[2, 4],
        )
    repinit = RepinitArgs(**repinit_kwargs)
    repformer = RepformerArgs(
        rcut=2.0,
        rcut_smth=0.5,
        nsel=repformer_nsel,
        nlayers=2,
        g1_dim=g1_dim,
        g2_dim=4,
        axis_neuron=2,
        update_g1_has_attn=g1_attn,
        update_g2_has_attn=g2_attn,
        attn1_hidden=4,
        attn1_nhead=2,
        attn2_hidden=4,
        attn2_nhead=2,
    )
    return DescrptDPA2(
        ntypes=2, repinit=repinit, repformer=repformer, precision="float64", seed=42
    )


class TestDPA2NeighborhoodSelection:
    def test_select_ranked_neighbors(self) -> None:
        descr = _make_dpa2()
        assert descr.uses_full_neighbors() is True
        descr.select_ranked_neighbors()
        assert descr.uses_full_neighbors() is False
        assert not DescrptDPA2.deserialize(descr.serialize()).uses_full_neighbors()


class TestDPA2RankedGraph:
    @pytest.mark.parametrize(
        "repformer_nsel,box_size,nloc,seed",
        [(12, 6.0, 8, 21), (3, 3.0, 12, 22)],
    )
    def test_block_prefix(
        self, repformer_nsel: int, box_size: float, nloc: int, seed: int
    ) -> None:
        """The ranked graph takes the same prefix as the Repformer sublist."""
        descr = _make_dpa2(
            repinit_nsel=200 if repformer_nsel == 3 else 32,
            repformer_nsel=repformer_nsel,
        )
        coord, atype, box = _system(seed=seed, nloc=nloc, box_size=box_size)
        ext_coord, ext_atype, mapping, nlist = _dense_quartet(descr, coord, atype, box)
        nnei = nlist.shape[-1]
        rc = descr.repformers.get_rcut()
        ns = descr.repformers.get_nsel()
        full_sub = build_multiple_neighbor_list(ext_coord, nlist, [(rc, nnei)])[
            rc, nnei
        ]
        real_counts = (full_sub >= 0).sum(axis=-1)
        binds = bool(np.any(real_counts > ns))
        assert binds == (repformer_nsel == 3)

        dense = descr.call(ext_coord, ext_atype, nlist, mapping=mapping)
        graph, local_types = _ranked_from_quartet(ext_coord, ext_atype, nlist, mapping)
        features = descr.call_graph(graph, local_types)
        expected_occupied = full_sub[:, :, :ns] >= 0
        np.testing.assert_array_equal(dense[4] > 0, expected_occupied)

        for actual, expected in zip(
            (features.invariant, features.rot_mat), dense[:2], strict=True
        ):
            assert np.all(np.isfinite(actual))
            np.testing.assert_allclose(
                actual.reshape(expected.shape), expected, rtol=1e-12, atol=1e-12
            )

    def test_nonzero_mean_padding(self) -> None:
        """Ranked graphs retain normalized vacant rows, while full graphs omit them."""
        descr = _make_dpa2()
        assert descr.repinit.exclude_types == []
        coord, atype, box = _system(seed=41, nloc=8, box_size=6.0)
        ext_coord, ext_atype, mapping, nlist = _dense_quartet(descr, coord, atype, box)
        assert (nlist == -1).any()
        ranked_graph, local_types = _ranked_from_quartet(
            ext_coord, ext_atype, nlist, mapping
        )
        full_graph = build_neighbor_graph(
            coord, atype, box, descr.get_rcut(), with_csr=True
        )
        for mean in (0.0, 0.3):
            descr.repinit.mean.fill(mean)
            dense = descr.call(ext_coord, ext_atype, nlist, mapping=mapping)
            ranked = descr.call_graph(ranked_graph, local_types)
            full = descr.call_graph(full_graph, atype.ravel())
            for features in (ranked, full):
                assert np.all(np.isfinite(features.invariant))
                assert np.all(np.isfinite(features.rot_mat))
            np.testing.assert_allclose(
                ranked.invariant.reshape(dense[0].shape),
                dense[0],
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                ranked.rot_mat.reshape(dense[1].shape),
                dense[1],
                rtol=1e-12,
                atol=1e-12,
            )
            full_inv = full.invariant.reshape(dense[0].shape)
            if mean:
                assert np.max(np.abs(full_inv - dense[0])) > 1e-6
            else:
                np.testing.assert_allclose(full_inv, dense[0], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(
                    full.rot_mat.reshape(dense[1].shape),
                    dense[1],
                    rtol=1e-12,
                    atol=1e-12,
                )


@pytest.mark.parametrize("cutoff,width", [(5.0, 2), (3.0, 3)])
def test_three_body_outer_neighborhood(cutoff: float, width: int) -> None:
    """The three-body block can require a longer radius or a wider row."""
    descr = DescrptDPA2(
        2,
        repinit=RepinitArgs(
            rcut=3.0,
            rcut_smth=0.5,
            nsel=[1, 1],
            neuron=[4, 8],
            axis_neuron=2,
            use_three_body=True,
            three_body_rcut=cutoff,
            three_body_sel=width,
        ),
        repformer=RepformerArgs(rcut=2.0, rcut_smth=0.5, nsel=1, g1_dim=8, g2_dim=4),
        seed=42,
    )
    coord = np.zeros((1, 4, 3))
    coord[0, :, 0] = [0.0, 1.0, 2.25, 4.125]
    atype = np.array([[0, 1, 0, 1]])
    # Atom 3 has a second neighbor beyond 3 Å. Atom 2 has three within 3 Å.
    nlist = np.array([[[1, 2, 3], [0, 2, 3], [1, 3, 0], [2, 1, 0]]])
    expected = descr.call(coord, atype, nlist, mapping=np.arange(4)[None, :])[0]
    graph = build_bounded_graph(
        coord, atype, None, descr.get_rcut(), descr.get_nsel(), edge_dtype=coord.dtype
    )
    actual = descr.call_graph(graph, atype.ravel()).invariant
    np.testing.assert_allclose(actual, expected[0], rtol=1e-12, atol=1e-12)
    assert descr.get_sel() == ([1, 1] if width == 2 else [3])


@pytest.mark.parametrize("three_body,g1_dim", [(False, 6), (True, 24), (True, 28)])
def test_dense_roundtrip(three_body: bool, g1_dim: int) -> None:
    """RepInit contributes 24 channels and the optional three-body block adds 4."""
    descr = _make_dpa2(use_three_body=three_body, g1_dim=g1_dim)
    assert descr.uses_full_neighbors() is not three_body
    coord, atype, box = _system(seed=42 if three_body else 41, nloc=8, box_size=6.0)
    if three_body:
        coord[0, 1:3] = coord[0, 0] + [[0.5, 0.0, 0.0], [0.0, 0.6, 0.0]]
    ext_coord, ext_atype, mapping, nlist = _dense_quartet(descr, coord, atype, box)
    expected = descr.call(ext_coord, ext_atype, nlist, mapping=mapping)
    restored = DescrptDPA2.deserialize(copy.deepcopy(descr.serialize()))
    assert restored.uses_full_neighbors() is not three_body
    actual = restored.call(ext_coord, ext_atype, nlist, mapping=mapping)
    nf, nloc = atype.shape
    width = descr.repformers.get_nsel()
    shapes = (
        (nf, nloc, descr.get_dim_out()),
        (nf, nloc, descr.get_dim_emb(), 3),
        (nf, nloc, width, descr.repformers.g2_dim),
        (nf, nloc, width, 3),
        (nf, nloc, width),
    )
    for result, reference, shape in zip(actual, expected, shapes, strict=True):
        assert result.shape == shape
        np.testing.assert_array_equal(result, reference)


def _make_energy_model(*, attention: bool = False) -> EnergyModel:
    ds = _make_dpa2(g1_attn=attention, g2_attn=attention)
    ft = InvarFitting(
        "energy",
        ds.get_ntypes(),
        ds.get_dim_out(),
        1,
        mixed_types=ds.mixed_types(),
        seed=43,
    )
    return EnergyModel(ds, ft, type_map=["foo", "bar"])


class TestDPA2ModelEnergyCarryAll:
    """Compare full graph energies against the independent atomic slot equations."""

    @pytest.mark.parametrize(
        ("periodic", "attention"), [(False, False), (True, False), (False, True)]
    )
    def test_energy_parity_non_binding_sel(
        self, periodic: bool, attention: bool
    ) -> None:
        rng = np.random.default_rng(53 if attention else 51)
        nloc = 8
        coord = rng.normal(size=(1, nloc, 3)) * 1.5
        atype = np.array([[0, 1, 0, 1, 0, 1, 0, 1]], dtype=np.int64)
        box = None
        if periodic:
            box = np.eye(3).reshape(1, 9) * 12.0
            coord[0, 0] = [0.3, 5.0, 5.0]
            coord[0, 1] = [11.2, 5.0, 5.0]
        model = _make_energy_model(attention=attention)

        dense = atomic_energy_reference(model, coord, atype, box)
        graph = model.call_common(coord, atype, box, neighbor_graph_method="dense")

        np.testing.assert_allclose(
            graph["energy_redu"], dense["energy_redu"], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            graph["energy"], dense["energy"], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_array_equal(graph["mask"], dense["mask"])
        if periodic:
            opened = atomic_energy_reference(model, coord, atype, None)
            assert graph["energy"][0, 0] != opened["energy"][0, 0]

    def test_energy_smooth_at_model_cutoff(self) -> None:
        """Removing an edge at the outer RepInit cutoff leaves the energy continuous."""
        model = _make_energy_model(attention=True)
        atype = np.array([[0, 1, 1]], dtype=np.int64)
        rcut = model.get_rcut()

        def energy(r: float) -> float:
            coord = np.array(
                [[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, r, 0.0]]],
                dtype=np.float64,
            )
            ret = model.call_common(coord, atype, None, neighbor_graph_method="dense")
            return float(np.sum(ret["energy_redu"]))

        eps = 1e-8
        jump = abs(energy(rcut + eps) - energy(rcut - eps))
        assert jump < 1e-13, f"graph-route energy jump {jump:.3e} at rcut"


def test_owned_mask_energy_reduction() -> None:
    """Only owned atoms contribute to the frame energy. Ghost rows remain zero."""
    model = _make_energy_model()
    coord = np.random.default_rng(3).normal(size=(1, 5, 3)) * 1.5
    atype = np.array([[0, 1, 0, 1, 0]])
    graph = build_neighbor_graph(coord, atype, None, model.get_rcut())
    inputs = (
        atype.ravel(),
        graph.n_node,
        graph.edge_index,
        graph.edge_vec,
        graph.edge_mask,
    )
    full = model.call_lower_graph(*inputs)
    explicit = model.call_lower_graph(*inputs, n_local=graph.n_node)
    for key in ("energy", "energy_redu"):
        np.testing.assert_array_equal(explicit[key], full[key])

    masked = model.call_lower_graph(*inputs, n_local=np.array([3]))
    atom_energy = full["energy"].reshape(-1)
    assert atom_energy.size == 5
    assert np.any(atom_energy[3:] != 0)
    expected = atom_energy.copy()
    expected[3:] = 0
    np.testing.assert_allclose(
        masked["energy"].reshape(-1), expected, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(masked["energy"].reshape(-1)[3:], 0)
    np.testing.assert_allclose(
        masked["energy_redu"], expected.sum(), rtol=1e-12, atol=1e-12
    )
    difference = full["energy_redu"] - masked["energy_redu"]
    np.testing.assert_allclose(
        difference, atom_energy[3:].sum(), rtol=1e-12, atol=1e-12
    )


class TestGraphAttentionCutoffContinuityBindingSel:
    """Full-neighborhood attention remains continuous above the nominal capacity.

    One atom stays at unit distance while a second crosses the Repformer
    cutoff at two. Just inside, both keys count toward a single slot.
    The departing key's fractional occupancy and its contribution to the
    softmax denominator both approach zero.
    """

    @pytest.mark.parametrize(
        ("g1_attn", "g2_attn"),
        [(True, False), (False, True)],
        ids=["g1_local_atten", "g2_atten2map"],
    )
    def test_descriptor_continuous_at_repformer_cutoff(
        self, g1_attn: bool, g2_attn: bool
    ) -> None:
        descriptor = _make_dpa2(
            repinit_nsel=20, repformer_nsel=1, g1_attn=g1_attn, g2_attn=g2_attn
        )
        table = descriptor.type_embedding.call()
        atype = np.array([[0, 1, 1]])

        def features(distance: float) -> np.ndarray:
            coord = np.zeros((1, 3, 3))
            coord[0, 1:, 0] = [1.0, distance]
            graph = build_neighbor_graph(coord, atype, None, descriptor.get_rcut())
            return descriptor.call_graph(
                graph, atype.ravel(), type_embedding=table
            ).invariant

        def delta(eps: float) -> float:
            return float(np.max(np.abs(features(2.0 - eps) - features(2.0 + eps))))

        tiny = delta(1e-12)
        assert tiny < 1e-11
        assert tiny < max(delta(1e-8), 1e-13)
