# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph trace samples keep independent dynamic axes and model-specific geometry."""

from dataclasses import (
    replace,
)

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.sites import (
    pack_molecules,
)
from deepmd.execution.binding.samples import (
    build_graph_sample,
    sample_geometry,
)
from deepmd.execution.geometry.batch import (
    BatchGraph,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
)
from deepmd.execution.geometry.layout import (
    CanonicalInputs,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.dtypes import (
    interface_dtype,
)


def _full_model(ntypes: int) -> torch.nn.Module:
    model = build(
        {
            "type": "dpa4",
            "type_map": [f"T{i}" for i in range(ntypes)],
            "descriptor": {
                "rcut": 4.0,
                # A full neighborhood must retain multiple neighbors of one center.
                "sel": 1,
                "channels": 8,
                "n_radial": 8,
                "n_blocks": 1,
                "add_chg_spin_ebd": True,
                "seed": 42,
            },
            "fitting_net": {
                "neuron": [16],
                "numb_fparam": 5,
                "numb_aparam": 7,
                "seed": 42,
            },
        }
    )
    return model.cpu().eval()


@pytest.mark.parametrize(
    ("nloc", "ntypes", "dtype", "canonicalize"),
    [(4, 1, torch.float32, False), (7, 118, torch.float64, True)],
)
def test_graph_sample_covers_sparse_topology_and_high_types(
    nloc: int, ntypes: int, dtype: torch.dtype, canonicalize: bool
) -> None:
    model = _full_model(ntypes)
    sample = build_graph_sample(
        model,
        nloc=nloc,
        dtype=dtype,
        device=torch.device("cpu"),
        canonicalize=canonicalize,
    )
    inputs = sample.inputs
    assert inputs.graph.edge_vec.dtype == dtype
    nframes = inputs.graph.n_node.shape[0]
    assert nframes > 1
    assert nframes not in (5, 7)
    assert sample.nloc >= nloc
    nloc = sample.nloc
    assert inputs.atype.shape == (nframes * nloc,)
    assert (inputs.atype[::nloc] == ntypes - 1).all()
    assert (inputs.atype < ntypes - 1).any() == (ntypes > 1)
    assert inputs.graph.n_node.tolist() == [nloc] * nframes
    torch.testing.assert_close(inputs.graph.n_local, inputs.graph.n_node)
    assert inputs.graph.n_local.data_ptr() != inputs.graph.n_node.data_ptr()
    assert inputs.fparam.shape == (nframes, 5)
    assert inputs.aparam.shape == (nframes * nloc, 7)
    assert inputs.charge_spin.shape == (nframes, 2)
    # The system has no pairs across periodic images. Count its directed
    # neighbors independently of the graph builder and its padding policy.
    xyz = sample.coord.reshape(nframes, nloc, 3)
    distance = torch.cdist(xyz, xyz)
    real = (distance <= model.get_rcut()).sum() - nframes * nloc
    assert inputs.graph.edge_mask.sum() == real
    assert (~inputs.graph.edge_mask).sum() >= 2
    if canonicalize:
        assert inputs.graph.edge_mask.numel() >= 1.25 * real
    assert not inputs.graph.edge_vec[~inputs.graph.edge_mask].any()
    real_edges = inputs.graph.edge_index[:, inputs.graph.edge_mask]
    # An owned center in each frame has no incoming or outgoing real edge.
    assert not (real_edges % nloc == 1).any()
    assert 1 < inputs.graph.n_local.min()
    # The highest-type node has two guaranteed neighbors and occurs at
    # both ends of directed edges.
    assert (real_edges[0] == 0).sum() >= 2
    assert (real_edges[1] == 0).sum() >= 2
    assert torch.isfinite(inputs.graph.edge_vec).all()
    for tensor in (
        inputs.graph.destination_order,
        inputs.graph.destination_row_ptr,
        inputs.graph.source_order,
        inputs.graph.source_row_ptr,
    ):
        assert (tensor is not None) == canonicalize


def test_compact_sample_requires_destination_order() -> None:
    """The compact signature carries no destination permutation."""
    graph = NeighborGraph(
        n_node=torch.tensor([2]),
        n_local=torch.tensor([2]),
        edge_index=torch.tensor([[0, 1, 0], [1, 0, 0]]),
        edge_vec=torch.tensor([[1.0, 0, 0], [-1.0, 0, 0], [0, 0, 0]]),
        edge_mask=torch.tensor([True, True, False]),
    )
    types = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="destination-major"):
        CanonicalInputs.from_graph(attach_edge_csr(graph, 2), atype=types)
    ordered = attach_edge_csr(graph, 2, canonicalize=True)
    sample = CanonicalInputs.from_graph(ordered, atype=types)
    assert sample.source.dtype == torch.uint32
    assert sample.graph().source is sample.source
    total = torch.tensor([7])
    for dtype in (torch.uint32, torch.int64):
        index = sample.source.to(dtype)
        packed = index.view(torch.uint8).reshape(-1, index.element_size())
        for source in (index, packed):
            graph_input = replace(sample.graph(), source=source, n_global=total)
            bound = CanonicalInputs.from_graph(graph_input, atype=types)
            assert bound.source is source
            slots = bound.tensor_args()
            assert slots[-1] is total
            torch.testing.assert_close(slots[3], packed)
            assert slots[3].data_ptr() == source.data_ptr()
            local = CanonicalInputs.from_graph(graph_input, atype=types, n_global=None)
            assert local.n_global is None
    torch.testing.assert_close(sample.edge_vec, graph.edge_vec[[1, 0, 2]])
    torch.testing.assert_close(sample.destination_row_ptr, torch.tensor([0, 1, 2]))


def test_graph_sample_uses_the_exchanged_frame_and_edge_precision() -> None:
    """A partitioned sample sizes its padded edges from one frame only."""
    model = _full_model(2)
    sample = build_graph_sample(
        model,
        device=torch.device("cpu"),
        dtype=torch.float64,
        edge_dtype=torch.float32,
        single_frame=True,
    )
    inputs = sample.inputs
    assert inputs.graph.n_node.tolist() == [sample.nloc]
    assert inputs.graph.n_local.tolist() == [sample.nloc - 2]
    assert inputs.graph.edge_vec.dtype == torch.float32
    assert inputs.fparam.dtype == torch.float64
    real = int(inputs.graph.edge_mask.sum())
    assert (
        inputs.graph.destination_row_ptr[-1] == inputs.graph.source_row_ptr[-1] == real
    )
    assert 1.25 * real <= inputs.graph.edge_mask.numel() < 2 * real


@pytest.mark.parametrize(
    ("deploy", "exchange"), [(False, False), (True, False), (True, True)]
)
def test_ranked_site_sample(deploy: bool, exchange: bool) -> None:
    """A site graph ranks both sites but exchanges and conditions physical atoms."""
    model = build(
        {
            "type_map": ["Fe"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [1],
                "rcut": 4.0,
                "rcut_smth": 0.5,
                "neuron": [3, 6],
                "axis_neuron": 2,
                "precision": "float32",
            },
            "fitting_net": {"neuron": [8, 8], "numb_aparam": 2},
            "spin": {"use_spin": [True], "virtual_scale": [0.01]},
        }
    ).cpu()
    kwargs = {
        "dtype": interface_dtype(torch),
        "device": torch.device("cpu"),
        "want_spin": True,
        "canonicalize": deploy,
        "single_frame": exchange,
    }
    sample = build_graph_sample(model, **kwargs)
    if not deploy:
        # A fixed task width matching the initial edge count must not
        # constrain the number of selected edges at run time.
        task = torch.empty(sample.inputs.graph.edge_vec.shape[0])
        sample = build_graph_sample(model, task_state=(task,), **kwargs)
        assert sample.inputs.graph.edge_vec.shape[0] != task.shape[0]
    inputs = sample.inputs
    frames = inputs.graph.n_node.numel()
    width = sample.nloc
    owned = width - 2 if exchange else width
    assert inputs.spin.shape == (frames * width, 3)
    assert inputs.aparam.shape == (frames * width, 2)
    assert inputs.graph.n_node.tolist() == [2 * width] * frames
    if deploy:
        assert inputs.graph.n_local.tolist() == [2 * owned] * frames
    else:
        assert inputs.graph.n_local is None
    selection = inputs.graph.selection
    assert selection.limit == 2
    assert inputs.graph.edge_vec.dtype == torch.float32
    assert selection.centers.dtype == sample.coord.dtype
    assert (selection.sources is None) == (
        inputs.graph.edge_vec.dtype == sample.coord.dtype
    )
    sites = selection.centers.reshape(frames, 2 * width, 3)
    neighbors = (torch.cdist(sites[:, : 2 * owned], sites) <= model.get_rcut()).sum(-1)
    expected = (neighbors - 1).clamp_max(selection.limit).sum()
    assert inputs.graph.edge_vec.shape[0] == expected
    src, dst = inputs.graph.edge_index
    assert (dst % (2 * width) < 2 * owned).all()
    # Each physical owner and its partner have identical strain origins.
    index = torch.arange(width)
    owner = torch.cat((index[:owned].repeat(2), index[owned:].repeat(2)))
    origins = sample.coord.reshape(frames, width, 3)[:, owner].reshape(-1, 3)
    torch.testing.assert_close(selection.displacements, origins[src] - origins[dst])


def test_ranked_molecular_inputs() -> None:
    """Trace arguments carry local image geometry and whole molecular frames."""
    coord = torch.arange(18, dtype=torch.float64).reshape(2, 3, 3) / 10
    atype = torch.tensor([[0, -1, 0], [0, 0, 0]])
    batch = BatchGraph(*pack_molecules(coord, atype, None, min_frame_size=2))
    selected = build_bounded_graph(
        coord, atype, None, 4.0, 2, edge_dtype=torch.float32, preserve_holes=True
    )
    batch = batch.bind_molecular_edges(selected, atype)
    inputs = GraphInputs.from_graph(batch.graph, batch.atype, n_local=None)
    restored = GraphInputs.from_tensor_args(
        inputs.tensor_args(magnetic=False),
        magnetic=False,
        molecular=True,
        limit=selected.selection.limit,
        preserve_holes=selected.selection.preserve_holes,
    )
    assert restored.graph.n_node.tolist() == [2, 3]
    torch.testing.assert_close(
        restored.graph.token_mask,
        torch.tensor([[True, True, False, True, True], [True] * 5]),
    )
    assert (
        restored.graph.selection.limit == 2 and restored.graph.selection.preserve_holes
    )
    assert restored.graph.edge_vec.dtype == torch.float32
    positions = coord[atype >= 0]
    torch.testing.assert_close(restored.graph.coord, positions)
    torch.testing.assert_close(restored.graph.selection.centers, positions)
    src, dst = restored.graph.edge_index
    torch.testing.assert_close(
        restored.graph.selection.displacements, positions[src] - positions[dst]
    )


def test_graph_export_high_type_sparse_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepmd.execution.kernels.graph import force_virial as edge_force_virial
    from tests.support.execution.tracing import (
        graph_example,
        graph_shapes,
        trace_graph,
    )

    config = {
        "type_map": [f"T{i}" for i in range(118)],
        "descriptor": {
            "type": "se_atten",
            "sel": 416,
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "neuron": [3, 6],
            "axis_neuron": 2,
            "attn_layer": 0,
            "seed": 42,
        },
        "fitting_net": {"neuron": [8, 8], "seed": 42},
    }
    model = build(config).to(default_device()).eval()
    # The unfused force assembly reads edge indices directly and needs no source CSR.
    monkeypatch.setattr(edge_force_virial, "op_available", lambda: False)
    monkeypatch.setenv("DP_TRITON_INFER", "0")
    monkeypatch.setenv("DP_CUTILE_INFER", "0")
    sample = graph_example(
        model, nframes=2, nloc=7, dtype=torch.float64, device=default_device()
    )
    traced = trace_graph(model, sample, do_atomic_virial=True)
    loaded = torch.export.export(
        traced,
        sample.tensor_args(magnetic=False),
        dynamic_shapes=graph_shapes(sample),
        strict=False,
        prefer_deferred_runtime_asserts_over_guards=True,
    ).module()
    for nframes, nloc in ((1, 1), (1, 4), (3, 8)):
        coord, atype, box = sample_geometry(
            model,
            nframes=nframes,
            nloc=nloc,
            dtype=torch.float64,
            device=default_device(),
        )
        graph = build_neighbor_graph(
            coord, atype, box, model.get_rcut(), canonicalize=True
        )
        inputs = GraphInputs.from_graph(graph, atype.reshape(-1), n_local=graph.n_node)
        actual = loaded(*inputs.tensor_args(magnetic=False))
        reference = inputs.evaluate(model, {}, do_atomic_virial=True)
        torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-10)
