# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph trace samples keep independent dynamic axes and model-specific geometry."""

from unittest.mock import (
    patch,
)

import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    build_bounded_graph,
    build_neighbor_graph,
    pack_molecules,
)
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
)
from deepmd.pt_expt.execution.samples import (
    build_graph_sample,
    sample_geometry,
)
from deepmd.pt_expt.model import (
    get_model,
)
from deepmd.pt_expt.model.batch_graph import (
    BatchGraph,
)


def _full_model(ntypes: int) -> torch.nn.Module:
    model = get_model(
        {
            "type": "dpa4",
            "type_map": [f"T{i}" for i in range(ntypes)],
            "descriptor": {
                "rcut": 4.0,
                "sel": 16,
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


@pytest.mark.parametrize("canonicalize", [False, True])
@pytest.mark.parametrize(
    ("nloc", "ntypes", "dtype"),
    [
        (4, 1, torch.float32),
        (4, 118, torch.float64),
        (7, 1, torch.float64),
        (7, 118, torch.float32),
    ],
)
def test_graph_sample_covers_sparse_topology_and_high_types(
    nloc: int, ntypes: int, canonicalize: bool, dtype: torch.dtype
) -> None:
    model = _full_model(ntypes)
    kwargs = {
        "nloc": nloc,
        "dtype": dtype,
        "device": torch.device("cpu"),
        "canonicalize": canonicalize,
    }
    with (
        patch.object(
            model.atomic_model,
            "get_sel",
            side_effect=AssertionError("Full graph samples must not query capacities"),
        ),
        patch(
            "deepmd.dpmodel.neighbor.nlist.build_neighbor_list",
            side_effect=AssertionError("Graph samples must not build dense lists"),
        ),
    ):
        sample = build_graph_sample(model, **kwargs)
        repeated = build_graph_sample(model, **kwargs)
    inputs = sample.inputs
    torch.testing.assert_close(inputs, repeated.inputs, rtol=0, atol=0)
    nframes = inputs.n_node.shape[0]
    assert nframes > 1
    assert nframes not in (5, 7)
    assert inputs.atype.shape == (nframes * nloc,)
    assert (inputs.atype[::nloc] == ntypes - 1).all()
    assert (inputs.atype < ntypes - 1).any() == (ntypes > 1)
    assert inputs.n_node.tolist() == [nloc] * nframes
    assert inputs.n_local.tolist() == [nloc - 1] * nframes
    assert inputs.fparam.shape == (nframes, 5)
    assert inputs.aparam.shape == (nframes * nloc, 7)
    assert inputs.charge_spin.shape == (nframes, 2)
    # The system has no pairs across periodic images. Count its directed
    # neighbors independently of the graph builder and its padding policy.
    xyz = sample.coord.reshape(nframes, nloc, 3)
    distance = torch.cdist(xyz, xyz)
    real = ((distance > 0) & (distance <= model.get_rcut())).sum()
    assert inputs.edge_mask.sum() == real
    assert (~inputs.edge_mask).sum() >= 5
    assert not inputs.edge_vec[~inputs.edge_mask].any()
    real_edges = inputs.edge_index[:, inputs.edge_mask]
    # An owned center in each frame has no incoming or outgoing real edge.
    assert not (real_edges % nloc == 1).any()
    assert 1 < inputs.n_local.min()
    # The highest-type node has two guaranteed neighbors and occurs at
    # both ends of directed edges.
    assert (real_edges[0] == 0).sum() >= 2
    assert (real_edges[1] == 0).sum() >= 2
    assert torch.isfinite(inputs.edge_vec).all()
    for tensor in (
        inputs.destination_order,
        inputs.destination_row_ptr,
        inputs.source_order,
        inputs.source_row_ptr,
    ):
        assert (tensor is not None) == canonicalize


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
    assert inputs.n_node.tolist() == [sample.nloc]
    assert inputs.n_local.tolist() == [sample.nloc - 2]
    assert inputs.edge_vec.dtype == torch.float32
    assert inputs.fparam.dtype == torch.float64
    real = int(inputs.edge_mask.sum())
    assert inputs.destination_row_ptr[-1] == inputs.source_row_ptr[-1] == real
    assert 1.25 * real <= inputs.edge_mask.numel() < 2 * real


@pytest.mark.parametrize(
    ("deploy", "exchange"), [(False, False), (True, False), (True, True)]
)
def test_ranked_site_sample(deploy: bool, exchange: bool) -> None:
    """A site graph ranks both sites but exchanges and conditions physical atoms."""
    from deepmd.pt_expt.runtime import (
        env,
    )

    model = get_model(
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
        "dtype": env.GLOBAL_PT_FLOAT_PRECISION,
        "device": torch.device("cpu"),
        "want_spin": True,
        "canonicalize": deploy,
        "single_frame": exchange,
    }
    sample = build_graph_sample(model, **kwargs)
    if not deploy:
        # A fixed task width matching the initial edge count must not
        # constrain the number of selected edges at run time.
        task = torch.empty(sample.inputs.edge_vec.shape[0])
        sample = build_graph_sample(model, task_buffers=(task,), **kwargs)
        assert sample.inputs.edge_vec.shape[0] != task.shape[0]
    inputs = sample.inputs
    frames = inputs.n_node.numel()
    width = sample.nloc
    owned = width - 2 if exchange else width
    assert inputs.spin.shape == (frames * width, 3)
    assert inputs.aparam.shape == (frames * width, 2)
    assert inputs.n_node.tolist() == [2 * width] * frames
    if deploy:
        assert inputs.n_local.tolist() == [2 * owned] * frames
    else:
        assert inputs.n_local is None
    selection = inputs.selection
    assert selection.limit == 2
    assert inputs.edge_vec.dtype == torch.float32
    assert selection.centers.dtype == sample.coord.dtype
    assert (selection.sources is None) == (inputs.edge_vec.dtype == sample.coord.dtype)
    sites = selection.centers.reshape(frames, 2 * width, 3)
    neighbors = (torch.cdist(sites[:, : 2 * owned], sites) <= model.get_rcut()).sum(-1)
    expected = (neighbors - 1).clamp_max(selection.limit).sum()
    assert inputs.edge_vec.shape[0] == expected
    src, dst = inputs.edge_index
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
    assert restored.n_node.tolist() == [2, 3]
    torch.testing.assert_close(
        restored.token_mask,
        torch.tensor([[True, True, False, True, True], [True] * 5]),
    )
    assert restored.selection.limit == 2 and restored.selection.preserve_holes
    assert restored.edge_vec.dtype == torch.float32
    positions = coord[atype >= 0]
    torch.testing.assert_close(restored.coord, positions)
    torch.testing.assert_close(restored.selection.centers, positions)
    src, dst = restored.edge_index
    torch.testing.assert_close(
        restored.selection.displacements, positions[src] - positions[dst]
    )


def test_graph_export_high_type_sparse_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepmd.pt_expt.export.snapshot import (
        prepare_model,
        resolve_export,
    )
    from deepmd.pt_expt.export.tracing import (
        trace_lower,
    )
    from deepmd.pt_expt.model import (
        edge_transform_output,
    )
    from deepmd.pt_expt.runtime import (
        env,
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
    model = get_model(config).to(env.DEVICE).eval()
    # The unfused force assembly reads edge indices directly and needs no source CSR.
    monkeypatch.setattr(edge_transform_output, "fused_scatter_available", lambda: False)
    monkeypatch.setenv("DP_TRITON_INFER", "0")
    snapshot = resolve_export("model.pt2", {"model": model.serialize()}, "graph")
    with snapshot.kernel_policy():
        prepared = prepare_model(snapshot, do_atomic_virial=True, with_comm=False)
        lower = trace_lower(prepared)
    assert lower.metadata["graph_source_csr"] is False
    # The physical selection widths remain available to C++ readers.
    assert lower.metadata["sel"] == model.get_sel()
    assert "graph_selection_limit" not in lower.metadata
    loaded = lower.program.module()
    for nframes, nloc in ((1, 1), (1, 4), (3, 8)):
        coord, atype, box = sample_geometry(
            model,
            nframes=nframes,
            nloc=nloc,
            dtype=torch.float64,
            device=env.DEVICE,
        )
        graph = build_neighbor_graph(
            coord, atype, box, model.get_rcut(), canonicalize=True
        )
        # At run time a single rank can own every node.
        inputs = (
            atype.reshape(-1),
            graph.n_node,
            graph.n_node.clone(),
            graph.edge_index,
            graph.edge_vec,
            graph.edge_mask,
            graph.destination_order,
            graph.destination_row_ptr,
            graph.source_order,
            graph.source_row_ptr,
        )
        actual = loaded(*inputs, None, None, None)
        reference = model.forward_common_lower_graph(*inputs)
        torch.testing.assert_close(
            actual["energy"], reference["energy_redu"], rtol=1e-10, atol=1e-10
        )
        for key, ref_key in (
            ("force", "energy_derv_r"),
            ("virial", "energy_derv_c_redu"),
        ):
            torch.testing.assert_close(
                actual[key],
                reference[ref_key].reshape(actual[key].shape),
                rtol=1e-10,
                atol=1e-10,
            )
