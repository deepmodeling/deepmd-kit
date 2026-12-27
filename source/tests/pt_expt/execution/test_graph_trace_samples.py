# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph trace coverage must not depend on dense neighbor capacities."""

from unittest.mock import (
    patch,
)

import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.pt_expt.execution.samples import (
    build_graph_sample,
    sample_geometry,
)


class _GraphSampleModel(torch.nn.Module):
    def __init__(self, ntypes: int) -> None:
        super().__init__()
        self.ntypes = ntypes

    def get_rcut(self) -> float:
        return 4.0

    def get_type_map(self) -> list[str]:
        return [f"T{i}" for i in range(self.ntypes)]

    def get_sel(self) -> list[int]:
        raise AssertionError("Graph samples must not query dense capacities")

    def get_dim_fparam(self) -> int:
        return 5

    def get_dim_aparam(self) -> int:
        return 7

    def get_dim_chg_spin(self) -> int:
        return 2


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
    model = _GraphSampleModel(ntypes)
    kwargs = {
        "nloc": nloc,
        "dtype": dtype,
        "device": torch.device("cpu"),
        "canonicalize": canonicalize,
    }
    with patch(
        "deepmd.dpmodel.neighbor.nlist.build_neighbor_list",
        side_effect=AssertionError("Graph samples must not build dense lists"),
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
    model = _GraphSampleModel(2)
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
        get_model,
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
    # Dense compatibility metadata remains available to existing C++ readers.
    assert lower.metadata["sel"] == model.get_sel()
    assert lower.metadata["nnei"] == sum(model.get_sel())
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
