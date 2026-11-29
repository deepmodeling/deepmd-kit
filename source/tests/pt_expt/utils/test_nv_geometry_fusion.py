# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exact geometry and differentiable fallback contracts for NV fusion."""

import importlib.util
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.dpmodel.utils.exclude_mask import (
    PairExcludeMask,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    GraphLayout,
)
from deepmd.pt.utils.nv_nlist import (
    is_nv_available,
)
from deepmd.pt_expt.utils import nv_graph_builder as builder


def test_geometry_import_without_precision_emulation() -> None:
    """Older compiler configurations retain the existing geometry path."""
    spec = importlib.util.spec_from_file_location(
        "nv_geometry_compat", builder.__file__
    )
    module = importlib.util.module_from_spec(spec)
    with (
        mock.patch("torch._inductor.list_options", return_value=[]),
        mock.patch("torch.compile", side_effect=AssertionError("unsupported compiler")),
    ):
        spec.loader.exec_module(module)
    assert module._compiled_periodic_edge_vectors is None


_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_nv_available(),
    reason="CUDA and nvalchemi-toolkit-ops are required",
)


def _inputs():
    coord = torch.tensor(
        [[[0.1, 0.2, 0.3], [1.1, 0.3, 0.4], [4.9, 0.1, 0.2], [0.2, 1.2, 0.5]]],
        device="cuda",
        dtype=torch.float64,
    ).repeat(2, 1, 1)
    coord[1] += 0.037
    box = torch.tensor(
        [[5.0, 0.0, 0.0], [0.3, 4.7, 0.0], [-0.2, 0.1, 5.1]],
        device="cuda",
        dtype=torch.float64,
    ).repeat(2, 1, 1)
    types = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], device="cuda")
    return coord, types, box


def _assert_graph_equal(left, right):
    for field in left.__dataclass_fields__:
        a, b = getattr(left, field), getattr(right, field)
        if isinstance(a, torch.Tensor):
            assert a.dtype == b.dtype and a.shape == b.shape, field
            assert torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            ), field
        else:
            assert a == b, field


@_CUDA
def test_geometry_reuses_one_graph_across_frame_counts():
    """Frame count stays dynamic rather than exhausting the recompilation limit."""
    if builder._compiled_periodic_edge_vectors is None:
        pytest.skip("FP64 fusion requires compiler precision emulation")
    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    before = counters["stats"]["unique_graphs"]
    generator = torch.Generator(device="cuda").manual_seed(29)
    coord = torch.randn(17, 3, device="cuda", dtype=torch.float64, generator=generator)
    indices = torch.arange(33, device="cuda")
    center, source = indices % 17, (indices + 1) % 17
    shift = torch.randint(-2, 3, (33, 3), device="cuda", generator=generator).double()
    try:
        # Ten sizes exceed Torch's default eight-specialization limit.
        for frames in range(2, 12):
            cell = torch.randn(
                frames, 3, 3, device="cuda", dtype=torch.float64, generator=generator
            )
            frame = indices % frames
            expected = (coord[source] - coord[center]) + (
                shift[:, :, None] * cell[frame]
            ).sum(1)
            actual = builder._compiled_periodic_edge_vectors(
                coord, center, source, shift, cell, frame
            )
            assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))
        assert counters["stats"]["unique_graphs"] - before == 1
    finally:
        torch._dynamo.reset()


@_CUDA
@pytest.mark.parametrize("csr", ["none", "views", "canonical"])
@pytest.mark.parametrize("filtering", ["ordinary", "virtual", "exclusion"])
def test_multiframe_geometry_matches_same_raw_search(csr, filtering):
    """Masking, pair exclusion, edge ordering and every graph field agree."""
    coord, types, box = _inputs()
    if filtering == "virtual":
        types[:, 1] = -1
    exclusion = PairExcludeMask(2, [(0, 1)]) if filtering == "exclusion" else None
    search = builder.nv_search_matrix
    saved = []

    def capture(*args, **kwargs):
        result = search(*args, **kwargs)
        saved.append(result)
        return result

    options = {
        "with_csr": csr != "none",
        "canonicalize": csr == "canonical",
        "pair_excl": exclusion,
    }
    with mock.patch.object(builder, "nv_search_matrix", side_effect=capture):
        actual = builder.build_neighbor_graph_nv(coord, types, box, 1.6, **options)
    assert len(saved) == 1
    with (
        mock.patch.object(builder, "nv_search_matrix", return_value=saved[0]),
        mock.patch.object(builder, "_compiled_periodic_edge_vectors", None),
    ):
        expected = builder.build_neighbor_graph_nv(coord, types, box, 1.6, **options)
    _assert_graph_equal(actual, expected)


@_CUDA
@pytest.mark.parametrize("gradient", ["coordinates", "cell", "both"])
def test_coordinate_and_cell_gradients_keep_original_path(gradient):
    """Training uses the differentiable builder with identical first/second VJPs."""
    coord, types, box = _inputs()
    coord.requires_grad_(gradient in {"coordinates", "both"})
    box.requires_grad_(gradient in {"cell", "both"})
    inputs = tuple(value for value in (coord, box) if value.requires_grad)
    with mock.patch.object(
        builder,
        "_compiled_periodic_edge_vectors",
        side_effect=AssertionError("fusion in training"),
    ):
        graph = builder.build_neighbor_graph_nv(coord, types, box, 1.6)
    loss = graph.edge_vec.square().sum()
    first = torch.autograd.grad(loss, inputs, create_graph=True)
    second = torch.autograd.grad(sum(value.square().sum() for value in first), inputs)
    with mock.patch.object(builder, "_compiled_periodic_edge_vectors", None):
        reference = builder.build_neighbor_graph_nv(coord, types, box, 1.6)
    ref_first = torch.autograd.grad(
        reference.edge_vec.square().sum(), inputs, create_graph=True
    )
    ref_second = torch.autograd.grad(
        sum(value.square().sum() for value in ref_first), inputs
    )
    # Independent searches can reorder edges; the scalar loss and VJPs sum them.
    torch.testing.assert_close(
        loss, reference.edge_vec.square().sum(), rtol=1e-12, atol=1e-12
    )
    for actual, expected in zip(
        (*first, *second), (*ref_first, *ref_second), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@_CUDA
@pytest.mark.parametrize("case", ["single", "nonperiodic", "fp32", "layout", "empty"])
def test_ineligible_geometry_keeps_original_builder(case):
    coord, types, box = _inputs()
    options = {}
    if case == "single":
        coord, types, box = coord[:1], types[:1], box[:1]
    elif case == "nonperiodic":
        box = None
    elif case == "fp32":
        coord, box = coord.float(), box.float()
    elif case == "layout":
        options["layout"] = GraphLayout(edge_capacity=256)
    else:
        coord, types = coord[:, :0], types[:, :0]
    with (
        mock.patch.object(
            builder, "neighbor_graph_from_ijs", wraps=builder.neighbor_graph_from_ijs
        ) as generic,
        mock.patch.object(
            builder,
            "_compiled_periodic_edge_vectors",
            side_effect=AssertionError("unexpected fusion"),
        ),
    ):
        graph = builder.build_neighbor_graph_nv(coord, types, box, 1.6, **options)
    generic.assert_called_once()
    assert torch.isfinite(graph.edge_vec).all()
