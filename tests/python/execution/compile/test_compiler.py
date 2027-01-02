# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph lowering and compiler settings for dynamic dimensions."""

from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import pytest
import torch

from deepmd.execution.compile.aoti import (
    configure_inductor,
)
from deepmd.execution.compile.fx import (
    differentiable_graph,
    graph_decompositions,
)
from deepmd.tensors.device import (
    default_device,
)


def test_dynamic_indexing_and_tiling() -> None:
    import sympy
    from torch._inductor import (
        config,
    )
    from torch._inductor.codegen.simd import (
        SIMDScheduling,
    )
    from torch._inductor.sizevars import (
        SizeVarAllocator,
    )
    from torch._inductor.virtualized import (
        V,
    )

    # Small sample shapes permit 32-bit indexing outside a dynamic graph.
    options = configure_inductor()
    with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())):
        size = sympy.Integer(1)
        assert SIMDScheduling.can_use_32bit_indexing(size, [])
        with config.patch(options):
            assert not SIMDScheduling.can_use_32bit_indexing(size, [])
            assert config.triton.max_tiles == 1
        assert SIMDScheduling.can_use_32bit_indexing(size, [])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scalar_embedding_pullback(dtype: torch.dtype) -> None:
    """The contraction cancels large products and preserves a small residual."""
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    eps = torch.finfo(dtype).eps
    left = torch.tensor([[300, 300, 1 + eps, -1]], dtype=dtype, requires_grad=True)
    right = torch.tensor(
        [[300, 0], [-300, 0], [0, 1 + eps], [0, 1 + 2 * eps]],
        dtype=dtype,
        requires_grad=True,
    )
    traced = make_fx(
        torch.mm,
        tracing_mode="symbolic",
        decomposition_table=graph_decompositions(bounded=True),
    )(left, right)
    actual = traced(left, right)
    expected = torch.mm(left, right)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (left, right)),
        torch.autograd.grad(expected.sum(), (left, right)),
    )


def test_reshape_noncontiguous_input() -> None:
    """The shared compile tail preserves runtime-dependent reshape semantics."""
    graph = torch.fx.Graph()
    value = graph.placeholder("value")
    viewed = graph.call_function(torch.ops.aten.view.default, (value, (2, 3)))
    graph.output(viewed)
    traced = torch.fx.GraphModule(torch.nn.Module(), graph)

    source = torch.arange(6.0).reshape(2, 3).requires_grad_()
    result = differentiable_graph(traced)(source.T)
    torch.testing.assert_close(result, torch.tensor([[0.0, 3, 1], [4, 2, 5]]))
    weights = torch.arange(6.0).reshape(2, 3)
    (gradient,) = torch.autograd.grad((result * weights).sum(), source)
    torch.testing.assert_close(gradient, torch.tensor([[0.0, 2, 4], [1, 3, 5]]))


def test_element_counts_in_one_frame() -> None:
    """Dynamo traces the element count of a one-element tensor without a break."""
    graph = torch.fx.Graph()
    index = graph.placeholder("index")
    count = graph.call_function(torch.ops.aten.sym_numel.default, (index,))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (index, count)))
    traced = torch.fx.GraphModule(torch.nn.Module(), graph)

    lowered = differentiable_graph(traced)
    # Dynamo specializes an axis of length one, so the count is an integer;
    # ``fullgraph`` turns a graph break into an error.
    compiled = torch.compile(lowered, backend="eager", dynamic=True, fullgraph=True)
    index = torch.arange(1, device="cpu")
    torch.testing.assert_close(compiled(index), index + 1)


@pytest.mark.cpu_ci
def test_graph_export_sort_compaction_large_axis(tmp_path: Path) -> None:
    """Sorting and compact BF16 reductions retain the full dynamic edge axis."""

    class SortedCompact(torch.nn.Module):
        def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            order = torch.argsort(values[:, 0], stable=True)
            ordered = values.index_select(0, order)
            indices = torch.nonzero(ordered[:, 1] > 0).flatten()
            compact = ordered.index_select(0, indices)
            rows = torch.zeros_like(values, dtype=torch.bfloat16).index_add(
                0, indices, compact.bfloat16()
            )
            return compact.square().sum().reshape(1), rows

    module = SortedCompact()
    sample = torch.ones((31, 2))
    exported = torch.export.export(
        module, (sample,), dynamic_shapes=({0: torch.export.Dim("edges", min=2)},)
    )
    package = torch._inductor.aoti_compile_and_package(
        exported,
        package_path=str(tmp_path / "compact.pt2"),
        inductor_configs=configure_inductor(aoti=True),
    )
    loaded = torch._inductor.aoti_load_package(package)
    for size in (17, 40_000):
        # Repeated sort keys distinguish stable ordering. Inactive rows
        # leave holes on both sides of the 16-bit indexing boundary.
        row = torch.arange(size, dtype=torch.float32)
        values = torch.stack(((row * 7) % 13, row % 11), dim=1)
        if size > 32766:
            assert 32766 < (values[:, 1] > 0).sum() < size
        torch.testing.assert_close(loaded(values), module(values))


@pytest.mark.cuda_ci
@pytest.mark.skipif(
    default_device().type != "cuda" or not torch.cuda.is_available(),
    reason="requires CUDA",
)
def test_aoti_cubin_cache_survives_kernel_name_reuse(tmp_path: Path) -> None:
    """In-process AOTI autotuning refreshes CudaKernelParamCache across compilations."""

    class PairAdd(torch.nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a + b

    class QuadAdd(torch.nn.Module):
        def forward(
            self,
            a: torch.Tensor,
            b: torch.Tensor,
            c: torch.Tensor,
            d: torch.Tensor,
        ) -> torch.Tensor:
            return a + b + c + d

    class ShiftedPairAdd(torch.nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return (a + b) + 100.0

    options = configure_inductor(aoti=True)
    tensors = tuple(
        torch.full((4,), float(i), dtype=torch.float64, device=default_device())
        for i in range(1, 5)
    )
    a, b, c, d = tensors

    def compile_and_eval(
        name: str, module: torch.nn.Module, args: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        exported = torch.export.export(module.to(default_device()).eval(), args)
        archive = torch._inductor.aoti_compile_and_package(
            exported,
            package_path=str(tmp_path / f"{name}.pt2"),
            inductor_configs=options,
        )
        return torch._inductor.aoti_load_package(archive)(*args)

    with torch._inductor.config.patch(compile_threads=1):
        torch.testing.assert_close(compile_and_eval("pair_1", PairAdd(), (a, b)), a + b)
        # Reuses triton_poi_fused_add_0 with a wider signature (4 vs 2 inputs).
        torch.testing.assert_close(
            compile_and_eval("quad", QuadAdd(), (a, b, c, d)), a + b + c + d
        )
        torch.testing.assert_close(compile_and_eval("pair_2", PairAdd(), (a, b)), a + b)
        # Reuses triton_poi_fused_add_0 with the same arity but different math.
        torch.testing.assert_close(
            compile_and_eval("shifted", ShiftedPairAdd(), (a, b)), (a + b) + 100.0
        )
        torch.testing.assert_close(compile_and_eval("pair_3", PairAdd(), (a, b)), a + b)
