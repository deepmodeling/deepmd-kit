# SPDX-License-Identifier: LGPL-3.0-or-later
"""forbidden_dims_from_model accessor handling (CodeRabbit #5779)."""

from itertools import (
    count,
)

import pytest
import torch

from deepmd.pt_expt.execution import compat as compile_compat
from deepmd.pt_expt.execution.compat import (
    build_inductor_compile_options,
    build_make_fx_decompositions,
    forbidden_dims_from_model,
    rebuild_graph_module,
    strip_saved_tensor_detach,
)


class _WithDims(torch.nn.Module):
    def get_dim_fparam(self) -> int:
        return 5

    def get_dim_aparam(self) -> int:
        return 3


class TestForbiddenDimsFromModel:
    def test_dims_collected_when_accessors_present(self) -> None:
        forbidden = forbidden_dims_from_model(_WithDims(), [])
        assert {3, 5} <= forbidden

    def test_missing_accessors_fall_through_best_effort(self) -> None:
        # a bare Module lacks get_dim_fparam/get_dim_aparam: the lookup must
        # happen inside the try (an eagerly-built accessor tuple raised
        # AttributeError before the best-effort guard could catch it)
        assert forbidden_dims_from_model(torch.nn.Module(), []) == set()


@pytest.mark.parametrize("release", [(2, 10), (2, 13)])
def test_default_inductor_options(
    monkeypatch: pytest.MonkeyPatch, release: tuple[int, int]
) -> None:
    monkeypatch.delenv("DP_FUSION_SIZE", raising=False)
    monkeypatch.delenv("DP_GEN_UNDER_SANITIZER", raising=False)
    monkeypatch.setattr(compile_compat, "_torch_release", lambda: release)

    training_options = build_inductor_compile_options()
    assert training_options["max_fusion_size"] == 8
    assert "cpp.enable_loop_tail_vec" not in training_options
    inference_options = build_inductor_compile_options(inference=True)
    assert inference_options["max_fusion_size"] == 8
    assert inference_options["cpp.min_chunk_size"] == 1
    assert inference_options["cpp.dynamic_threads"] is True
    assert "cpp.max_horizontal_fusion_size" not in inference_options
    assert "cpp.simdlen" not in inference_options
    assert inference_options["cpp.enable_loop_tail_vec"] is False


def test_torch_211_inference_keeps_default_cpp_parallelism(monkeypatch) -> None:
    monkeypatch.delenv("DP_GEN_UNDER_SANITIZER", raising=False)
    monkeypatch.setattr(compile_compat, "_torch_release", lambda: (2, 11))

    inference_options = build_inductor_compile_options(inference=True)

    assert "cpp.min_chunk_size" not in inference_options
    assert "cpp.dynamic_threads" not in inference_options
    assert inference_options["cpp.simdlen"] == 1
    assert "cpp.simdlen" not in build_inductor_compile_options()


@pytest.mark.skipif(
    not (2, 10) <= compile_compat._torch_release() < (2, 13),
    reason="regression in the PyTorch 2.10-2.12 AOTI wrapper",
)
def test_aoti_int_arrays_are_declared_in_each_output_buffer() -> None:
    """A size used in two C++ scopes needs a declaration in both."""
    from torch._inductor.codegen.cpp_wrapper_cpu import (
        CppWrapperCpu,
    )
    from torch._inductor.utils import (
        IndentedBuffer,
    )

    compile_compat.patch_aoti_int_array_cache()
    wrapper = object.__new__(CppWrapperCpu)
    wrapper.int_array_id = count()
    wrapper.declared_int_array_vars = set()
    wrapper.codegen_int_array_var_cache = {}
    first, second = IndentedBuffer(), IndentedBuffer()
    for buffer in (first, second):
        write, write_again = buffer.writeline, buffer.writeline
        name = wrapper.codegen_int_array_var("{2, 3}", write, True)
        assert name in buffer.getvalue()
        assert wrapper.codegen_int_array_var("{2, 3}", write_again, True) == name


def test_inductor_kernels_write_separate_output_buffers() -> None:
    """Generated kernels write separate output buffers instead of an input."""

    def fn(
        a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The product is an extern kernel. Where in-place buffers are allowed,
        # the fused kernel of the addition and the weighted sum stores the
        # shifted values over the buffer of the product.
        shifted = a @ b + 1.0
        return shifted, (shifted * w).sum(-1)

    from torch._inductor.utils import (
        run_and_get_code,
    )

    a, b, w = (
        torch.randn(shape, dtype=torch.float64, device="cpu")
        for shape in ((16, 9), (9, 9), (16, 9))
    )
    expected = a @ b + 1.0

    def generated_code(options: dict) -> list[str]:
        compiled = torch.compile(fn, backend="inductor", options=options)
        (shifted, total), codes = run_and_get_code(compiled, a, b, w)
        torch.testing.assert_close(shifted, expected)
        torch.testing.assert_close(total, (expected * w).sum(-1))
        return codes

    options = build_inductor_compile_options()
    # The same graph with in-place buffers allowed must store over its input,
    # so that the assertion below tests the option rather than the graph.
    in_place = generated_code({**options, "inplace_buffers": True})
    separate = generated_code(options)
    torch._dynamo.reset()

    assert any("in_out_ptr" in code for code in in_place)
    assert not any("in_out_ptr" in code for code in separate)


@pytest.mark.skipif(
    not torch.cuda.is_available() or compile_compat._torch_release() != (2, 13),
    reason="requires PyTorch 2.13 CUDA reduction codegen",
)
def test_triton_reduction_synchronizes_reloaded_output() -> None:
    """A second loop must see the values stored by every warp of the first."""
    from torch._inductor.utils import (
        run_and_get_code,
    )

    def fn(
        x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = x * w + b
        return z, z + (x * b).sum(-1, keepdim=True) * x

    compile_compat.apply_global_compile_patches()
    compiled = torch.compile(
        fn, options=build_inductor_compile_options(), fullgraph=True
    )
    # Small integer inputs keep both the products and the reduction exact.
    generator = torch.Generator(device="cuda").manual_seed(42)
    inputs = [
        torch.randint(
            -1, 2, (12000, 192), device="cuda", dtype=torch.float32, generator=generator
        )
        for _ in range(3)
    ]
    actual, sources = run_and_get_code(compiled, *inputs)
    torch.testing.assert_close(actual, fn(*inputs), rtol=0, atol=0)
    # Numerical parity alone depends on the runtime warp scheduling.
    (kernel,) = [source for source in sources if "tl.load(out_ptr1 +" in source]
    written = kernel.index("tl.store(out_ptr1 +")
    read = kernel.index("tl.load(out_ptr1 +", written)
    assert "tl.debug_barrier()" in kernel[written:read]


def test_fusion_size_environment_is_shared(monkeypatch) -> None:
    monkeypatch.setenv("DP_FUSION_SIZE", "16")

    assert build_inductor_compile_options()["max_fusion_size"] == 16
    assert build_inductor_compile_options(inference=True)["max_fusion_size"] == 16


def test_lsan_inference_uses_serial_codegen(monkeypatch) -> None:
    monkeypatch.setenv("DP_GEN_UNDER_SANITIZER", "lsan")

    training_options = build_inductor_compile_options()
    inference_options = build_inductor_compile_options(inference=True)

    assert "cpp.threads" not in training_options
    assert "cpp.dynamic_threads" not in training_options
    assert "cpp.min_chunk_size" not in inference_options
    assert inference_options["cpp.dynamic_threads"] is False
    assert inference_options["cpp.threads"] == 1


@pytest.mark.parametrize("value", ["0", "-1", "fast"])
def test_fusion_size_rejects_invalid_values(monkeypatch, value: str) -> None:
    monkeypatch.setenv("DP_FUSION_SIZE", value)

    with pytest.raises(ValueError, match="DP_FUSION_SIZE must be a positive integer"):
        build_inductor_compile_options()


def test_make_fx_decompositions_keep_abs_double_backward_dynamic() -> None:
    """``build_make_fx_decompositions`` keeps ``abs`` + ``silu`` dynamic in 2nd backward."""
    from torch._dynamo.testing import (
        CompileCounterWithBackend,
    )
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    weight = torch.nn.Parameter(
        torch.linspace(-1.5, 1.5, 4, dtype=torch.float64, device="cpu")
    )

    def eager_step(x: torch.Tensor) -> torch.Tensor:
        y = torch.nn.functional.silu(torch.abs(x * weight))
        (grad_x,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        return y.square().sum() + grad_x.square().sum()

    traced = make_fx(
        eager_step,
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
        decomposition_table=build_make_fx_decompositions(),
    )(torch.randn(7, 4, dtype=torch.float64, device="cpu", requires_grad=True))
    strip_saved_tensor_detach(traced, remove_all=True)
    traced = rebuild_graph_module(traced)

    torch._dynamo.reset()
    backend = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(traced, backend=backend, dynamic=True)
    for index, rows in enumerate((8, 13, 19)):
        generator = torch.Generator(device="cpu").manual_seed(100 + index)
        sample = torch.randn(
            rows, 4, dtype=torch.float64, device="cpu", generator=generator
        )

        x_ref = sample.clone().requires_grad_(True)
        weight.grad = None
        loss_ref = eager_step(x_ref)
        loss_ref.backward()
        grad_w_ref = weight.grad.detach().clone()

        x_got = sample.clone().requires_grad_(True)
        weight.grad = None
        loss_got = compiled(x_got)
        loss_got.backward()
        torch.testing.assert_close(loss_got, loss_ref)
        torch.testing.assert_close(weight.grad, grad_w_ref)

    assert backend.frame_count == 1
    torch._dynamo.reset()
