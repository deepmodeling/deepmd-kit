# SPDX-License-Identifier: LGPL-3.0-or-later
"""forbidden_dims_from_model accessor handling (CodeRabbit #5779)."""

import re
import shutil
import subprocess
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.pt.utils import (
    compile_compat,
)
from deepmd.pt.utils.compile_compat import (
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


@pytest.mark.parametrize("release", [(2, 10), (2, 12), (2, 14)])
def test_default_inductor_options(
    monkeypatch: pytest.MonkeyPatch, release: tuple[int, int]
) -> None:
    monkeypatch.delenv("DP_FUSION_SIZE", raising=False)
    monkeypatch.delenv("DP_GEN_UNDER_SANITIZER", raising=False)
    monkeypatch.setattr(compile_compat, "_torch_release", lambda: release)

    training_options = build_inductor_compile_options()
    assert training_options["max_fusion_size"] == 8
    assert "cpp.enable_loop_tail_vec" not in training_options
    assert "cpp.min_chunk_size" not in training_options
    assert "cpp.dynamic_threads" not in training_options
    inference_options = build_inductor_compile_options(inference=True)
    assert inference_options["max_fusion_size"] == 8
    assert inference_options["cpp.min_chunk_size"] == 1
    assert inference_options["cpp.dynamic_threads"] is True
    assert "cpp.threads" not in inference_options
    assert "cpp.max_horizontal_fusion_size" not in inference_options
    assert "cpp.simdlen" not in inference_options
    assert inference_options["cpp.enable_loop_tail_vec"] is False


def test_torch_211_inference_keeps_default_cpp_parallelism(monkeypatch) -> None:
    monkeypatch.delenv("DP_GEN_UNDER_SANITIZER", raising=False)
    monkeypatch.setattr(compile_compat, "_torch_release", lambda: (2, 11))

    inference_options = build_inductor_compile_options(inference=True)

    assert "cpp.min_chunk_size" not in inference_options
    assert "cpp.dynamic_threads" not in inference_options
    assert "cpp.threads" not in inference_options
    assert "cpp.max_horizontal_fusion_size" not in inference_options
    assert "cpp.max_horizontal_fusion_size" not in build_inductor_compile_options()
    assert inference_options["cpp.simdlen"] == 1
    assert "cpp.simdlen" not in build_inductor_compile_options()


def test_torch_212_inference_keeps_qualified_cpp_parallelism(monkeypatch) -> None:
    monkeypatch.delenv("DP_GEN_UNDER_SANITIZER", raising=False)
    monkeypatch.setattr(compile_compat, "_torch_release", lambda: (2, 12))

    inference_options = build_inductor_compile_options(inference=True)

    assert inference_options["cpp.min_chunk_size"] == 1
    assert inference_options["cpp.dynamic_threads"] is True
    assert "cpp.min_chunk_size" not in build_inductor_compile_options()
    assert "cpp.dynamic_threads" not in build_inductor_compile_options()


def test_torch_213_inference_uses_serial_cpp_atomic_lowering(monkeypatch) -> None:
    monkeypatch.delenv("DP_GEN_UNDER_SANITIZER", raising=False)
    monkeypatch.setattr(compile_compat, "_torch_release", lambda: (2, 13))

    inference_options = build_inductor_compile_options(inference=True)

    assert inference_options["cpp.threads"] == 1
    assert inference_options["cpp.dynamic_threads"] is False
    assert inference_options["cpp.simdlen"] == 1
    assert inference_options["cpp.enable_loop_tail_vec"] is False
    assert "cpp.min_chunk_size" not in inference_options
    assert "cpp.max_horizontal_fusion_size" not in inference_options
    training_options = build_inductor_compile_options()
    assert "cpp.threads" not in training_options
    assert "cpp.dynamic_threads" not in training_options
    assert "cpp.simdlen" not in training_options
    assert "cpp.max_horizontal_fusion_size" not in training_options


@pytest.mark.skipif(
    compile_compat._torch_release() != (2, 13),
    reason="regression for PyTorch 2.13 CPU vectorized atomic scatter",
)
@pytest.mark.parametrize("columns", [1, 3, 8])
def test_torch_213_dynamic_cpu_atomic_scatter(columns: int) -> None:
    """A scalar destination must accept all rows of a dynamic scatter-add."""

    def scatter(values):
        destination = torch.zeros(
            (1, values.shape[1]), dtype=values.dtype, device=values.device
        )
        indices = torch.zeros(values.shape[0], dtype=torch.int64, device=values.device)
        return destination.index_add(0, indices, values)

    compiled = torch.compile(
        scatter,
        dynamic=True,
        options=build_inductor_compile_options(inference=True),
    )
    for rows in (257, 1027, 19):
        values = torch.randn((rows, columns), dtype=torch.float64, device="cpu")
        torch.testing.assert_close(compiled(values), scatter(values))
    torch._dynamo.reset()


@pytest.mark.skipif(
    compile_compat._torch_release() != (2, 13),
    reason="regression for PyTorch 2.13 vertical-fusion scatter/gather CSE bug",
)
def test_torch_213_vertical_fused_scatter_gather() -> None:
    """Vertically fused scatter+gather must not reference undeclared index arrays.

    Under PyTorch 2.13 serial lowering (``cpp.threads=1``), ``CppVecKernel``
    emits ``vec_to_array`` for a scatter into ``self.stores`` and reuses that
    CSE variable in a fused gather's ``self.loads`` before declaration -- even
    when ``cpp.max_horizontal_fusion_size=1``. Scalar codegen (``cpp.simdlen=1``)
    bypasses ``CppVecKernel`` and compiles cleanly.
    """

    def scatter_and_gather(
        idx: torch.Tensor, x: torch.Tensor, table: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Returning ``y`` realizes a shared producer so Inductor vertically fuses
        # the scatter and gather into one loop regardless of horizontal fusion.
        y = torch.sin(x) + torch.cos(x)
        out = torch.zeros_like(table).index_add(0, idx, y)
        gathered = table[idx] + y
        return y, out, gathered

    compiled = torch.compile(
        scatter_and_gather,
        dynamic=True,
        options=build_inductor_compile_options(inference=True),
    )
    for n_edges, n_nodes in ((128, 16), (257, 23), (19, 7)):
        gen = torch.Generator(device="cpu").manual_seed(n_edges * 31 + n_nodes)
        idx = torch.randint(
            0, n_nodes, (n_edges,), dtype=torch.int64, device="cpu", generator=gen
        )
        x = torch.randn((n_edges,), dtype=torch.float64, device="cpu", generator=gen)
        table = torch.randn(
            (n_nodes,), dtype=torch.float64, device="cpu", generator=gen
        )
        torch.testing.assert_close(
            compiled(idx, x, table), scatter_and_gather(idx, x, table)
        )
    torch._dynamo.reset()


@pytest.mark.skipif(
    compile_compat._torch_release() != (2, 13),
    reason="real PyTorch 2.13 CPU AOTInductor packaging regression",
)
@pytest.mark.parametrize("seam", ["inductor_configs", "config_patch"])
def test_torch_213_real_cpu_aoti_package_roundtrip(tmp_path: Path, seam: str) -> None:
    """Real PyTorch 2.13 CPU AOTI compile/load roundtrip for both freeze seams.

    Kept separate from the targeted ``torch.compile`` gather/scatter unit
    regressions so CI exercises real ``aoti_compile_and_package`` +
    ``aoti_load_package`` through both the ``pt_expt`` (``inductor_configs=``)
    and ``pt`` (``inductor_config.patch``) configuration mechanisms.
    """
    from torch._inductor import (
        aoti_compile_and_package,
        aoti_load_package,
    )
    from torch._inductor import config as inductor_config

    class _DynamicScatterGather(torch.nn.Module):
        def forward(
            self, idx: torch.Tensor, x: torch.Tensor, table: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            y = torch.sin(x) + torch.cos(x)
            out = torch.zeros_like(table).index_add(0, idx, y)
            scalar_dest = torch.zeros((1, 1), dtype=x.dtype, device=x.device)
            scalar_idx = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
            scalar_sum = scalar_dest.index_add(0, scalar_idx, y.unsqueeze(-1))
            gathered = table[idx] + y
            return out, gathered, scalar_sum

    module = _DynamicScatterGather().eval()
    sample_idx = torch.randint(0, 12, (64,), dtype=torch.int64, device="cpu")
    sample_x = torch.randn((64,), dtype=torch.float64, device="cpu")
    sample_table = torch.randn((12,), dtype=torch.float64, device="cpu")
    n_edges_dim = torch.export.Dim("n_edges", min=2)
    n_nodes_dim = torch.export.Dim("n_nodes", min=2)
    options = build_inductor_compile_options(inference=True)
    options["assert_indirect_indexing"] = False
    package_path = str(tmp_path / f"real_cpu_aoti_{seam}.pt2")
    with torch.device("cpu"):
        exported = torch.export.export(
            module,
            (sample_idx, sample_x, sample_table),
            dynamic_shapes=({0: n_edges_dim}, {0: n_edges_dim}, {0: n_nodes_dim}),
            strict=False,
        )
        if seam == "inductor_configs":
            aoti_compile_and_package(
                exported, package_path=package_path, inductor_configs=options
            )
        else:
            with inductor_config.patch(options):
                aoti_compile_and_package(exported, package_path=package_path)

        loaded = aoti_load_package(package_path)
        for n_edges, n_nodes in ((19, 7), (131, 17)):
            gen = torch.Generator(device="cpu").manual_seed(n_edges * 17 + n_nodes)
            idx = torch.randint(
                0, n_nodes, (n_edges,), dtype=torch.int64, device="cpu", generator=gen
            )
            x = torch.randn(
                (n_edges,), dtype=torch.float64, device="cpu", generator=gen
            )
            table = torch.randn(
                (n_nodes,), dtype=torch.float64, device="cpu", generator=gen
            )
            torch.testing.assert_close(loaded(idx, x, table), module(idx, x, table))


@pytest.mark.skipif(shutil.which("cmake") is None, reason="cmake not installed")
@pytest.mark.parametrize(
    ("msvc", "torch_version", "explicit_cxx", "explicit_cuda", "want_cxx", "want_cuda"),
    [
        (0, "2.12.1", "", "", 17, 17),
        (1, "2.12.1", "", "", 17, 17),
        (0, "2.13.0", "", "", 17, 17),
        (1, "2.13.0", "", "", 20, 20),
        (0, "2.14.0", "", "", 20, 20),
        (1, "2.14.0", "", "", 20, 20),
        (1, "2.13.0", "23", "23", 23, 23),
        (0, "2.13.0", "20", "20", 20, 20),
        (1, "2.13.0", "17", "17", 20, 20),
        (0, "2.13.0", "14", "14", 17, 17),
        (0, "2.14.0", "23", "23", 23, 23),
    ],
)
def test_cmake_pytorch_host_and_cuda_standard_selection(
    tmp_path: Path,
    msvc: int,
    torch_version: str,
    explicit_cxx: str,
    explicit_cuda: str,
    want_cxx: int,
    want_cuda: int,
) -> None:
    """Host and CUDA PyTorch targets share the same minimum C++ standard rule."""
    repo_root = Path(__file__).resolve().parents[3]
    top_cmake = (repo_root / "source" / "CMakeLists.txt").read_text(encoding="utf-8")
    op_pt_cmake = (repo_root / "source" / "op" / "pt" / "CMakeLists.txt").read_text(
        encoding="utf-8"
    )

    macro_match = re.search(
        r"macro\(set_if_higher VARIABLE VALUE\).*?endmacro\(\)",
        top_cmake,
        re.DOTALL,
    )
    host_match = re.search(
        r'if\(NOT Torch_VERSION VERSION_LESS "2\.14\.0".*?set_if_higher\(CMAKE_CXX_STANDARD \$\{DEEPMD_PT_MIN_CXX_STANDARD\}\)\s*endif\(\)',
        top_cmake,
        re.DOTALL,
    )
    cuda_match = re.search(
        r"set\(DEEPMD_PT_CUDA_STANDARD 17\).*?set_if_higher\(DEEPMD_PT_CUDA_STANDARD \$\{CMAKE_CUDA_STANDARD\}\)\s*endif\(\)",
        op_pt_cmake,
        re.DOTALL,
    )
    assert macro_match is not None
    assert host_match is not None
    assert cuda_match is not None

    script_lines = [
        f"set(MSVC {msvc})",
        f'set(Torch_VERSION "{torch_version}")',
        f"set(CMAKE_CXX_STANDARD {explicit_cxx or 14})",
    ]
    if explicit_cuda:
        script_lines.append(f"set(CMAKE_CUDA_STANDARD {explicit_cuda})")
    script_lines.extend(
        [
            macro_match.group(0),
            host_match.group(0),
            cuda_match.group(0),
            'message(STATUS "RESULT=${CMAKE_CXX_STANDARD};${DEEPMD_PT_CUDA_STANDARD}")',
        ]
    )
    probe = tmp_path / "probe.cmake"
    probe.write_text("\n".join(script_lines) + "\n", encoding="utf-8")

    proc = subprocess.run(
        ["cmake", "-P", str(probe)],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"RESULT=(\d+);(\d+)", proc.stdout)
    assert match is not None, proc.stdout + proc.stderr
    assert (int(match.group(1)), int(match.group(2))) == (want_cxx, want_cuda)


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
