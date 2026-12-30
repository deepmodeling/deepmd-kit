# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inductor configuration and version-specific compiler workarounds."""

from __future__ import (
    annotations,
)

import logging
import os
import threading
from contextlib import (
    contextmanager,
)
from functools import (
    wraps,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.execution.programs.capabilities import (
    _torch_release,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from torch._inductor.codegen.cpp_wrapper_cpu import (
        CppWrapperCpu,
    )

log = logging.getLogger(__name__)

#: Releases carrying the Inductor symbolic-divisibility regression repaired by
#: :func:`patch_inductor_symbolic_divisibility`. PyTorch 2.11 evaluates the
#: predicate correctly and must be left alone.
_DIVISIBILITY_REGRESSION_TORCH = ((2, 12), (2, 13))
_AOTI_LOCK = threading.RLock()


@contextmanager
def aoti_runtime_diagnostics() -> Iterator[None]:
    """Keep recoverable CUDA failures on the AOTI error channel.

    PyTorch 2.13 inlines its dynamic interface in the generated wrapper.
    The runner clears the full shim diagnostic before each run and raises
    with that message or the container error. The interface also writes to
    stderr before returning, even when the caller can recover. Customize
    only that write on the exporting thread. Other templates stay intact.
    """
    if _torch_release() != (2, 13):
        yield
        return

    from torch._inductor import (
        config,
    )
    from torch._inductor.codegen import (
        cpp_wrapper_cpu,
        cpp_wrapper_gpu,
    )

    from deepmd.execution.runtime.errors import (
        CUDA_ALLOCATION_ERRORS,
    )

    source = Path(cpp_wrapper_cpu.__file__).with_name("aoti_runtime") / "interface.cpp"
    if not source.is_file():
        yield
        return
    interface = source.read_text(encoding="utf-8")
    diagnostic = r"""std::cerr << "Error: " << e.what() << '\n';"""
    if (
        interface.count(diagnostic) != 1
        or "AOTIRuntimeError AOTInductorGetLastError(" not in interface
        or "g_aoti_last_error = e.what();" not in interface
    ):
        yield
        return

    markers = ", ".join(f'"{text}"' for text in CUDA_ALLOCATION_ERRORS)
    helper = f"""
#include <string_view>
#include <torch/csrc/stable/c/shim.h>
static bool deepmd_allocation_failure(std::string_view entry, std::string_view error) {{
  if (entry != "AOTInductorModelContainerRun" &&
      entry != "AOTInductorModelContainerRunSingleThreaded") {{
    return false;
  }}
  if (const char* detail = torch_exception_get_what(); detail && *detail) {{
    error = detail;
  }}
  for (auto message : {{{markers}}}) {{
    if (error.find(message) != std::string_view::npos) return true;
  }}
  return false;
}}
"""
    runtime = helper + interface.replace(
        diagnostic, f"if (!deepmd_allocation_failure(__func__, e.what())) {diagnostic}"
    )
    thread = threading.get_ident()
    wrapper = cpp_wrapper_gpu.CppWrapperGpu
    with _AOTI_LOCK:
        method = "_write_aoti_interface_header"
        if method in vars(wrapper) or not hasattr(wrapper, method):
            yield
            return
        emit = wrapper._write_aoti_interface_header

        def write_interface(self: CppWrapperCpu) -> None:
            if (
                self.device == "cuda"
                and threading.get_ident() == thread
                and config.aot_inductor.dynamic_linkage
            ):
                self.header.splice(runtime)
            else:
                emit(self)

        wrapper._write_aoti_interface_header = write_interface
        try:
            yield
        finally:
            del wrapper._write_aoti_interface_header


@contextmanager
def aoti_graph_layout_guards() -> Iterator[None]:
    """Keep symbolic dimensions valid during AOTI layout inference.

    Fake copy's overlap test and the view-stride calculation compare symbolic
    sizes to one. A layout that works for a nonsingleton dimension still works
    when it has only one element. A regular guard on the example nevertheless
    can specialize the frame count during a strided select on PyTorch 2.11
    or raise the node or frame minimum from one to two on 2.13. Use PyTorch's
    size-oblivious boolean guard for these two layout decisions only. Bounds
    checks on the archive's inputs and all other shape guards stay active.
    """
    if _torch_release() not in ((2, 11), (2, 13)):
        yield
        return
    from torch._subclasses import (
        fake_impls,
    )
    from torch.fx.experimental.sym_node import (
        SymNode,
    )

    # The framework functions are process-wide. Only the compiling thread
    # enters the layout context; other users of these functions delegate.
    state = threading.local()
    state.in_layout = False

    def for_layout(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def call(*args: Any, **kwargs: Any) -> Any:
            previous = getattr(state, "in_layout", None)
            if previous is None:
                return fn(*args, **kwargs)
            state.in_layout = True
            try:
                return fn(*args, **kwargs)
            finally:
                state.in_layout = previous

        return call

    with _AOTI_LOCK:
        stride = fake_impls._compute_stride
        overlap = torch._debug_has_internal_overlap
        guard = SymNode.guard_bool

        def layout_guard(node: SymNode, file: str, line: int) -> bool:
            if getattr(state, "in_layout", False):
                return node.guard_size_oblivious(file, line)
            return guard(node, file, line)

        fake_impls._compute_stride = for_layout(stride)
        torch._debug_has_internal_overlap = for_layout(overlap)
        SymNode.guard_bool = layout_guard
        try:
            yield
        finally:
            SymNode.guard_bool = guard
            torch._debug_has_internal_overlap = overlap
            fake_impls._compute_stride = stride


def _inductor_autotune_log_options() -> dict[str, Any]:
    """Return the Inductor keys that gate GEMM autotune stderr dumps.

    The two streams are independent: ``Autotune Choices Stats`` follows
    ``max_autotune_report_choices_stats``, and the per-GEMM
    ``AUTOTUNE mm(...)`` table follows ``autotune_num_choices_displayed``.
    Both default off.  An explicit ``TORCHINDUCTOR_*`` export is honoured
    so a debug session can restore the dumps without a code change.
    """
    displayed = os.environ.get("TORCHINDUCTOR_AUTOTUNE_NUM_CHOICES_DISPLAYED", "0")
    if displayed.lower() in ("none", "all"):
        n_displayed: int | None = None
    else:
        n_displayed = int(displayed)
    return {
        "max_autotune_report_choices_stats": (
            os.environ.get("TORCHINDUCTOR_MAX_AUTOTUNE_REPORT_CHOICES_STATS", "0")
            == "1"
        ),
        "autotune_num_choices_displayed": n_displayed,
    }


def apply_global_compile_patches() -> None:
    """Apply every process-global PyTorch adjustment the compile path needs.

    The adjustments are mutually independent and individually idempotent.
    Invoke this function before the first Dynamo or Inductor compilation in
    each entry path; repeated calls from independent compile paths are safe.
    The symbolic-divisibility repair is applied only on releases where the
    regression exists.
    """
    # The environment governs the first import. The live settings also
    # cover a compiler initialized by another library in this process.
    os.environ.setdefault("TORCHINDUCTOR_MAX_AUTOTUNE_REPORT_CHOICES_STATS", "0")
    os.environ.setdefault("TORCHINDUCTOR_AUTOTUNE_NUM_CHOICES_DISPLAYED", "0")
    os.environ.setdefault("TRITON_PRINT_AUTOTUNING", "0")
    from torch._inductor import config as inductor_config

    for key, value in _inductor_autotune_log_options().items():
        setattr(inductor_config, key, value)

    # Each compiled region lies inside a DDP model. Splitting that region
    # again at DDP bucket boundaries can expose symbolic integer outputs
    # to AOTAutograd (pytorch/pytorch#134182).
    import torch._dynamo.config as dynamo_config

    dynamo_config.optimize_ddp = False
    # Cutoff-specific edge compaction carries data-dependent leading sizes.
    dynamo_config.capture_dynamic_output_shape_ops = True

    patch_inductor_force_int64_indexing()
    patch_inductor_stable_sort_fallback()
    patch_inductor_reduction_reloads()

    if int(os.environ.get("DP_TUNE_TRAIN", "0") or "0") >= 2:
        patch_inductor_autotune_benchmark_tolerance()

    if _torch_release() in _DIVISIBILITY_REGRESSION_TORCH:
        patch_inductor_symbolic_divisibility()


def _codegen_int_array_var(
    self: CppWrapperCpu,
    int_array: str,
    writeline: Callable[[str], None],
    known_statically: bool = False,
    graph: object | None = None,
) -> str:
    # Bound methods of the same writer compare equal across attribute lookups.
    # Retaining the callable also prevents two temporary writers from aliasing.
    key = (int_array, writeline, known_statically, id(graph))
    cache = self.codegen_int_array_var_cache
    if key not in cache:
        cache[key] = self._codegen_int_array_var_impl(
            int_array, writeline, known_statically
        )
    return cache[key]


def patch_aoti_int_array_cache() -> None:
    """Scope C++ size/stride declarations to their output writer on PyTorch 2.10-2.12.

    Inductor keys this cache on the id of a temporary bound method. Python
    may reuse that id for a different buffer, leaving generated C++ with a
    reference to an array declared in another scope (pytorch/pytorch#178147).
    CPU and CUDA AOTI wrappers share the declaration emitter.
    """
    if (2, 10) <= _torch_release() < (2, 13):
        from torch._inductor.codegen.cpp_wrapper_cpu import (
            CppWrapperCpu,
        )

        CppWrapperCpu.codegen_int_array_var = _codegen_int_array_var


def patch_inductor_reduction_reloads() -> None:
    """Order cross-warp transfers between loops of a fused Triton kernel.

    Inductor invalidates loop-local stores when it closes a reduction loop.
    A later load of such a buffer can use a different lane layout, even for
    identical logical indices. In a multi-warp block the consumer can then
    read the old contents before another warp has stored its result. The
    barrier belongs in the uniform kernel body between the two loops.
    """
    if _torch_release() != (2, 13) or not torch.cuda.is_available():
        return

    from torch._inductor.codegen.triton import (
        TritonKernel,
    )
    from torch.compiler import config as compiler_config

    # The kernel class is process-wide, but the FX cache tag is context-local.
    # A cache hit bypasses codegen and can restore unsynchronized kernels.
    suffix = ":deepmd-sync-reduction-reloads"
    if suffix not in compiler_config.cache_key_tag:
        compiler_config.cache_key_tag += suffix
    if getattr(TritonKernel, "_dp_sync_reloads", False):
        return
    load = TritonKernel.load

    @wraps(load)
    def synchronized_load(self: Any, name: str, index: Any) -> Any:
        if name in self.cse.invalidated_stores:
            self.body.writeline("tl.debug_barrier()")
        return load(self, name, index)

    TritonKernel.load = synchronized_load
    TritonKernel._dp_sync_reloads = True


def patch_inductor_force_int64_indexing() -> None:
    """Force Inductor to emit int64 tensor indexing in every compiled kernel.

    Inductor infers index width from the small example shapes used for
    symbolic tracing. Runtime edge and node counts can grow until a flat
    index into a tensor of shape (E, D, D, C) exceeds the int32 range.
    Wide indices keep those addresses valid independently of the trace.
    """
    try:
        from torch._inductor.codegen.simd import (
            SIMDScheduling,
        )
    except ImportError:
        return

    if getattr(SIMDScheduling, "_dp_force_int64_patched", False):
        return

    # ``can_use_32bit_indexing`` gates int32 selection; returning ``False``
    # forces int64 indexing in every generated kernel.
    SIMDScheduling.can_use_32bit_indexing = staticmethod(lambda numel, buffers: False)
    SIMDScheduling._dp_force_int64_patched = True


def patch_inductor_stable_sort_fallback() -> None:
    """Lower every stable sort to the native ATen implementation.

    Persistent Triton reductions are disabled by the compiler contract, so a
    Triton sort never runs; its lowering nevertheless checks an int16
    eligibility bound first, and a data-dependent size that passes through it
    (the compact edge count of a per-block cutoff) inherits the bound of
    32766 elements, which a later ``nonzero`` then enforces. Routing stable
    sorts to the native fallback keeps those sizes unbounded. A PyTorch release
    without ``lowering.sort_fallback`` keeps its own lowering.
    """
    from torch._inductor import (
        lowering,
    )

    sort_fallback = getattr(lowering, "sort_fallback", None)
    if sort_fallback is None:
        return
    lowering.lowerings[torch.ops.aten.sort.stable] = sort_fallback


def patch_inductor_autotune_benchmark_tolerance() -> None:
    """Treat a ``TypeError`` from a GEMM autotune benchmark as a lost choice.

    ``AlgorithmSelectorCache.benchmark_choices`` already skips candidates that
    fail with compile or runtime errors, but a ``TypeError`` escapes and aborts
    the whole compilation.  On PyTorch 2.13 with ``cpp_wrapper`` enabled, the
    in-process benchmark of some Triton matmul templates assembles one more
    positional argument than the generated launcher accepts
    (``'stream' must be passed as a keyword argument``), which is exactly such
    a ``TypeError``.  The candidate is unusable either way; scoring it as
    infinitely slow lets autotuning proceed with the remaining choices
    (including the cuBLAS fallback) instead of failing the step.
    """
    try:
        from torch._inductor.select_algorithm import (
            AlgorithmSelectorCache,
        )
    except ImportError:
        return

    if getattr(AlgorithmSelectorCache, "_dp_benchmark_tolerance_patched", False):
        return

    original = AlgorithmSelectorCache.benchmark_choice.__func__

    @classmethod  # type: ignore[misc]
    def tolerant_benchmark_choice(cls: type, choice: Any, autotune_args: Any) -> float:
        try:
            return original(cls, choice, autotune_args)
        except TypeError as err:
            log.warning(
                "Skipping autotune choice %s: benchmark harness raised %s",
                getattr(choice, "name", choice),
                err,
            )
            return float("inf")

    AlgorithmSelectorCache.benchmark_choice = tolerant_benchmark_choice
    AlgorithmSelectorCache._dp_benchmark_tolerance_patched = True


def build_inductor_compile_options(*, inference: bool = False) -> dict[str, Any]:
    """Return the conservative Inductor options used to lower the dynamic graph.

    The option set disables every Inductor and Triton feature that has
    misbehaved on the combination of data-dependent edge counts and a
    second-order autograd graph -- most visibly the oversized fused Triton
    reduction kernels that fail ``make_ttgir`` (``PassManager::run failed``) on
    some GPU/Triton combinations. It also gives every generated kernel output
    buffers separate from its inputs, without which Triton 3.7.1 can compute a
    reduction wrongly. Options absent from the running PyTorch's configuration
    registry are dropped so the returned dictionary stays valid across
    releases.

    Parameters
    ----------
    inference : bool
        Whether the options lower an inference graph (the ``make_fx`` +
        ``aot_module_simplified`` path and the AOTInductor freeze) rather
        than the ``torch.compile`` training graph.  Inference graphs enter
        Inductor with hint-less data-dependent symbols, which breaks the
        peak-memory reordering pass. Training graphs have size hints from
        their first call. CPU graph training also disables reordering to
        preserve the dependencies of scatter reductions.

    Returns
    -------
    dict[str, Any]
        Keyword options accepted by ``torch.compile(options=...)`` and by
        ``torch._inductor.config.patch``.
    """
    fusion_size_value = os.environ.get("DP_FUSION_SIZE", "8")
    try:
        fusion_size = int(fusion_size_value)
    except ValueError as exc:
        raise ValueError(
            f"DP_FUSION_SIZE must be a positive integer, got {fusion_size_value!r}"
        ) from exc
    if fusion_size < 1:
        raise ValueError(
            f"DP_FUSION_SIZE must be a positive integer, got {fusion_size_value!r}"
        )

    compile_options: dict[str, Any] = {
        "max_autotune": False,
        **_inductor_autotune_log_options(),
        "shape_padding": True,
        "epilogue_fusion": False,
        "triton.cudagraphs": False,
        "max_fusion_size": fusion_size,
        "triton.persistent_reductions": False,
        # ``mix_order_reduction`` is defective under data-dependent symbolic
        # shapes on PyTorch 2.11 and earlier (pytorch/pytorch#174379, #178080,
        # #179494); the edge count is exactly that kind of shape.
        "triton.mix_order_reduction": False,
        # Constrain every generated kernel to a 1D launch grid. The default
        # 2D/3D tiling can place the data-dependent edge or node axis on the y
        # or z launch dimension, whose limit is 65535; a larger axis then
        # launches an out-of-range grid that surfaces as a CUDA illegal memory
        # access. A 1D grid keeps that axis on the x dimension (limit 2**31-1).
        # The option is shared by the training and evaluation graphs.
        "triton.max_tiles": 1,
        # Inductor can generate a reduction kernel that loads an input inside
        # its reduction loop and stores a result over that input in the same
        # iteration. Where the tuned configuration launches more threads than
        # the block has elements, Triton 3.7.1 replicates the block across
        # warps: every copy loads, only the first copy stores, and no barrier
        # separates the loads of an iteration from that store, so a lagging
        # copy can load the stored value and the reduction comes out wrong
        # intermittently. The Inductor cache keeps the tuned configuration, so
        # every later process that loads the kernel from the cache can compute
        # the reduction wrongly as well. Separate output buffers leave no
        # kernel that stores over its own inputs.
        "inplace_buffers": False,
    }
    # The training levels enable a C++ launch wrapper and GEMM tuning
    # cumulatively. AOTInductor selects its deployment wrapper separately.
    tune_train = 0 if inference else int(os.environ.get("DP_TUNE_TRAIN", "0") or "0")
    if tune_train >= 1:
        compile_options["cpp_wrapper"] = True
        # Separate translation units bound compiler memory for large graphs.
        compile_options["cpp_wrapper_build_separate"] = True
    if tune_train >= 2:
        compile_options["max_autotune_gemm"] = True
    if inference:
        release = _torch_release()
        # A masked SIMD tail in a dynamic CPU scatter can accumulate forces
        # into the wrong rows or outside the output. Scalar tails preserve
        # full-width SIMD blocks and parallel loops.
        compile_options["cpp.enable_loop_tail_vec"] = False
        # PyTorch 2.11 CPU SIMD codegen can reuse a scatter's index array
        # in an earlier gather before its declaration, even without
        # horizontal fusion. Scalar codegen preserves the dynamic graph.
        if release == (2, 11):
            compile_options["cpp.simdlen"] = 1
        # Inference placeholders have no edge-count hints. Peak-memory
        # reordering then estimates zero bytes for dynamic buffers and can
        # extend the lifetimes of all forward and backward intermediates.
        compile_options["reorder_for_peak_memory"] = False
        # The few nodes and edges of a synthetic tracing sample would
        # otherwise keep large runtime CPU loops below the parallel threshold.
        under_lsan = os.environ.get("DP_GEN_UNDER_SANITIZER") == "lsan"
        # PyTorch 2.11 corrupts the process heap when its CPU backend lowers
        # the dynamic SeZM inference graph with forced parallel loops. Keeping
        # its default threshold and thread policy preserves the same graph
        # semantics without activating the defective codegen path.
        if under_lsan:
            # LeakSanitizer fails on the generated OpenMP force/virial
            # reductions, so its memory-safety fixtures use serial codegen.
            compile_options["cpp.dynamic_threads"] = False
            compile_options["cpp.threads"] = 1
        elif release != (2, 11):
            compile_options["cpp.min_chunk_size"] = 1
            # Resolve the thread count at run time instead of baking the
            # freezing host's into the generated code. A deployed artifact is
            # routinely loaded on a machine with a different core count, and
            # an artifact frozen under the DeePMD-kit thread defaults would
            # otherwise pin every parallel region to those.
            compile_options["cpp.dynamic_threads"] = True
    from torch._inductor import config as inductor_config

    valid_options = inductor_config.get_config_copy()
    return {
        key: value
        for key, value in compile_options.items()
        if key.replace("-", "_") in valid_options
    }


def patch_inductor_symbolic_divisibility() -> None:
    """Preserve exact symbolic factors during Inductor loop splitting.

    PyTorch 2.12 and 2.13 can leave an expression such as
    ``Mod(32*s + 64, s + 2)`` unevaluated. The scheduler then rejects
    a valid split of a padded atom axis into feature blocks. SymPy's
    native modulo factors the numerator. An additional split is valid
    only when the remainder is provably zero.
    """
    try:
        import sympy
        from torch._inductor.sizevars import (
            SizeVarAllocator,
        )
    except ImportError:
        return

    if getattr(SizeVarAllocator, "_dp_divisibility_patched", False):
        return

    original_known_multiple_of = getattr(
        SizeVarAllocator,
        "statically_known_multiple_of",
        None,
    )
    if not callable(original_known_multiple_of):
        return

    def statically_known_multiple_of(
        self: Any, numerator: Any, denominator: Any
    ) -> bool:
        if original_known_multiple_of(self, numerator, denominator):
            return True
        # Integer denominators use the structural divisibility path introduced
        # in 2.12, which is unaffected by the regression and needs no retry.
        if isinstance(denominator, (int, sympy.Integer)):
            return False
        try:
            num = sympy.sympify(numerator)
            den = sympy.sympify(denominator)
            # The bound mirrors Inductor's own guard against the cost of
            # symbolic evaluation on expressions with many free symbols.
            if len(num.free_symbols) > 20:
                return False
            # sympy's modulo factors the numerator, so (32*s + 64) % (s + 2)
            # reduces to 0 and the divisibility is proven.
            return bool(self.statically_known_true(sympy.Eq(num % den, 0)))
        except (ArithmeticError, TypeError, ValueError, NotImplementedError):
            return False

    statically_known_multiple_of.__doc__ = original_known_multiple_of.__doc__
    SizeVarAllocator.statically_known_multiple_of = statically_known_multiple_of
    SizeVarAllocator._dp_divisibility_patched = True
