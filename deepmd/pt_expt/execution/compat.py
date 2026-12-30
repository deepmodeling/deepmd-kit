# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch ``torch.compile`` support for the deepmd backend.

The deepmd PyTorch backend traces selected compute functions with ``make_fx``
and lowers them through Inductor while preserving the second-order autograd
graph that force training requires. This module gathers the helpers that
support that pipeline together with the PyTorch defect workarounds it needs, so
the model code stays free of compiler plumbing.

The contents fall into two kinds:

* helpers and workarounds common to the supported releases -- trace-shape and
  trace-input preparation, per-task buffer promotion, FX graph repair, the
  Inductor option lockdown, and the process-global configuration; and
* a workaround for the Inductor symbolic-divisibility regression introduced in
  PyTorch 2.12, which must not be applied on 2.11.

Only the releases listed in :data:`SUPPORTED_COMPILE_TORCH` are permitted for
compilation (see :func:`check_compile_torch_version`).
"""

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
from packaging.version import (
    Version,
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

__all__ = [
    "AM_PREFIX",
    "FIT_PREFIX",
    "SUPPORTED_COMPILE_TORCH",
    "aoti_graph_layout_guards",
    "aoti_runtime_diagnostics",
    "apply_global_compile_patches",
    "build_inductor_compile_options",
    "build_make_fx_decompositions",
    "check_compile_torch_version",
    "get_task_buffer_names",
    "get_task_buffer_values",
    "is_prime",
    "next_safe_prime",
    "patch_aoti_int_array_cache",
    "patch_inductor_autotune_benchmark_tolerance",
    "patch_inductor_force_int64_indexing",
    "patch_inductor_reduction_reloads",
    "patch_inductor_stable_sort_fallback",
    "patch_inductor_symbolic_divisibility",
    "rebuild_graph_module",
    "relax_views_to_reshapes",
    "stop_gradient",
    "strip_saved_tensor_detach",
    "trace_pad_dim",
    "traced_output_keys",
    "use_tensor_shape_methods",
]


#: ``(major, minor)`` releases explicitly enabled for SeZM compilation after
#: validation. This runtime allowlist is not a record of which releases happen
#: to be installed in CI.
SUPPORTED_COMPILE_TORCH = ((2, 11), (2, 12), (2, 13))

#: Releases carrying the Inductor symbolic-divisibility regression repaired by
#: :func:`patch_inductor_symbolic_divisibility`. PyTorch 2.11 evaluates the
#: predicate correctly and must be left alone.
_DIVISIBILITY_REGRESSION_TORCH = ((2, 12), (2, 13))
_AOTI_LOCK = threading.RLock()


def _torch_release() -> tuple[int, int]:
    """Return the ``(major, minor)`` pair of the running PyTorch release.

    Returns
    -------
    tuple[int, int]
        The major and minor components, or ``(0, 0)`` when the version string
        carries fewer than two components and therefore matches no supported
        release.
    """
    release = Version(torch.__version__).release
    return (release[0], release[1]) if len(release) >= 2 else (0, 0)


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

    from deepmd.pt_expt.runtime.errors import (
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


# =============================================================================
# Common workarounds (every supported release)
# =============================================================================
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
    # Silence Inductor / Triton autotune console dumps.  GEMM autotune
    # writes two independent streams to stderr: ``Autotune Choices Stats``
    # (``max_autotune_report_choices_stats``) and the per-GEMM
    # ``AUTOTUNE mm(...)`` table (``autotune_num_choices_displayed``).
    # Both fields are bound when ``torch._inductor.config`` is first
    # imported, so an environment-only assignment after that import is
    # ignored.  ``setdefault`` covers a later first import and preserves
    # an explicit user override; the live-object write covers the
    # already-imported case that training actually hits.
    os.environ.setdefault("TORCHINDUCTOR_MAX_AUTOTUNE_REPORT_CHOICES_STATS", "0")
    os.environ.setdefault("TORCHINDUCTOR_AUTOTUNE_NUM_CHOICES_DISPLAYED", "0")
    os.environ.setdefault("TRITON_PRINT_AUTOTUNING", "0")
    from torch._inductor import config as inductor_config

    for key, value in _inductor_autotune_log_options().items():
        setattr(inductor_config, key, value)

    # Disable DDPOptimizer graph splitting globally.  The inner
    # ``torch.compile`` calls sit *inside* a DDP-wrapped model; DDPOptimizer
    # assumes it sees the *whole* model and splits the FX graph at DDP bucket
    # boundaries.  For an inner submodule that heuristic produces subgraphs
    # whose outputs include symbolic integers, which then crash aot_autograd
    # with ``'int' object has no attribute 'meta'``.
    # See https://github.com/pytorch/pytorch/issues/134182.  Turning the
    # optimizer off globally is safe because the compile region always owns its
    # own boundary and the surrounding DDP wrapper operates on the full model
    # call.
    import torch._dynamo.config as dynamo_config

    dynamo_config.optimize_ddp = False
    # Cutoff-specific edge compaction carries data-dependent leading sizes.
    dynamo_config.capture_dynamic_output_shape_ops = True

    # Force int64 tensor indexing in every compiled kernel.  Applies on all
    # supported PyTorch versions and is independent of runtime shapes.
    patch_inductor_force_int64_indexing()
    patch_inductor_stable_sort_fallback()
    patch_inductor_reduction_reloads()

    # Let GEMM autotuning survive a candidate whose benchmark harness is
    # broken; only the opt-in ``max_autotune_gemm`` (``DP_TUNE_TRAIN=2``)
    # runs those benchmarks.
    if int(os.environ.get("DP_TUNE_TRAIN", "0") or "0") >= 2:
        patch_inductor_autotune_benchmark_tolerance()

    # The symbolic-divisibility regression was introduced in PyTorch 2.12; the
    # 2.11 backend evaluates the same predicate correctly and must not be
    # patched.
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

    Inductor selects the index dtype from static size hints. The compiled
    ``core_compute`` graph is traced with the small placeholder shapes returned
    by :func:`next_safe_prime`, from which Inductor infers that the
    data-dependent edge and node axes fit in int32. At runtime those axes grow
    large enough that the flattened index of a tensor such as ``(E, D, D, C)``
    exceeds ``2**31`` and wraps to an out-of-range address, which surfaces
    asynchronously as a CUDA illegal memory access. Forcing int64 indexing
    removes this dependence on the trace-time size hints at the cost of a small
    amount of additional address arithmetic. The patch is idempotent and
    complements ``triton.max_tiles=1`` in :func:`build_inductor_compile_options`.
    """
    try:
        from torch._inductor.codegen.simd import (
            SIMDScheduling,
        )
    except Exception:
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
    except Exception:
        return

    if getattr(AlgorithmSelectorCache, "_dp_benchmark_tolerance_patched", False):
        return

    original = AlgorithmSelectorCache.benchmark_choice.__func__

    @classmethod  # type: ignore[misc]
    def tolerant_benchmark_choice(cls, choice, autotune_args) -> float:  # noqa: ANN001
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


def check_compile_torch_version() -> None:
    """Fail fast when ``torch.compile`` is requested on an unsupported PyTorch.

    Raises
    ------
    RuntimeError
        If the running PyTorch release is absent from
        :data:`SUPPORTED_COMPILE_TORCH`.
    """
    if _torch_release() not in SUPPORTED_COMPILE_TORCH:
        supported = ", ".join(
            f"{major}.{minor}.x" for major, minor in SUPPORTED_COMPILE_TORCH
        )
        raise RuntimeError(
            f"deepmd `torch.compile` support requires PyTorch {supported}; "
            f"found torch {torch.__version__}."
        )


def is_prime(n: int) -> bool:
    """Return True when ``n`` is a prime integer (``n >= 2``)."""
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0:
        return False
    k = 3
    while k * k <= n:
        if n % k == 0:
            return False
        k += 2
    return True


def forbidden_dims_from_model(
    model: torch.nn.Module,
    task_buf_vals: tuple[torch.Tensor, ...] = (),
) -> set[int]:
    """Prime-collision set for trace-dim selection.

    Collects every ``> 1`` dim of the model's parameters/buffers (so
    :func:`next_safe_prime` never aliases an internal dim like ``g2_dim`` /
    ``axis_neuron`` / ``attn_head`` without a hardcoded list), plus
    ``dim_fparam``/``dim_aparam`` and the task-buffer dimensions. Live model
    compilation and graph export add their own neighborhood and conditioning
    widths to this set.

    Parameters
    ----------
    model : torch.nn.Module
        The model whose parameter/buffer/conditioning dims to collect.
    task_buf_vals : tuple of torch.Tensor
        Per-task buffers promoted to FX placeholders (multi-task compiled
        training); their dims join the forbidden set.

    Returns
    -------
    set of int
        Every ``> 1`` dimension a trace-time size must not collide with.
    """
    forbidden: set[int] = {
        int(_d)
        for _src in (model.parameters(), model.buffers())
        for _p in _src
        for _d in _p.shape
        if _d > 1
    }
    for _getter_name in ("get_dim_fparam", "get_dim_aparam"):
        try:
            # resolve inside the try: a model without the accessor must fall
            # through the best-effort path, not raise during tuple building
            _dim = getattr(model, _getter_name)()
            if _dim > 1:
                forbidden.add(int(_dim))
        except Exception:
            pass  # best-effort: dim unavailable -> nothing to forbid
    for _tbv in task_buf_vals:
        for _d in _tbv.shape:
            if _d > 1:
                forbidden.add(int(_d))
    return forbidden


def next_safe_prime(start: int, forbidden: set[int]) -> int:
    """Return the smallest prime ``>= max(start, 5)`` not in ``forbidden``.

    Used by the ``make_fx`` symbolic-tracing path to choose collision-free
    trace-time sizes for ``nf``, ``nall`` and ``nloc``.  Primes ``>= 5``
    avoid every dim PyTorch specializes on (``1`` → broadcasting,
    ``2``/``3``/``9`` → Cartesian / virial / charge_spin literals baked
    into model code) and guarantee distinct values, which suppresses
    make_fx's duck-shape unification without needing the
    ``ShapeEnv(duck_shape=False)`` patch.
    """
    n = max(start, 5)
    while not is_prime(n) or n in forbidden:
        n += 1
    return n


def trace_pad_dim(t: torch.Tensor, dim: int, target: int) -> torch.Tensor:
    """Pad or trim ``t`` along ``dim`` so ``t.shape[dim] == target``.

    Padding duplicates the last slice along ``dim``; trimming drops
    trailing slices.  Used to coerce real-data trace inputs into the
    prime-numbered shapes chosen by :func:`next_safe_prime`.

    Duplicating the last slice preserves valid index values inside
    index-bearing tensors (``nlist`` neighbor indices, ``mapping``
    extended-to-local indices) because the duplicated row reuses the
    previously-valid row's values.  Trimming likewise never invalidates
    indices.

    The result is always contiguous, which matters as much as its shape.
    Trimming a non-leading dimension by slicing returns a view whose stride
    still encodes the *pre-trim* length; ``make_fx`` symbolic tracing records
    that stale stride as a free symbol, and duck-shaping then unifies it with
    any size symbol that happens to share the same trace-time value -- e.g. the
    trimmed ``atype`` stride (= the frame's ``nloc``) colliding with the edge
    count when both equal a ``next_safe_prime`` value. The compiled graph would
    then guard unrelated axes against one another and fail ``assert_size_stride``
    at runtime. Materializing a contiguous copy keeps the trace inputs' memory
    layout identical to the contiguous runtime inputs, so strides never carry a
    stale length into the symbol pool.
    """
    cur = int(t.shape[dim])
    if cur == target:
        return t
    if cur > target:
        sl: list[slice] = [slice(None)] * t.ndim
        sl[dim] = slice(None, target)
        return t[tuple(sl)].contiguous()
    sl = [slice(None)] * t.ndim
    sl[dim] = slice(-1, None)
    last = t[tuple(sl)]
    repeats = target - cur
    return torch.cat([t, *([last] * repeats)], dim=dim)


def traced_output_keys(traced: torch.fx.GraphModule) -> list[str]:
    """Read dictionary output keys from the static FX graph structure.

    Replaying a CPU-traced graph is not a valid way to inspect its output when
    the target archive contains CUDA-only custom operators. Their fake kernels
    make tracing and export device-independent, but their real dispatch remains
    CUDA-only. The output dictionary itself is static and preserved on the FX
    ``output`` node, so no execution is required.

    Parameters
    ----------
    traced : torch.fx.GraphModule
        The traced module whose output node carries the static dictionary.

    Returns
    -------
    list[str]
        Output keys in the insertion order recorded by FX.

    Raises
    ------
    RuntimeError
        If the graph does not contain exactly one output node.
    TypeError
        If the graph output is not a dictionary with string keys.
    """
    output_nodes = [node for node in traced.graph.nodes if node.op == "output"]
    if len(output_nodes) != 1:
        raise RuntimeError(f"Expected one FX output node, found {len(output_nodes)}")
    output = output_nodes[0].args[0]
    if not isinstance(output, dict) or not all(isinstance(key, str) for key in output):
        raise TypeError("The traced model must return a dictionary with string keys")
    return list(output)


def stop_gradient(value: torch.Tensor) -> torch.Tensor:
    """Keep an intentional differentiation boundary in a decomposed FX trace."""
    from torch.fx.experimental.proxy_tensor import (
        get_proxy_mode,
    )

    if get_proxy_mode() is None:
        return value.detach()
    # A traced backward contains both explicit stops and incidental detaches
    # of saved activations. Tag the former at their point of definition.
    with (
        torch.fx.traceback.preserve_node_meta(),
        torch.fx.traceback.annotate({"deepmd_stop_gradient": True}),
    ):
        return value.detach()


def strip_saved_tensor_detach(
    gm: torch.fx.GraphModule, *, remove_all: bool = False
) -> None:
    """Strip ``aten.detach`` nodes that ``make_fx`` inserts for saved tensors.

    When ``make_fx`` decomposes ``autograd.grad(..., create_graph=True)``,
    the autograd engine wraps every saved forward activation in a double-detach
    chain (e.g. ``tanh -> detach_A -> detach_B -> tanh_backward``).  These
    detach nodes block the second-order gradient path from the loss back to
    model parameters, causing incorrect parameter updates during force-loss
    training.

    With ``remove_all=False`` (default), user-explicit ``.detach()`` calls are
    preserved.  The make_fx-inserted and user-explicit detaches are
    distinguished by graph topology alone — no hard-coded op names — using
    three rules:

    * *Chain inner*: input is another detach node.
    * *Dead node*: no downstream users.
    * *Chain head*: *all* users are detach nodes.

    Any detach that does **not** match these rules is treated as user-explicit
    and left untouched.  This is the right behaviour for the SeZM model
    inference compile path, which contains legitimate user ``.detach()`` calls.

    With ``remove_all=True``, remove all unmarked detaches. Geometry leaves
    are supplied by the caller, and intentional stops inside a differentiable
    program are marked by :func:`stop_gradient`.
    """
    _DETACH = torch.ops.aten.detach.default

    def _is_detach(n: torch.fx.Node) -> bool:
        return n.op == "call_function" and n.target == _DETACH

    # Pass 1 classifies every detach against the original graph.  Erasing
    # nodes eagerly would let later classifications inspect a mutated
    # neighbourhood and misjudge the chain-interior / chain-head / dead
    # boundaries; the double-detach pattern in particular changes category
    # within a single erase.  Classifying first and mutating second keeps the
    # topology rules well defined.
    to_remove: list[torch.fx.Node] = []
    for node in gm.graph.nodes:
        if not _is_detach(node) or node.meta.get("custom", {}).get(
            "deepmd_stop_gradient"
        ):
            continue
        if remove_all:
            to_remove.append(node)
            continue
        input_node = node.args[0]
        users = list(node.users.keys())
        is_chain_inner = _is_detach(input_node)
        is_dead = len(users) == 0
        is_chain_head = len(users) > 0 and all(_is_detach(u) for u in users)
        if is_chain_inner or is_dead or is_chain_head:
            to_remove.append(node)

    # Pass 2 rewires and erases after classification is complete.
    # ``replace_all_uses_with`` forwards every consumer to the detach's input
    # and ``erase_node`` removes the now-dead detach, so the graph never holds
    # a partially redirected state.
    for node in to_remove:
        node.replace_all_uses_with(node.args[0])
        gm.graph.erase_node(node)

    gm.graph.lint()
    gm.recompile()


def rebuild_graph_module(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Return a fresh ``GraphModule`` whose node linked-list is newly allocated.

    After ``strip_saved_tensor_detach`` erases nodes via
    ``Graph.erase_node()``, the internal doubly-linked list may retain
    stale pointers to erased nodes.  When ``torch.compile`` later
    triggers dynamo re-tracing and iterates ``graph.nodes`` to read
    ``nd.meta`` (``output_graph.py:_create_proxy``), accessing these
    stale entries causes a segfault.

    Copying every node into a brand-new ``Graph`` builds a clean linked
    list from scratch, side-stepping the corruption entirely.
    """
    old_graph = gm.graph
    new_graph = torch.fx.Graph()
    # node_copy needs a mapper from old nodes to their copies in new_graph.
    val_map: dict[torch.fx.Node, torch.fx.Node] = {}
    for node in old_graph.nodes:
        val_map[node] = new_graph.node_copy(node, lambda n: val_map[n])
    new_graph.lint()
    new_gm = torch.fx.GraphModule(gm, new_graph)
    return new_gm


def relax_views_to_reshapes(gm: torch.fx.GraphModule) -> None:
    """Rewrite every ``aten.view`` in a ``make_fx`` graph to ``aten.reshape``.

    ``make_fx`` lowers ``Tensor.reshape`` to ``aten.view`` whenever the traced
    ``FakeTensor`` is view-compatible. The lowering is unsound when the fake
    stride differs from the eager stride -- a permuted tensor that ``FakeTensor``
    keeps strided while eager materializes contiguous -- since the baked
    ``aten.view`` is accepted during tracing yet rejected at runtime for
    incompatible size and stride. ``aten.reshape`` coincides with ``aten.view``
    on view-compatible strides (and is elided by Inductor in that case) and
    copies only when a view is impossible; the rewrite is therefore
    semantics-preserving and free on the fast path.

    Parameters
    ----------
    gm : torch.fx.GraphModule
        The ``make_fx`` graph to rewrite in place.
    """
    view = torch.ops.aten.view.default
    reshape = torch.ops.aten.reshape.default
    relaxed = False
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target is view:
            node.target = reshape
            relaxed = True
    if relaxed:
        gm.graph.lint()
        gm.recompile()


def use_tensor_shape_methods(gm: torch.fx.GraphModule) -> None:
    """Keep symbolic shape queries valid under Dynamo and vmap.

    Dynamo can specialize a size-one axis to a Python integer, which breaks
    the graph when it is returned by an ATen operator. The batching rules
    for a Cartesian Hessian also need the logical size of a tensor without
    its direction axis. Tensor methods support both representations, while
    ``aten.sym_size.int`` has no batching rule.
    """
    methods = {
        torch.ops.aten.sym_numel.default: "numel",
        torch.ops.aten.sym_size.int: "size",
    }
    replaced = False
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target in methods:
            node.op = "call_method"
            node.target = methods[node.target]
            replaced = True
    if replaced:
        gm.graph.lint()
        gm.recompile()


def build_make_fx_decompositions() -> dict[Any, Any]:
    """Return the operator decompositions required when tracing force graphs.

    ``make_fx`` materializes the first-order force ``autograd.grad`` into the
    forward FX graph before ``torch.compile`` differentiates that graph a
    second time for parameter gradients. Two ATen operators require explicit
    decomposition at trace time:

    * ``aten.silu_backward.default`` has no registered higher-order autograd
      formula; decomposing it into ``sigmoid`` and pointwise products makes the
      traced first derivative twice differentiable.
    * ``aten.sgn.default`` (emitted by ``aten.abs`` backward) queries concrete
      ``aten.size.default`` in its C++ backward formula, which forces symbolic
      node and edge dimensions to specialize to constants during AOTAutograd
      joint tracing. Decomposing it lowers real inputs to ``aten.sign.default``,
      whose backward preserves symbolic shapes.

    Returns
    -------
    dict[Any, Any]
        Mapping suitable for ``make_fx(..., decomposition_table=...)``.
    """
    from torch._decomp import (
        get_decompositions,
    )

    return get_decompositions(
        [
            torch.ops.aten.silu_backward.default,
            torch.ops.aten.sgn.default,
        ]
    )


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
    # ``DP_TUNE_TRAIN`` grades the compile-time investment of the training
    # graphs (cumulative levels; inference graphs ignore it, the AOTI export
    # path forces its own C++ wrapper):
    #   0  fast compilation, the default.
    #   1  ``cpp_wrapper``: replaces the generated Python wrapper that
    #      launches the compiled graph's kernels with a compiled C++ wrapper.
    #      A step launches thousands of kernels, and the Python dispatch
    #      overhead leaves the GPU idle most of the step on small
    #      configurations (8-15% of the training step there, ~1% on the wide
    #      shapes).  Validated for numerical parity and under multi-batch
    #      dynamic shapes; it does not widen kernel fusion.
    #   2  additionally ``max_autotune_gemm``: benchmarks Triton matmul
    #      templates against the cuBLAS call for every GEMM in the graph.
    #      The benchmarking dominates compile time (tens of minutes on the
    #      large configurations), while its historical gains -- the batched
    #      weight-gradient contractions that an old cuBLAS served at
    #      percent-level efficiency -- are now covered by the split-K
    #      algorithms of cuBLAS >= 13.6 and by the dedicated cublasLt path
    #      of the CUDA value-path operators, leaving single-digit percent on
    #      the narrow shapes.  A defective candidate raised during
    #      benchmarking is skipped, not fatal (see
    #      ``patch_inductor_autotune_benchmark_tolerance``); on a distributed
    #      job the trainer compiles before the first collective (see
    #      ``_precompile_outside_collectives``), so the benchmarking variance
    #      cannot trip the NCCL watchdog.
    tune_train = 0
    if not inference:
        tune_train = int(os.environ.get("DP_TUNE_TRAIN", "0") or "0")
    if tune_train >= 1:
        compile_options["cpp_wrapper"] = True
        # Compile the entry (the tens-of-thousands-of-lines launch sequence)
        # and the kernels as separate translation units, the entry at O1:
        # measured 18 -> 11 minutes of compile time on the two-layer Pro
        # graph with a step-time difference inside noise (99.19 vs 99.22 ms).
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
        # The peak-memory reordering pass sizes buffers through
        # ``sizevars.size_hint(numel, fallback=0)``.  The inference graph is
        # lowered from ``make_fx`` fake placeholders whose edge-count symbols
        # carry no hint, so every dynamically shaped buffer is costed as zero
        # bytes, the candidate orders become indistinguishable to the cost
        # model, and the pass rewrites the schedule into an order that hoists
        # the dynamic allocations to the head of the generated ``call()`` --
        # all forward/backward intermediates then coexist, more than doubling
        # peak memory on the SeZM inference graph. Training through Dynamo
        # can use real size hints from the first call.
        compile_options["reorder_for_peak_memory"] = False
        # The C++ backend parallelizes a loop only when its size hint reaches
        # ``cpp.min_chunk_size`` elements per thread. An inference graph is
        # traced on a synthetic system of a few dozen atoms, so every loop over
        # the node or edge axis carries that hint no matter how large the
        # deployed system is, and the default threshold leaves the whole graph
        # serial: a 4096-atom DPA4C step measures 1.27 s against 0.11 s once
        # the loops are parallel. The axes this threshold guards are always
        # system sized at run time, so the guard is removed rather than
        # retuned.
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
    try:
        from torch._inductor import config as inductor_config

        valid_options = inductor_config.get_config_copy()
        compile_options = {
            key: value
            for key, value in compile_options.items()
            if key.replace("-", "_") in valid_options
        }
    except Exception:
        # Older/future PyTorch builds may not expose the config registry.
        # In that case keep the curated option set and let torch.compile
        # surface any real backend error.
        pass
    return compile_options


# Prefix namespace for promoted per-task buffer names.
AM_PREFIX = "am/"
FIT_PREFIX = "fit/"


def get_task_buffer_names(model: Any) -> tuple[str, ...]:
    """Return the ordered names of per-task buffers to promote as FX placeholders.

    ``model`` is any deepmd model exposing ``atomic_model`` and
    ``atomic_model.fitting_net``.  Promoting these buffers as explicit graph
    inputs lets one compiled graph stay correct across tasks that differ only
    in their values.  Always promotes:

    * ``out_bias``, ``out_std`` on ``atomic_model`` -- may be replaced
      out-of-place by ``model_change_out_bias``, so the compiled graph must
      never bake them as constants.
    * ``bias_atom_e`` on the fitting net -- task-specific per-type bias that
      differs across tasks after ``share_params``.
    * ``case_embd`` on the fitting net -- task-identity vector used for
      multi-task case conditioning.
    """
    names: list[str] = []
    atomic_model = model.atomic_model
    fitting = atomic_model.fitting_net
    for bname in ("out_bias", "out_std"):
        if atomic_model._buffers.get(bname) is not None:
            names.append(AM_PREFIX + bname)
    for bname in ("bias_atom_e", "case_embd"):
        if fitting._buffers.get(bname) is not None:
            names.append(FIT_PREFIX + bname)
    return tuple(names)


def get_task_buffer_values(
    model: Any,
    names: tuple[str, ...],
) -> tuple[torch.Tensor, ...]:
    """Return the current tensor values for the given promoted-buffer names."""
    if not names:
        return ()
    atomic_model = model.atomic_model
    fitting = atomic_model.fitting_net
    vals: list[torch.Tensor] = []
    for name in names:
        if name.startswith(AM_PREFIX):
            vals.append(atomic_model._buffers[name[len(AM_PREFIX) :]])
        elif name.startswith(FIT_PREFIX):
            vals.append(fitting._buffers[name[len(FIT_PREFIX) :]])
        else:
            raise ValueError(f"Unknown task-buffer name: {name}")
    return tuple(vals)


# =============================================================================
# Workarounds for PyTorch 2.12 and later
# =============================================================================
def patch_inductor_symbolic_divisibility() -> None:
    """Repair the Inductor symbolic-divisibility regression of PyTorch 2.12+.

    ``SizeVarAllocator.statically_known_multiple_of`` determines whether one
    symbolic size is an exact multiple of another. ``SIMDKernel`` consults it
    while splitting a fused iteration space into kernel groups and raises
    ``CantSplit`` whenever the test reports a non-multiple.

    PyTorch 2.11 evaluated the test with sympy's native modulo operator, which
    factors polynomials, so an expression such as ``(32*s + 64) % (s + 2)``
    reduces to ``0`` and the split proceeds. PyTorch 2.12 rewrote the helper
    and, for symbolic denominators, routes the test through Inductor's own
    ``Mod`` implementation, which does not factor; 2.13 retains that behaviour.
    ``Mod(32*s + 64, s + 2)`` therefore stays unevaluated, the test returns
    ``False``, and lowering aborts with::

        CantSplit: 32*s38 + 64 not divisible by s38 + 2

    Such ``c * (s + k)`` over ``(s + k)`` patterns arise whenever a padded axis
    is multiplied by a constant channel count, which is common in the compiled
    descriptor graph.

    The wrapper re-tests a symbolic denominator that the original rejects, this
    time with sympy's simplifying modulo. It reports a multiple only when sympy
    proves the remainder is identically zero, so it never asserts an unsound
    divisibility, and it leaves the 2.11 behaviour unchanged because the
    original test already succeeds there. A sentinel attribute on the class
    ensures the patch is installed at most once.
    """
    try:
        import sympy
        from torch._inductor.sizevars import (
            SizeVarAllocator,
        )
    except Exception:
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
        except Exception:
            return False

    statically_known_multiple_of.__doc__ = original_known_multiple_of.__doc__
    SizeVarAllocator.statically_known_multiple_of = statically_known_multiple_of
    SizeVarAllocator._dp_divisibility_patched = True
