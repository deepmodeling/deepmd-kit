# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inductor configuration for dynamic graph shapes and derivatives."""

from __future__ import (
    annotations,
)

import io
import json
import os
import threading
from contextlib import (
    contextmanager,
    nullcontext,
)
from functools import (
    cache,
    wraps,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from torch._inductor import (
    config,
)
from torch._inductor.custom_graph_pass import (
    CustomGraphPass,
    get_custom_graph_passes,
    get_hash_for_files,
)
from torch.fx.experimental import _config as symbolic_config

from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_GRID,
    PME_MESH,
)
from deepmd.execution.kernels.matching.registration import (
    lower_deployment_operators,
    torch_operators_only,
)
from deepmd.execution.runtime.torch_version import (
    TORCH_VERSION,
    torch,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.atomistic.quantities import (
        ModelOutputs,
    )
    from deepmd.execution.binding.entry import (
        Program,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )


_CODEGEN_LOCK = threading.RLock()


@contextmanager
def aoti_graph_layout_guards() -> Iterator[None]:
    """Keep symbolic dimensions valid during AOTI layout inference.

    Fake copy's overlap test and the view-stride calculation compare symbolic
    sizes to one. A layout that works for a nonsingleton dimension still works
    when it has only one element. A regular guard on the example can raise
    the node or frame minimum from one to two. Use PyTorch's size-oblivious
    boolean guard only for these two layout decisions. Bounds checks on the
    archive's inputs and all other shape guards stay active.
    """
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

    with _CODEGEN_LOCK:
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


# Reuse the thread-local patches across lazy compilations and cache hits.
_dynamic_outputs = torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
_independent_axes = symbolic_config.patch(use_duck_shape=False)


@contextmanager
def live_graph_tracing() -> Iterator[None]:
    """Capture cutoff compaction without tying unrelated axes by sample size.

    Node and edge counts can coincide with each other or a fixed state
    dimension on the first batch. Only graph operations constrain their sizes.
    """
    with _dynamic_outputs, _independent_axes:
        yield


class _DynamicGraphPass(CustomGraphPass):
    """Preserve index semantics across compilation and native execution.

    Inductor tests Triton sort eligibility before falling back to ATen.
    This can constrain the edge count to 32766 during symbolic tracing and
    invalidate a subsequent compaction on larger graphs.
    """

    def __init__(self, *, aoti: bool) -> None:
        self.aoti = aoti

    def __call__(self, graph: torch.fx.Graph) -> None:
        for node in graph.find_nodes(
            op="call_function", target=torch.ops.aten.sort.stable
        ):
            node.meta["should_fallback"] = True
        if self.aoti:
            # The slice pullback represents an open end by INT64_MAX.
            # Inductor cannot order this sentinel against an unbounded
            # product of symbolic dimensions. An omitted end selects the
            # same interval without requiring a bound on that product.
            for node in graph.find_nodes(
                op="call_function", target=torch.ops.aten.slice_scatter.default
            ):
                if len(node.args) > 4 and node.args[4] == torch.iinfo(torch.int64).max:
                    node.update_arg(4, None)
            # The native proxy counts scalar arguments in its generated call
            # but omits the implicit integer scale from the serialized schema.
            # An explicit floating unit preserves the index reduction and ABI.
            for node in graph.find_nodes(
                op="call_function", target=torch.ops.aten.index_add.default
            ):
                if "alpha" not in node.kwargs and node.meta["val"].is_floating_point():
                    node.update_kwarg("alpha", 1.0)

    def uuid(self) -> bytes:
        # The cache also depends on the indexing and reduction rules below.
        return get_hash_for_files((__file__,), extra="aoti" if self.aoti else "")


def _dynamic_graph() -> bool:
    """Identify the active lowering, including lazy backward compilations."""
    passes = get_custom_graph_passes(config.post_grad_custom_post_pass)
    return bool(passes) and isinstance(passes[-1], _DynamicGraphPass)


def configure_inductor(*, aoti: bool = False) -> dict[str, Any]:
    """Configure one graph, preserving unrelated compiler settings.

    Inductor applies these options to forward and backward graphs, including
    lazy recompilations. Code generation hooks delegate to the host
    implementation for other programs.
    """
    raw = "0" if aoti else os.environ.get("DP_TUNE_TRAIN", "0").strip()
    if raw not in ("0", "1", "2"):
        raise ValueError(f"DP_TUNE_TRAIN must be one of 0/1/2, got {raw!r}")
    with _CODEGEN_LOCK:
        _install_codegen()
    return _inductor_options(aoti, int(raw))


@cache
def _install_codegen() -> None:
    """Install device-specific compiler hooks once per process."""
    _force_int64_indexing()
    _symbolic_divisibility()
    if TORCH_VERSION.release[:2] == (2, 13):
        _tile_scatter()
    if torch.cuda.is_available():
        _synchronize_reloads()
        _save_compiled_cubins()


def _tile_scatter() -> None:
    """Apply the inner loop offset once for parallel CPU scatter stores.

    In PyTorch 2.13 the two-dimensional tile shifts an indirect store
    index before the vector kernel emits it. Parallel atomic additions
    emit the index through the tile's index expression, which already
    applies the shift. Passing the unshifted index to the vector kernel
    keeps each contribution in its original column.
    """
    from torch._inductor.codegen.cpp import (
        CppTile2DKernel,
        CppVecKernel,
    )

    store = CppTile2DKernel.store

    @wraps(store)
    def store_tile(
        self: Any, name: str, index: Any, value: Any, mode: str | None = None
    ) -> None:
        if (
            mode == "atomic_add"
            and (config.cpp.dynamic_threads or self.num_threads != 1)
            and _dynamic_graph()
            and not self.need_vec_transpose(self.rename_indexing(index))
        ):
            return CppVecKernel.store(self, name, index, value, mode)
        return store(self, name, index, value, mode)

    CppTile2DKernel.store = store_tile


def _synchronize_reloads() -> None:
    """Order cross-warp transfers between loops of a fused Triton kernel.

    Inductor invalidates loop-local stores when it closes a reduction loop.
    A later load of such a buffer can use a different lane layout, even for
    identical logical indices. In a multi-warp block the consumer can then
    read the old contents before another warp has stored its result. The
    barrier belongs in the uniform kernel body between the two loops.
    """
    from torch._inductor.codegen.triton import (
        TritonKernel,
    )

    load = TritonKernel.load

    @wraps(load)
    def synchronized_load(self: Any, name: str, index: Any) -> Any:
        if name in self.cse.invalidated_stores and _dynamic_graph():
            self.body.writeline("tl.debug_barrier()")
        return load(self, name, index)

    TritonKernel.load = synchronized_load


def _save_compiled_cubins() -> None:
    """Keep AOTInductor Triton autotuners on the CUBIN-saving path.

    CachingAutotuner caches ``_cached_launcher`` after its first launch and
    returns through that fast path on later calls without calling
    ``save_gpu_kernel()``. When compile-time autotuning runs in process,
    ``PyCodeCache`` reuses the same autotuner across AOTInductor
    compilations. If an intervening compilation reuses the per-graph kernel
    name in ``CudaKernelParamCache``, a later compilation either fails the
    wrapper signature check or packages the stale CUBIN. Disabling launcher
    caching when ``store_cubin`` is enabled leaves normal JIT launches
    untouched.
    """
    from torch._inductor.codecache import (
        PyCodeCache,
    )
    from torch._inductor.runtime.triton_heuristics import (
        CachingAutotuner,
    )

    init = CachingAutotuner.__init__

    @wraps(init)
    def init_autotuner(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        if self.inductor_meta.get("store_cubin") and hasattr(self, "_cache_eligible"):
            self._cache_eligible = False

    CachingAutotuner.__init__ = init_autotuner
    for module in list(PyCodeCache.modules):
        for value in vars(module).values():
            if not (
                isinstance(value, CachingAutotuner)
                and value.inductor_meta.get("store_cubin")
            ):
                continue
            if hasattr(value, "_cache_eligible"):
                value._cache_eligible = False
            if hasattr(value, "_cached_launcher"):
                value._cached_launcher = None


def _force_int64_indexing() -> None:
    """Keep dynamic graph indices wide in generated kernels.

    Inductor infers index width from the small example shapes used for
    symbolic tracing. Runtime edge and node counts can grow until a flat
    index into a tensor of shape (E, D, D, C) exceeds the int32 range.
    Wide indices keep those addresses valid independently of the trace.
    """
    from torch._inductor.codegen.simd import (
        SIMDScheduling,
    )

    original = SIMDScheduling.can_use_32bit_indexing

    @wraps(original)
    def can_use_32bit_indexing(numel: Any, buffers: Any) -> bool:
        return not _dynamic_graph() and original(numel, buffers)

    SIMDScheduling.can_use_32bit_indexing = staticmethod(can_use_32bit_indexing)


def _inductor_options(aoti: bool, tune_train: int) -> dict[str, Any]:
    """Return supported Inductor options for dynamic node and edge counts."""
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
        "post_grad_custom_post_pass": (
            *get_custom_graph_passes(config.post_grad_custom_post_pass),
            _DynamicGraphPass(aoti=aoti),
        ),
        "shape_padding": True,
        "epilogue_fusion": False,
        "triton.cudagraphs": False,
        "max_fusion_size": fusion_size,
        # Second-order derivative graphs can fuse reductions into kernels
        # too large for Triton to lower to GPU IR.
        "triton.persistent_reductions": False,
        # Keep reductions over data-dependent edge counts in separate
        # kernels when they traverse the same tensor in different orders.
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
    if tune_train >= 1:
        compile_options["cpp_wrapper"] = True
        # Separate translation units bound compiler memory for large graphs.
        compile_options["cpp_wrapper_build_separate"] = True
    if tune_train == 2:
        compile_options["max_autotune_gemm"] = True
    if aoti:
        # A masked SIMD tail in a dynamic CPU scatter can accumulate forces
        # into the wrong rows or outside the output. Scalar tails preserve
        # full-width SIMD blocks and parallel loops.
        compile_options["cpp.enable_loop_tail_vec"] = False
        # Export placeholders have no edge-count hints. Peak-memory
        # reordering then estimates zero bytes for dynamic buffers and can
        # extend the lifetimes of all forward and backward intermediates.
        compile_options["reorder_for_peak_memory"] = False
        if os.environ.get("DP_GEN_UNDER_SANITIZER") == "lsan":
            # LeakSanitizer fails on the generated OpenMP force/virial
            # reductions, so its memory-safety fixtures use serial codegen.
            compile_options["cpp.dynamic_threads"] = False
            compile_options["cpp.threads"] = 1
        else:
            # Small synthetic samples must not make larger deployment
            # workloads fall below the parallel threshold.
            compile_options["cpp.min_chunk_size"] = 1
            # Resolve the thread count at run time instead of baking the
            # freezing host's into the generated code. A deployed artifact is
            # routinely loaded on a machine with a different core count, and
            # an artifact frozen under the DeePMD-kit thread defaults would
            # otherwise pin every parallel region to those.
            compile_options["cpp.dynamic_threads"] = True
    return compile_options


def _symbolic_divisibility() -> None:
    """Preserve exact symbolic factors during Inductor loop splitting.

    Inductor can leave an expression such as
    ``Mod(32*s + 64, s + 2)`` unevaluated. The scheduler then rejects
    a valid split of a padded atom axis into feature blocks. SymPy's
    native modulo factors the numerator. An additional split is valid
    only when the remainder is provably zero.
    """
    import sympy
    from torch._inductor.sizevars import (
        SizeVarAllocator,
    )

    original_known_multiple_of = SizeVarAllocator.statically_known_multiple_of

    def statically_known_multiple_of(
        self: Any, numerator: Any, denominator: Any
    ) -> bool:
        if original_known_multiple_of(self, numerator, denominator):
            return True
        # Integer denominators already use structural divisibility.
        if isinstance(denominator, (int, sympy.Integer)) or not _dynamic_graph():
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


def _used_state(model: torch.nn.Module, graph: torch.fx.GraphModule) -> frozenset[str]:
    """Identify the persistent tensor storage feeding a realized result."""
    if not isinstance(model, torch.nn.Module):
        return frozenset()
    live = set()
    storage = set()
    for node in reversed(graph.graph.nodes):
        if node.op != "output" and node not in live:
            continue
        live.update(node.all_input_nodes)
        if node.op == "get_attr":
            value = getattr(graph, node.target)
            if isinstance(value, torch.Tensor):
                storage.add(value.data_ptr())
    return frozenset(
        name
        for name, tensor in model.state_dict().items()
        if isinstance(tensor, torch.Tensor) and tensor.data_ptr() in storage
    )


def _dependencies(graph: torch.fx.GraphModule, evaluate: Evaluator) -> tuple[str, ...]:
    """Retain only the bound native dependencies of the exported calculation."""
    operators = {}
    for module in graph.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            op = node.target
            if not isinstance(op, torch._ops.OpOverload):
                continue
            if op.namespace in ("aten", "prim", "prims"):
                continue
            name = op.__name__.removesuffix(".default")
            if op.namespace == "deepmd" and name in evaluate.operators:
                operators[name] = None
            elif not (
                evaluate.target.layout == "domain"
                and op.namespace == "deepmd_domain"
                and name
                in (
                    "read_rows",
                    "add_to_owners",
                    "frame_sum",
                    "read_sources",
                    "add_sources",
                )
            ):
                raise ValueError(f"Unsupported deployment operator {op}")
    return tuple(operators)


def input_metadata(
    names: tuple[str, ...],
    inputs: tuple[torch.Tensor, ...],
    *,
    neighbor_slots: tuple[int, ...] | None = None,
) -> dict[str, str]:
    """Record the ordered tensor signature and any physical slot allocation."""
    signature = [
        (name, str(value.dtype).removeprefix("torch."))
        for name, value in zip(names, inputs, strict=True)
    ]
    metadata = {"DEEPMD_INPUT_SIGNATURE": json.dumps(signature, separators=(",", ":"))}
    if neighbor_slots is not None:
        metadata["DEEPMD_NEIGHBOR_SLOTS"] = json.dumps(
            neighbor_slots, separators=(",", ":")
        )
    return metadata


def compile_program(
    calculate: Callable[..., dict[str, torch.Tensor]],
    inputs: tuple[torch.Tensor, ...],
    shapes: tuple[dict[int, torch.export.Dim], ...],
    evaluate: Evaluator,
    *,
    input_names: tuple[str, ...],
    check: AtomicFrames,
    reference: ModelOutputs,
    fixed: tuple[int, int] | None,
    neighbors: tuple[torch.Tensor, ...],
) -> Program:
    """Generate the remaining tensor calculation for one deployment entry.

    The function includes the selected physical derivatives and keeps
    installed calls opaque. Inputs give positional order, dtype, device,
    strides and aliasing. Shapes identify shared dynamic dimensions.
    The isolated model supplies frozen state. Independent frames, optional
    neighbor rows and reference outputs accompany the executable to the
    publication check. A generator must return all operator dependencies.
    """
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    from deepmd.execution.binding.entry import (
        Program,
    )

    # Trace and lower with the same symbolic shape semantics. Otherwise
    # Inductor raises valid zero and singleton input bounds to two.
    dimensions = symbolic_config.patch(backed_size_oblivious=True, use_duck_shape=False)
    with torch_operators_only(evaluate.operators), dimensions:
        traced = make_fx(
            calculate, tracing_mode="symbolic", _allow_non_fake_inputs=True
        )(*inputs)
        lower_deployment_operators(traced, evaluate.operators)
        exported = torch.export.export(
            traced,
            inputs,
            dynamic_shapes=shapes,
            strict=False,
            prefer_deferred_runtime_asserts_over_guards=True,
        )
    operators = _dependencies(exported.graph_module, evaluate)
    options = configure_inductor(aoti=True)
    options["aot_inductor.metadata"] = input_metadata(
        input_names, inputs, neighbor_slots=evaluate.neighbor_slots
    )
    # The uniform frame width is a symbolic fill value. Inductor's cumsum
    # rewrite assumes the fill is a literal when forming the frame offsets.
    options["pattern_matcher"] = False
    if evaluate.target.device.type == "cuda":
        # Tune with the actual graph inputs during AOT compilation. Synthetic
        # per-kernel inputs break the relation between offsets and edge rows.
        options["triton.autotune_at_compile_time"] = False
        width = shapes[0][1]
        if evaluate.computation.neighborhood is None and width.min == 1:
            # Whole-frame reductions can fuse with pointwise input checks.
            # If Inductor then flattens the checks, it cannot split the
            # product frames * width into two loops when width may equal one.
            # Merge loops before testing fusion against the reduction axes.
            options["loop_ordering_after_fusion"] = False
        if check.pbc and K_GRID in evaluate.computation.topologies:
            # The cutoff sphere needs individually rounded products.
            # Triton must fuse only the explicit multiply-adds in the solve
            # and the per-frame projection.
            options["emulate_precision_casts"] = True
        if check.pbc and (not neighbors or PME_MESH in evaluate.computation.topologies):
            # Inductor multiplies estimates for the three lattice axes.
            # A PME group also has a dynamic frame count even with supplied
            # neighbors. At 8192 per axis the estimated grid exceeds CUDA
            # limits. Use the sample image span only as a scheduling hint.
            options["unbacked_symint_fallback"] = 3
    buffer = io.BytesIO()
    exchange = None
    transfers = nullcontext()
    if evaluate.target.layout == "domain":
        from deepmd.execution.exchange.domain import (
            SamplePartition,
            transport,
        )
        from deepmd.execution.exchange.rows import (
            exchange_rules,
        )

        exchange = exchange_rules(evaluate.request.outputs)
        # CUDA tuning executes the example, including layer exchanges.
        # Its final node is a single copy of the first owned node.
        total = inputs[0].shape[1]
        transfers = transport(SamplePartition(total - 1), total - 1, total)
    with torch.no_grad(), aoti_graph_layout_guards(), transfers, dimensions:
        torch._inductor.aoti_compile_and_package(
            exported, package_path=buffer, inductor_configs=options
        )
    return Program(
        buffer.getvalue(),
        check,
        reference,
        fixed,
        _used_state(evaluate.model, traced),
        evaluate.frame_requirements,
        evaluate.computation.type_map,
        evaluate.computation.cutoff,
        evaluate.computation.bounded_neighbors,
        layout=evaluate.target.layout,
        neighbor_slots=evaluate.neighbor_slots,
        neighbor_names=tuple(evaluate.neighbor_specs),
        neighbors=neighbors,
        exchange=exchange,
        remote_sources=evaluate.remote_sources,
        operators=operators,
        single_precision=evaluate.computation.single_precision_outputs,
        min_frame_size=evaluate.computation.min_frame_size,
        max_frame_size=evaluate.computation.max_frame_size,
    )
