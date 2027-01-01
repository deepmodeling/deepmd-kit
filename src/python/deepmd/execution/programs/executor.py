# SPDX-License-Identifier: LGPL-3.0-or-later
"""Execution and cache ownership for compiled PyTorch models."""

import logging
import time
from collections.abc import (
    Callable,
    Mapping,
)
from contextlib import (
    nullcontext,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import torch

from deepmd.cache import (
    BoundedCache,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    learned_atomic_models,
)
from deepmd.dpmodel.model.base_model import (
    model_output_kind,
)
from deepmd.execution.geometry.derivatives import (
    force_dtype,
)
from deepmd.execution.programs.compiler import (
    CompiledRegion,
    GraphCompiler,
    has_differentiable_input,
    input_signature,
    pme_mesh_regime,
    retain_saved_tensors,
    trace_precision,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
)
from deepmd.execution.programs.tracing import (
    GraphArguments,
    branch_state_paths,
    model_program,
    model_structure_key,
    needs_joint_trace,
    task_slots,
    task_values,
)
from deepmd.execution.programs.training import (
    CompileScope,
    TrainingPlan,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
    hvp_method,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.dpmodel.output_def import (
        OutputRequest,
    )

log = logging.getLogger(__name__)


class _TraceKey(NamedTuple):
    """Static decisions that specialize a symbolic derivative graph."""

    training: bool
    differentiable: bool
    path: str
    request: frozenset[str] | None
    fields: "OutputRequest | None"
    precision: tuple[torch.dtype | None, torch.dtype | None, str]
    device: torch.device
    method: str | None
    atomic_virial: bool
    signature: tuple[tuple[torch.dtype, bool] | None, ...]
    selection: tuple[int, bool] | None
    destination_sorted: bool
    input_precision: torch.dtype | None = None
    topologies: tuple[str, ...] = ()
    mesh_regime: str | None = None
    num_probes: int = 0


class ModelExecutor:
    """Compile task-local calls without registering parameters or model state.

    The original module determines the training mode. Compatible tasks share
    one dictionary of traces. The trainable weights are shared by identity,
    and task-specific frozen parameters and buffers are explicit inputs.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        task_key: str | None = None,
        scope: CompileScope = CompileScope.MODEL,
        compile_eval: bool = False,
        compiler: GraphCompiler | None = None,
        branch_paths: frozenset[str] = frozenset(),
    ) -> None:
        self.model = model
        self.scope = scope
        self.compile_eval = compile_eval
        self._task_key = task_key
        self._compiler = compiler
        self.joint = needs_joint_trace(model)
        self._slots = task_slots(model, joint=self.joint, branch_paths=branch_paths)
        self._graphs: BoundedCache[_TraceKey, Callable] = BoundedCache()
        self._subgraph: CompiledRegion | None = None

    def discard_training_graph(self) -> None:
        """Evict all training traces at a precision boundary, keeping evaluation."""
        if self._subgraph is not None:
            self._subgraph.clear()
        for key in tuple(self._graphs):
            if key.training:
                del self._graphs[key]

    def region(self, scope: CompileScope) -> CompiledRegion | None:
        """Share the differentiable region adjacent to a fused training kernel."""
        if scope is CompileScope.NONE or self.scope is CompileScope.NONE:
            return None
        if self._subgraph is None:
            self._subgraph = CompiledRegion(self._compiler)
        return self._subgraph

    def _differentiable(self, batch_args: tuple[torch.Tensor | None, ...]) -> bool:
        """Whether this call retains an outer autograd graph."""
        if not torch.is_grad_enabled():
            return False
        if self.model.training:
            return True
        return any(t is not None and t.requires_grad for t in batch_args)

    def uses_joint(
        self,
        inputs: GraphInputs,
        topologies: dict[str, "Topology"],
        probes: torch.Tensor | None,
        *,
        detach_topology_leaves: bool,
    ) -> bool:
        """Whether this call lowers through an explicit joint pullback."""
        if not self.joint or not torch.is_grad_enabled():
            return False
        if self.model.training:
            return True
        return has_differentiable_input(
            inputs.tensor_args(),
            topologies,
            probes,
            detach_topology_leaves=detach_topology_leaves,
        )

    def compiled_graph_lower(
        self,
        inputs: GraphInputs,
        topologies: dict[str, "Topology"],
        probes: torch.Tensor | None,
        *,
        request: frozenset[str] | None = None,
        fields: "OutputRequest | None" = None,
        hessian_layout: tuple[torch.Tensor, int] | None = None,
        do_atomic_virial: bool = False,
        input_precision: torch.dtype | None = None,
        n_global: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compile the graph once for each derivative contract and execution mode."""
        from deepmd.execution.programs.compat import (
            live_graph_tracing,
        )

        model = self.model
        graph = inputs.graph
        path = "neighbor-graph"
        if hessian_layout is not None:
            path = "hessian"
        elif probes is not None:
            path = "hvp"
        resolved = fields
        if topologies and resolved is None:
            resolved = model.atomic_output_def().request(
                request,
                model_output_kind(model),
                do_atomic_virial=do_atomic_virial,
                magnetic=inputs.spin is not None,
                second_derivatives=hessian_layout is not None or probes is not None,
            )
        detach_leaves = (
            resolved.spatial if topologies and resolved is not None else False
        )
        arguments = GraphArguments(
            inputs.tensor_args(),
            topologies,
            n_global=n_global,
            directions=probes,
            detach_topology_leaves=detach_leaves,
        )
        outer_grad = self._differentiable(arguments.data)
        use_joint = self.joint and outer_grad
        args = arguments.tensor_args(task_values(self._slots))
        selection = graph.selection
        higher_order = hessian_layout is not None or probes is not None
        if not higher_order and not model.training and outer_grad:
            if resolved is None:
                resolved = model.atomic_output_def().request(
                    request,
                    model_output_kind(model),
                    do_atomic_virial=do_atomic_virial,
                    magnetic=inputs.spin is not None,
                    second_derivatives=False,
                )
            higher_order = resolved.needs_derivatives
        precision_context = (
            MatmulPrecisionPolicy(
                enable_tf32=False,
                device=graph.edge_vec.device,
                eval_precision="highest",
            ).projected("exact")
            if higher_order
            else nullcontext()
        )
        with precision_context:
            key = _TraceKey(
                training=model.training,
                differentiable=outer_grad,
                path=path,
                request=request,
                fields=fields,
                precision=trace_precision(graph.edge_vec.device),
                device=graph.edge_vec.device,
                method=hvp_method(),
                atomic_virial=do_atomic_virial,
                signature=input_signature(*args, grad_enabled=outer_grad),
                destination_sorted=graph.destination_sorted,
                selection=(selection.limit, selection.preserve_holes)
                if selection is not None
                else None,
                input_precision=input_precision,
                topologies=tuple(topologies),
                mesh_regime=pme_mesh_regime(topologies),
                num_probes=0 if probes is None else probes.shape[-1],
            )
            compiled_lower = self._graphs.get(key)
            started = None
            if compiled_lower is None:
                mode = "train" if key.training else "eval"
                prefix = (
                    f"task={self._task_key}, " if self._task_key is not None else ""
                )
                attributes = (
                    f"{prefix}path={key.path}, mode={mode}, request={key.request}"
                )
                log.info(
                    "Tracing and compiling the model (%s).",
                    attributes,
                    extra={"rank_scope": "all"},
                )
                started = time.perf_counter()
                program = model_program(
                    model,
                    inputs,
                    probes=probes,
                    request=request,
                    fields=fields,
                    input_precision=input_precision,
                    n_global=n_global,
                    compute_hessian=hessian_layout is not None,
                    do_atomic_virial=do_atomic_virial,
                    topology_names=key.topologies,
                    mesh_regime=key.mesh_regime,
                    slots=self._slots,
                    joint=use_joint,
                )
                compiled_lower = program.compile(
                    self._compiler,
                    device=key.device,
                    training=outer_grad,
                    actual=args,
                )

            kwargs = (
                {}
                if hessian_layout is None
                else {
                    "node_index": hessian_layout[0],
                    "nf": graph.n_node.shape[0],
                    "nloc": hessian_layout[1],
                    "dtype": force_dtype(graph),
                }
            )
            with (
                live_graph_tracing,
                retain_saved_tensors if use_joint else nullcontext(),
                nullcontext() if outer_grad else torch.no_grad(),
            ):
                result = compiled_lower(*args, **kwargs)
            if started is not None:
                # Inductor compiles lazily. Publish the trace only after a successful
                # first invocation and include the queued device work in its timing.
                if key.device.type == "cuda":
                    torch.cuda.current_stream(key.device).synchronize()
                self._graphs[key] = compiled_lower
                log.info(
                    "Finished compiling (%s) in %.1f s.",
                    attributes,
                    time.perf_counter() - started,
                    extra={"rank_scope": "all"},
                )
        return result


def _warn_compiled_attention(model: torch.nn.Module, task_key: str) -> None:
    """Report attention reduction-order sensitivity once per task."""
    from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1DP

    for learned in learned_atomic_models(getattr(model, "atomic_model", None)):
        for leaf in learned.descriptor.iter_leaf_descriptors():
            if not isinstance(leaf, DescrptDPA1DP):
                continue
            n_attn = leaf.get_numb_attn_layer()
            if not n_attn:
                continue
            log.warning(
                "Task %s uses %d attention layer%s. Parallel reductions can make "
                "compiled forces and gradients differ slightly from eager results. "
                "Set training.enable_compile to false to use eager execution.",
                task_key,
                n_attn,
                "" if n_attn == 1 else "s",
            )
            return


def compile_tasks(
    models: Mapping[str, torch.nn.Module],
    plan: Mapping[str, TrainingPlan],
    *,
    compile_eval: bool,
    compiler: GraphCompiler | None = None,
) -> dict[str, ModelExecutor]:
    """Share compatible traces within a single binding of the FX compiler."""
    scopes = {
        key: task.scope
        for key, task in plan.items()
        if compile_eval or task.scope is not CompileScope.NONE
    }
    if not scopes:
        return {}
    # Task-local regions receive parameters explicitly. Only whole-model
    # traces capture the trainable weights of the descriptor.
    groups: dict[tuple[Any, ...], list[str]] = {}
    for task_key, scope in scopes.items():
        model = models[task_key]
        key = (id(model),)
        if compile_eval or scope is CompileScope.MODEL:
            _warn_compiled_attention(model, task_key)
            key = model_structure_key(model)
        groups.setdefault(key, []).append(task_key)

    executors = {}
    for tasks in groups.values():
        paths = branch_state_paths(tuple(models[key] for key in tasks))
        caches: dict[tuple, BoundedCache[_TraceKey, Callable]] = {}
        for task_key in tasks:
            executor = ModelExecutor(
                models[task_key],
                task_key=task_key,
                scope=scopes[task_key],
                compile_eval=compile_eval,
                compiler=compiler,
                branch_paths=paths,
            )
            slots = executor._slots
            schema = tuple(
                (slot.path, value.shape, value.dtype, value.device)
                for slot, value in zip(slots, task_values(slots), strict=True)
            )
            executor._graphs = caches.setdefault(schema, executor._graphs)
            executors[task_key] = executor
    return executors
