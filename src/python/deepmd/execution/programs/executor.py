# SPDX-License-Identifier: LGPL-3.0-or-later
"""Execution and cache ownership for compiled PyTorch models."""

import logging
import time
from collections.abc import (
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
from deepmd.config.multi_task import (
    parse_shared_type,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    learned_atomic_models,
)
from deepmd.execution.graph import (
    GraphInputs,
)
from deepmd.execution.programs.compiler import (
    CompiledRegion,
    input_dtypes,
    pme_mesh_regime,
    trace_precision,
)
from deepmd.execution.programs.tracing import (
    GraphArguments,
    TaskBuffer,
    branch_buffer_paths,
    compile_graph,
    model_structure_key,
    task_buffer_values,
    task_buffers,
)
from deepmd.execution.programs.training import (
    CompileScope,
    TrainingPlan,
)
from deepmd.execution.runtime.precision import (
    hvp_method,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )

log = logging.getLogger(__name__)


class _TraceKey(NamedTuple):
    """Static decisions that specialize a symbolic derivative graph."""

    training: bool
    path: str
    request: frozenset[str] | None
    precision: tuple[torch.dtype | None, torch.dtype | None, str]
    device: torch.device
    method: str | None
    atomic_virial: bool
    input_dtypes: tuple[torch.dtype | None, ...]
    selection: tuple[int, bool] | None
    destination_sorted: bool
    input_precision: torch.dtype | None = None
    topologies: tuple[str, ...] = ()
    mesh_regime: str | None = None
    num_probes: int = 0


class ModelExecutor:
    """Compile task-local calls without registering parameters or model state.

    The original module determines the training mode. Compatible tasks share
    one dictionary of traces whose parameter objects are identical and whose
    branch-specific buffers are explicit inputs.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        task_key: str | None = None,
        compile_eval: bool = False,
        buffers: tuple[TaskBuffer, ...] | None = None,
        graphs: dict[_TraceKey, torch.nn.Module] | None = None,
    ) -> None:
        self.model = model
        self.compile_eval = compile_eval
        self._task_key = task_key
        self._task_buffers = task_buffers(model) if buffers is None else buffers
        self._graphs = BoundedCache() if graphs is None else graphs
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
        if scope is CompileScope.NONE:
            return None
        if self._subgraph is None:
            self._subgraph = CompiledRegion()
        return self._subgraph

    def compiled_graph_lower(
        self,
        inputs: GraphInputs,
        topologies: dict[str, "Topology"],
        probes: torch.Tensor | None,
        *,
        request: frozenset[str] | None = None,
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
        directions = probes
        if hessian_layout is not None:
            from deepmd.execution.geometry.hessian import (
                assemble_hessian,
                hessian_directions,
            )

            index, width = hessian_layout
            basis = next(
                hessian_directions(
                    index % width,
                    width,
                    graph.edge_vec.dtype,
                    block_size=None,
                )
            )
            directions = basis.unsqueeze(-1)
            path = "hessian"
        elif probes is not None:
            path = "hvp"
        arguments = GraphArguments(
            inputs.tensor_args(), topologies, n_global=n_global, directions=directions
        )
        selection = graph.selection
        key = _TraceKey(
            training=model.training,
            path=path,
            request=request,
            precision=trace_precision(graph.edge_vec.device),
            device=graph.edge_vec.device,
            method=hvp_method(),
            atomic_virial=do_atomic_virial,
            input_dtypes=input_dtypes(*arguments.data),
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
        if compiled_lower is None:
            mode = "train" if key.training else "eval"
            attributes = f"path={key.path}, mode={mode}, request={key.request}"
            if self._task_key is not None:
                attributes = f"task={self._task_key}, {attributes}"
            log.info(
                "Tracing and compiling the model (%s).",
                attributes,
                extra={"rank_scope": "all"},
            )
            started = time.perf_counter()
            compiled_lower = compile_graph(
                model,
                inputs,
                probes=probes,
                request=request,
                input_precision=input_precision,
                n_global=n_global,
                compute_hessian=hessian_layout is not None,
                do_atomic_virial=do_atomic_virial,
                topology_names=key.topologies,
                mesh_regime=key.mesh_regime,
                task_buffers=self._task_buffers,
            )
        else:
            started = None

        buffers = task_buffer_values(self._task_buffers)
        with live_graph_tracing, nullcontext() if model.training else torch.no_grad():
            result = compiled_lower(*arguments.tensor_args(buffers))
        if hessian_layout is not None:
            result["hessian"] = assemble_hessian(
                result["hessian"], index, graph.n_node.shape[0], width
            )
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
    """Report reduction-order sensitivity for each learned attention descriptor."""
    from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1DP

    for learned in learned_atomic_models(getattr(model, "atomic_model", None)):
        if not isinstance(learned.descriptor, DescrptDPA1DP):
            continue
        n_attn = learned.descriptor.get_numb_attn_layer()
        if n_attn > 0:
            log.warning(
                "Task %s uses %d attention layer%s. Parallel reductions can make "
                "compiled forces and gradients differ slightly from eager results. "
                "Set training.enable_compile to false to use eager execution.",
                task_key,
                n_attn,
                "" if n_attn == 1 else "s",
            )


def compile_tasks(
    models: Mapping[str, torch.nn.Module],
    plan: Mapping[str, TrainingPlan],
    *,
    compile_eval: bool,
    shared_links: dict[str, Any] | None,
) -> dict[str, ModelExecutor]:
    """Share traces across tasks with the same parameters and static lower."""
    scopes = {
        key: task.scope
        for key, task in plan.items()
        if compile_eval or task.scope is not CompileScope.NONE
    }
    if not scopes:
        return {}
    # Task-local regions receive parameters explicitly. Only whole-model
    # traces capture the descriptor, so only they require complete sharing.
    groups: dict[tuple[Any, ...], list[str]] = {}
    for task_key, scope in scopes.items():
        model = models[task_key]
        key = (id(model),)
        if compile_eval or scope is CompileScope.MODEL:
            _warn_compiled_attention(model, task_key)
            key = model_structure_key(model)
        groups.setdefault(key, []).append(task_key)

    for info in (shared_links or {}).values():
        for link in info["links"]:
            task_key = link["model_key"]
            if (
                task_key in scopes
                and (compile_eval or scopes[task_key] is CompileScope.MODEL)
                and parse_shared_type(link["shared_type"])[0] == "descriptor"
                and int(link["shared_level"]) > 0
            ):
                raise RuntimeError(
                    f"torch.compile is incompatible with partial descriptor "
                    f"sharing (task {task_key!r}, shared_level={link['shared_level']}). "
                    "Use shared_level=0 for all descriptors, "
                    "or set 'enable_compile: false'."
                )

    executors = {}
    for tasks in groups.values():
        paths = branch_buffer_paths(tuple(models[key] for key in tasks))
        caches: dict[tuple, dict[_TraceKey, torch.nn.Module]] = {}
        for task_key in tasks:
            buffers = task_buffers(models[task_key], paths)
            schema = tuple(
                (buf.path, value.shape, value.dtype, value.device)
                for buf, value in zip(buffers, task_buffer_values(buffers), strict=True)
            )
            executors[task_key] = ModelExecutor(
                models[task_key],
                task_key=task_key,
                compile_eval=compile_eval,
                buffers=buffers,
                graphs=caches.setdefault(schema, BoundedCache()),
            )
    return executors
