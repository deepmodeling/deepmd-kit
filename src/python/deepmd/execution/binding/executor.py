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

from deepmd.dpmodel.composition.terms.linear import (
    learned_atomic_models,
)
from deepmd.execution.binding.tracing import (
    GraphArguments,
    model_program,
    model_structure_key,
    needs_joint_trace,
)
from deepmd.execution.compile.capture import (
    GraphCompiler,
    has_differentiable_input,
    input_signature,
    pme_mesh_regimes,
    retain_saved_tensors,
    trace_precision,
)
from deepmd.execution.compile.state import (
    branch_state_paths,
    slot_values,
    task_slots,
)
from deepmd.execution.geometry.frames import (
    GraphCall,
    GraphInputs,
)
from deepmd.execution.response.edges import (
    force_dtype,
)
from deepmd.execution.runtime.cache import (
    BoundedCache,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
    hvp_method,
    parameter_gradients_enabled,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.fitting.projection.site_outputs import (
        OutputRequest,
    )
    from deepmd.dpmodel.neighbor.topology.requirements import (
        Topology,
    )

log = logging.getLogger(__name__)


class _TraceKey(NamedTuple):
    """Static decisions that specialize a symbolic derivative graph."""

    training: bool
    differentiable: bool
    path: str
    request: frozenset[str] | None
    fields: "OutputRequest"
    precision: tuple[torch.dtype | None, torch.dtype | None, str, bool]
    device: torch.device
    method: str | None
    signature: tuple[tuple[torch.dtype, bool] | None, ...]
    selection: tuple[int, bool] | None
    destination_sorted: bool
    input_precision: torch.dtype | None = None
    topologies: tuple[str, ...] = ()
    mesh_regimes: tuple[str, ...] = ()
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
        compiler: GraphCompiler | None = None,
    ) -> None:
        self.model = model
        self._task_key: str | None = None
        self._compiler = compiler
        self.joint = needs_joint_trace(model)
        self._slots = task_slots(model, joint=self.joint)
        self._graphs: BoundedCache[_TraceKey, Callable] = BoundedCache()

    def discard_training_graph(self) -> None:
        """Evict all training traces at a precision boundary, keeping evaluation."""
        for key in tuple(self._graphs):
            if key.training:
                del self._graphs[key]

    def _differentiable(self, batch_args: tuple[torch.Tensor | None, ...]) -> bool:
        """Whether this call retains an outer autograd graph."""
        if not torch.is_grad_enabled():
            return False
        if self.model.training or parameter_gradients_enabled():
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
        if self.model.training or parameter_gradients_enabled():
            return True
        return has_differentiable_input(
            inputs.tensor_args(),
            topologies,
            probes,
            detach_topology_leaves=detach_topology_leaves,
        )

    def evaluate(
        self,
        call: GraphCall,
        inputs: GraphInputs,
        topologies: dict[str, "Topology"],
        probes: torch.Tensor | None,
        *,
        hessian_layout: tuple[torch.Tensor, int] | None = None,
        input_precision: torch.dtype | None = None,
        mat_draws: tuple[torch.Tensor | None, ...] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compile the graph once for each derivative contract and execution mode."""
        from deepmd.execution.compile.aoti import (
            live_graph_tracing,
        )

        model = self.model
        graph = inputs.graph
        path = "neighbor-graph"
        if hessian_layout is not None:
            path = "hessian"
        elif probes is not None:
            path = "hvp"
        arguments = GraphArguments(
            inputs.tensor_args(),
            topologies,
            n_global=graph.n_global,
            directions=probes,
            mat_draws=mat_draws,
            detach_topology_leaves=call.fields.spatial,
        )
        outer_grad = self._differentiable(arguments.data)
        use_joint = self.joint and outer_grad
        args = arguments.tensor_args(slot_values(self._slots))
        selection = graph.selection
        higher_order = call.fields.second or (
            not model.training and outer_grad and call.fields.needs_derivatives
        )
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
                request=call.request,
                fields=call.fields,
                precision=trace_precision(graph.edge_vec.device),
                device=graph.edge_vec.device,
                method=hvp_method(),
                signature=input_signature(*args, grad_enabled=outer_grad),
                destination_sorted=graph.destination_sorted,
                selection=(selection.limit, selection.preserve_holes)
                if selection is not None
                else None,
                input_precision=input_precision,
                topologies=tuple(topologies),
                mesh_regimes=pme_mesh_regimes(topologies),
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
                    call,
                    inputs,
                    probes=probes,
                    mat_draws=mat_draws,
                    input_precision=input_precision,
                    compute_hessian=hessian_layout is not None,
                    topology_names=key.topologies,
                    mesh_regimes=key.mesh_regimes,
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
    from deepmd.dpmodel.descriptor.dpa1.descriptor import DescrptDPA1 as DescrptDPA1DP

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


def share_task_graphs(executors: Mapping[str, ModelExecutor]) -> None:
    """Share compatible task graphs within the same compiler binding."""
    groups: dict[tuple[Any, ...], list[ModelExecutor]] = {}
    for task_key, executor in executors.items():
        executor._task_key = task_key
        model = executor.model
        _warn_compiled_attention(model, task_key)
        key = (id(executor._compiler), model_structure_key(model))
        groups.setdefault(key, []).append(executor)
    for group in groups.values():
        if len(group) == 1:
            continue
        paths = branch_state_paths(tuple(executor.model for executor in group))
        caches: dict[tuple, BoundedCache[_TraceKey, Callable]] = {}
        for executor in group:
            slots = task_slots(executor.model, joint=executor.joint, branch_paths=paths)
            executor._slots = slots
            schema = tuple(
                (slot.path, value.shape, value.dtype, value.device)
                for slot, value in zip(slots, slot_values(slots), strict=True)
            )
            executor._graphs = caches.setdefault(schema, executor._graphs)
