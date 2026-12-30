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
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.model.base_model import (
    graph_model,
)
from deepmd.dpmodel.model.expert_merge import (
    learned_atomic_models,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.train import (
    DEFAULT_TASK_KEY,
)
from deepmd.pt_expt.execution.compat import (
    check_compile_torch_version,
)
from deepmd.pt_expt.execution.compiler import (
    CompiledRegion,
    input_dtypes,
    pme_mesh_regime,
    topology_inputs,
    trace_precision,
)
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
    fold_extended_outputs,
    forward_graph,
    frame_parameters,
)
from deepmd.pt_expt.execution.tracing import (
    TaskBuffer,
    branch_buffer_paths,
    compile_graph,
    compile_nlist,
    model_structure_key,
    task_buffer_values,
    task_buffers,
)
from deepmd.pt_expt.execution.training import (
    CompileScope,
    resolve_training_engine,
)
from deepmd.pt_expt.model.graph_lower import (
    model_uses_graph_lower,
)
from deepmd.pt_expt.runtime.precision import (
    hvp_method,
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
    selection: tuple[int, bool] | None = None
    destination_sorted: bool = False
    input_precision: torch.dtype | None = None
    topologies: tuple[str, ...] = ()
    mesh_regime: str | None = None
    hessian_width: int | None = None
    num_probes: int = 0


def forward_eager(
    model: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    *,
    n_node: torch.Tensor | None = None,
    request: frozenset[str] | None = None,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    """Preserve the public input layout when calling the original model."""
    if n_node is None:
        return model(coord, atype, request=request, **kwargs)
    return graph_model(model).forward_ragged(
        coord, atype, n_node, request=request, **kwargs
    )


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
        task_key: str = DEFAULT_TASK_KEY,
        compile_opts: dict[str, Any] | None = None,
        compile_eval: bool = False,
        buffers: tuple[TaskBuffer, ...] | None = None,
        graphs: dict[_TraceKey, torch.nn.Module] | None = None,
    ) -> None:
        model = graph_model(model)
        self.model = model
        self.compile_eval = compile_eval
        self._task_key = task_key
        self._compile_opts = compile_opts
        self._task_buffers = task_buffers(model) if buffers is None else buffers
        self._graphs = {} if graphs is None else graphs
        self._graph_eligible = model_uses_graph_lower(model)
        self._subgraph: CompiledRegion | None = None
        self._pending_compile: tuple[str, float] | None = None

    def _compile(
        self, key: _TraceKey, trace: Callable[[], torch.nn.Module]
    ) -> torch.nn.Module:
        """Trace once on a cache miss and time the first Inductor invocation."""
        mode = "train" if key.training else "eval"
        attributes = f"task={self._task_key}, path={key.path}, mode={mode}"
        log.info(
            "Tracing and compiling the model (%s).",
            attributes,
            extra={"rank_scope": "all"},
        )
        started = time.perf_counter()
        compiled = trace()
        self._pending_compile = (attributes, started)
        self._graphs[key] = compiled
        return compiled

    def discard_training_graph(self) -> None:
        """Evict all training traces at a precision boundary, keeping evaluation."""
        if self._subgraph is not None:
            self._subgraph.clear()
        for key in tuple(self._graphs):
            if key.training:
                del self._graphs[key]

    def _report_pending_compile(self, device: torch.device) -> None:
        """Log the compile time of a graph whose first call just returned.

        CUDA work is synchronized first: the launch queue would otherwise
        return before the device finished, and the measurement would omit the
        very work it is meant to cover.
        """
        pending = self._pending_compile
        if pending is None:
            return
        self._pending_compile = None
        attributes, started = pending
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        log.info(
            "Finished compiling (%s) in %.1f s.",
            attributes,
            time.perf_counter() - started,
            extra={"rank_scope": "all"},
        )

    def __call__(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
        *,
        n_node: torch.Tensor | None = None,
        compute_hessian: bool = False,
        request: frozenset[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run a rectangular or flat batch with the original model's current mode."""
        model = self.model
        if not compute_hessian and (
            do_atomic_virial or (not model.training and not self.compile_eval)
        ):
            moments = {} if spin is None else {"spin": spin}
            return forward_eager(
                model,
                coord,
                atype,
                n_node=n_node,
                request=request,
                box=box,
                fparam=fparam,
                aparam=aparam,
                do_atomic_virial=do_atomic_virial,
                charge_spin=charge_spin,
                **moments,
            )

        if self._graph_eligible:
            return forward_graph(
                model,
                coord,
                atype,
                box,
                fparam,
                aparam,
                charge_spin,
                spin,
                n_node=n_node,
                request=request,
                compute_hessian=compute_hessian,
                do_atomic_virial=do_atomic_virial,
                executor=self,
            )
        if n_node is not None:
            raise NotImplementedError(
                "A flat node axis requires a graph model. The dense neighbor-list "
                "lower requires frames padded to a common atom count."
            )

        nframes, nloc = atype.shape[:2]
        coord_3d = coord.detach().reshape(nframes, nloc, 3)
        box_flat = box.detach().reshape(nframes, 9) if box is not None else None
        ext_spin = None
        if spin is None:
            from deepmd.dpmodel.neighbor.nlist import (
                extend_input_and_build_neighbor_list,
            )

            # The lower partitions the merged list by type after truncation.
            ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
                coord_3d,
                atype,
                model.get_rcut(),
                [model.get_nsel()],
                mixed_types=True,
                box=box_flat,
                pair_excl=model.atomic_model.pair_excl,
            )
        else:
            from deepmd.pt_expt.model.spin_model import (
                build_spin_neighbors,
            )

            spin = spin.reshape(nframes, nloc, 3)
            ext_coord, ext_atype, nlist, mapping = build_spin_neighbors(
                coord_3d,
                atype,
                spin,
                box_flat,
                model.get_rcut(),
                sum(model.get_sel()),
                model.virtual_scale_mask,
            )
            ext_spin = torch.gather(spin, 1, mapping[..., None].expand(-1, -1, 3))

        fparam, charge_spin = frame_parameters(
            model, ext_coord, nframes, fparam, charge_spin
        )
        return self.compiled_nlist_lower(
            ext_coord,
            ext_atype,
            nlist,
            mapping,
            fparam,
            aparam,
            charge_spin,
            ext_spin=ext_spin,
            request=request,
            compute_hessian=compute_hessian,
            do_atomic_virial=do_atomic_virial,
        )

    def compiled_nlist_lower(
        self,
        ext_coord: torch.Tensor,
        ext_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        charge_spin: torch.Tensor | None,
        *,
        ext_spin: torch.Tensor | None = None,
        compute_hessian: bool = False,
        request: frozenset[str] | None = None,
        do_atomic_virial: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Evaluate the caller's neighbor list and fold derivatives to local atoms."""
        nloc = nlist.shape[1]
        arguments = (ext_atype, ext_spin, nlist, mapping, fparam, aparam, charge_spin)
        key = _TraceKey(
            training=self.model.training,
            path="neighbor-list",
            request=request,
            precision=trace_precision(ext_coord.device),
            device=ext_coord.device,
            method=hvp_method(),
            atomic_virial=do_atomic_virial,
            input_dtypes=input_dtypes(ext_coord, *arguments),
            hessian_width=nloc if compute_hessian else None,
        )
        compiled_lower = self._graphs.get(key)
        if compiled_lower is None:
            compiled_lower = self._compile(
                key,
                lambda: compile_nlist(
                    self.model,
                    ext_coord,
                    ext_atype,
                    ext_spin,
                    nlist,
                    mapping,
                    fparam,
                    aparam,
                    charge_spin=charge_spin,
                    task_buffers=self._task_buffers,
                    compile_opts=self._compile_opts,
                    hessian_width=key.hessian_width,
                    request=request,
                    do_atomic_virial=do_atomic_virial,
                ),
            )

        ext_coord = ext_coord.detach().requires_grad_(True)

        # The evaluation graph carries no double-backward, so nothing outside
        # it needs an autograd tape; forces come from the decomposed backward
        # ops baked into the graph itself.
        with nullcontext() if self.model.training else torch.no_grad():
            result = compiled_lower(
                ext_coord, *arguments, *task_buffer_values(self._task_buffers)
            )
        self._report_pending_compile(ext_coord.device)

        return fold_extended_outputs(result, mapping, nloc)

    def compiled_graph_lower(
        self,
        graph: NeighborGraph,
        inputs: GraphInputs,
        topologies: dict[str, Any],
        probes: torch.Tensor | None,
        *,
        request: frozenset[str] | None = None,
        hessian_layout: tuple[torch.Tensor, int] | None = None,
        do_atomic_virial: bool = False,
        input_precision: torch.dtype | None = None,
        n_global: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compile the graph once for each derivative contract and execution mode."""
        model = self.model
        full_neighborhood = inputs.selection is None and inputs.coord is None
        route = None
        if full_neighborhood and n_global is None:
            route = resolve_training_engine(
                model,
                device=inputs.edge_vec.device,
                spin=inputs.spin,
                fparam=inputs.fparam,
                aparam=inputs.aparam,
                topologies=topologies,
                second_derivatives=probes is not None or hessian_layout is not None,
                do_atomic_virial=do_atomic_virial,
            )
        if route is not None:
            if self._subgraph is None and route.scope is not CompileScope.NONE:
                self._subgraph = CompiledRegion(model, self._compile_opts)
            result = route.evaluate(
                model,
                graph,
                inputs.atype,
                charge_spin=inputs.charge_spin,
                fparam=inputs.fparam,
                aparam=inputs.aparam,
                spin=inputs.spin,
                topologies=topologies,
                request=request,
                compiler=self._subgraph,
            )
            return model._translate_eager_call(result, inputs.atype, request=request)
        arguments = inputs.tensor_args()
        topology_vals = topology_inputs(topologies)
        counts = () if n_global is None else (n_global,)
        path = "neighbor-graph"
        directions = ()
        if hessian_layout is not None:
            from deepmd.pt_expt.model.edge_transform_output import (
                assemble_hessian,
                hessian_directions,
            )

            index, width = hessian_layout
            basis = next(
                hessian_directions(
                    index % width,
                    width,
                    inputs.edge_vec.dtype,
                    block_size=None,
                )
            )
            directions = (basis.unsqueeze(-1),)
            path = "hessian"
        elif probes is not None:
            directions = (probes,)
            path = "hvp"
        selection = inputs.selection
        key = _TraceKey(
            training=model.training,
            path=path,
            request=request,
            precision=trace_precision(inputs.edge_vec.device),
            device=inputs.edge_vec.device,
            method=hvp_method(),
            atomic_virial=do_atomic_virial,
            input_dtypes=input_dtypes(
                *arguments, *topology_vals, n_global, *directions
            ),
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
            compiled_lower = self._compile(
                key,
                lambda: compile_graph(
                    model,
                    inputs,
                    probes=probes,
                    request=request,
                    input_precision=input_precision,
                    n_global=n_global,
                    destination_sorted=graph.destination_sorted,
                    compute_hessian=hessian_layout is not None,
                    do_atomic_virial=do_atomic_virial,
                    topology_names=key.topologies,
                    mesh_regime=key.mesh_regime,
                    task_buffers=self._task_buffers,
                    compile_opts=self._compile_opts,
                ),
            )

        data = (*arguments, *topology_vals, *counts)
        buffers = task_buffer_values(self._task_buffers)
        with nullcontext() if model.training else torch.no_grad():
            result = compiled_lower(*data, *directions, *buffers)
        if hessian_layout is not None:
            result["hessian"] = assemble_hessian(
                result["hessian"], index, inputs.n_node.shape[0], width
            )
        self._report_pending_compile(inputs.edge_vec.device)
        return result


def _warn_compiled_attention(model: torch.nn.Module, task_key: str) -> None:
    """Warn when compiling DPA1/se_atten_v2 attention (hardware-sensitive).

    Compiled DPA1/se_atten_v2 attention is numerically more sensitive than
    other descriptors: the inductor-fused and eager force/grad outputs can
    diverge above 1e-10 on multi-threaded CPU hosts because parallel
    reduction order is hardware-dependent. Warn but do not reject —
    energies remain well within training tolerance and the user may accept
    the trade-off for compile speed.

    In a composition, only learned children carry a descriptor.

    Parameters
    ----------
    model
        The per-task model about to be compiled.
    task_key
        The task label used in the warning message.
    """
    from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1DP

    for learned in learned_atomic_models(getattr(model, "atomic_model", None)):
        if not isinstance(learned.descriptor, DescrptDPA1DP):
            continue
        n_attn = learned.descriptor.get_numb_attn_layer()
        if n_attn > 0:
            log.warning(
                "Compiling DPA1/se_atten_v2 with %d attention "
                "layer(s) (task=%s): the compiled forces/grads "
                "are slightly hardware-sensitive (multi-thread "
                "reduction order), and may not match the eager "
                "path bit-for-bit.  Use 'enable_compile: false' "
                "or 'attn_layer: 0' for fully reproducible runs.",
                n_attn,
                task_key,
            )


def compile_tasks(
    models: Mapping[str, torch.nn.Module],
    plan: Mapping[str, set[CompileScope]],
    *,
    compile_opts: dict[str, Any],
    compile_eval: bool,
    shared_links: dict[str, Any] | None,
) -> dict[str, ModelExecutor]:
    """Share traces across tasks with the same parameters and static lower."""
    if not plan:
        return {}
    check_compile_torch_version()
    # Task-local regions receive parameters explicitly. Only whole-model
    # traces capture the descriptor, so only they require complete sharing.
    groups: dict[tuple[Any, ...], list[str]] = {}
    for task_key, scopes in plan.items():
        model = models[task_key]
        key = (id(model),)
        if CompileScope.MODEL in scopes:
            _warn_compiled_attention(model, task_key)
            key = model_structure_key(model)
        groups.setdefault(key, []).append(task_key)

    for info in (shared_links or {}).values():
        for link in info["links"]:
            task_key = link["model_key"]
            if (
                CompileScope.MODEL in plan.get(task_key, ())
                and "descriptor" in link["shared_type"]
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
                compile_opts=compile_opts,
                compile_eval=compile_eval,
                buffers=buffers,
                graphs=caches.setdefault(schema, {}),
            )
    return executors
