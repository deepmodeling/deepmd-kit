# SPDX-License-Identifier: LGPL-3.0-or-later
"""Execution and cache ownership for compiled PyTorch models."""

import logging
import time
from collections.abc import (
    Callable,
)
from contextlib import (
    nullcontext,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.train import (
    DEFAULT_TASK_KEY,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    NeighborGraph,
)
from deepmd.pt_expt.execution.compiler import (
    pme_mesh_regime,
    topology_inputs,
)
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
    fold_extended_outputs,
    forward_graph,
    frame_parameters,
)
from deepmd.pt_expt.execution.tracing import (
    TaskBuffer,
    compile_graph,
    compile_nlist,
    task_buffer_values,
)
from deepmd.pt_expt.kernels.utils import (
    hvp_method,
)
from deepmd.pt_expt.model.graph_lower import (
    model_uses_graph_lower,
    requested_outputs,
    resolve_training_engine,
)

log = logging.getLogger(__name__)


class CompiledModel(torch.nn.Module):
    """Execute a live model with lazily compiled, derivative-specific lowers.

    Only the original model participates in parameter traversal and checkpoint
    serialization. Evaluation and training have separate traces because they
    retain different derivatives and may use different precision or randomness.
    Structurally compatible tasks can share a cache and supply their own
    buffers as explicit inputs.
    """

    def __init__(
        self,
        original_model: torch.nn.Module,
        structure_key: tuple[Any, ...] | None = None,
        task_buffers: tuple[TaskBuffer, ...] = (),
        compile_opts: dict[str, Any] | None = None,
        compiled_by_structure: dict | None = None,
        task_key: str = DEFAULT_TASK_KEY,
        compile_eval: bool = False,
    ) -> None:
        super().__init__()
        self.original_model = original_model
        # Plain dictionaries keep the graph's captured parameter constants
        # out of the model state and of every checkpoint.
        self._compiled_lower_by_mode: dict[
            bool | tuple[bool, str], torch.nn.Module
        ] = {}
        # ``(attributes, start time)`` of a graph whose Inductor compile the
        # next call will trigger; see :meth:`_report_pending_compile`.
        self._pending_compile: tuple[str, float] | None = None
        self._task_buffers = task_buffers
        self._structure_key = (
            (id(original_model),) if structure_key is None else structure_key
        )
        self._task_key = task_key
        self._compile_opts = compile_opts
        self._compile_eval = compile_eval
        self._subgraph = None
        self._compiled_by_structure: dict = (
            compiled_by_structure if compiled_by_structure is not None else {}
        )
        # Resolved on the first forward: whether to compile the GRAPH lower
        # (graph-eligible mixed_types descriptors) or the dense forward_lower.
        self._graph_eligible: bool | None = None

    def _compiled_lower_for(
        self,
        path: str,
        trace: Callable[[], torch.nn.Module],
    ) -> torch.nn.Module:
        """Return the compiled graph of this model, tracing it at most once.

        Tasks that share a model structure share one compiled graph per mode,
        so a task reaching this point second only reports the reuse.

        Parameters
        ----------
        path : str
            Name of the lowering being compiled, as it appears in the log.
        trace
            Traces and compiles the graph with the current branch's buffers.

        Returns
        -------
        torch.nn.Module
            The compiled lower for the current path, buffer schema and mode.
        """
        mode = "train" if self.training else "eval"
        attributes = f"task={self._task_key}, path={path}, mode={mode}"
        schema = tuple(buf.path for buf in self._task_buffers)
        cache_key = (*self._structure_key, path, schema, self.training)
        cached = self._compiled_by_structure.get(cache_key)
        if cached is not None:
            log.debug(
                "Reusing the graph compiled for an earlier task (%s).", attributes
            )
            return cached
        log.info(
            "Tracing and compiling the model (%s).",
            attributes,
            extra={"rank_scope": "all"},
        )
        started = time.perf_counter()
        compiled = trace()
        # ``torch.compile`` only schedules the Inductor compile; it runs on the
        # first call. Timing the trace alone would report a fraction of the
        # real cost, so the elapsed time is reported by the caller once that
        # first call has completed.
        self._pending_compile = (attributes, started)
        self._compiled_by_structure[cache_key] = compiled
        return compiled

    def discard_training_graph(self) -> None:
        """Evict the training lower from both task and shared caches."""
        if self._subgraph is not None:
            self._subgraph.clear()
        for mode in tuple(self._compiled_lower_by_mode):
            training = mode[0] if isinstance(mode, tuple) else mode
            if training:
                lower = self._compiled_lower_by_mode.pop(mode)
                for key, compiled in tuple(self._compiled_by_structure.items()):
                    if key[-1] and compiled is lower:
                        del self._compiled_by_structure[key]

    def _report_pending_compile(self) -> None:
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
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        log.info(
            "Finished compiling (%s) in %.1f s.",
            attributes,
            time.perf_counter() - started,
            extra={"rank_scope": "all"},
        )

    def __getattr__(self, name: str) -> Any:
        # Registered parameters and modules take priority over the live
        # model's attributes, including its descriptor and fitting methods.
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.original_model, name)

    def _forward_eager(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        do_atomic_virial: bool,
        charge_spin: torch.Tensor | None,
        spin: torch.Tensor | None,
        n_node: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Delegate one rectangular or ragged evaluation to the original model."""
        kwargs = {
            "box": box,
            "fparam": fparam,
            "aparam": aparam,
            "do_atomic_virial": do_atomic_virial,
            "charge_spin": charge_spin,
        }
        if spin is not None:
            kwargs["spin"] = spin
        if n_node is not None:
            return self.original_model.forward_ragged(
                coord,
                atype,
                n_node,
                **kwargs,
            )
        return self.original_model(coord, atype, **kwargs)

    def forward(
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
        compute_hessian: bool = False,
    ) -> dict[str, torch.Tensor]:
        if not compute_hessian and (
            do_atomic_virial or (not self.training and not self._compile_eval)
        ):
            return self._forward_eager(
                coord,
                atype,
                box,
                fparam,
                aparam,
                do_atomic_virial,
                charge_spin,
                spin,
            )

        from deepmd.dpmodel.utils.nlist import (
            build_neighbor_list,
            extend_coord_with_ghosts,
        )
        from deepmd.dpmodel.utils.region import (
            normalize_coord,
        )

        nframes, nloc = atype.shape[:2]
        rcut = self.original_model.get_rcut()

        # Eager and compiled execution share the same geometry and summation order.
        if self._graph_eligible is None:
            self._graph_eligible = model_uses_graph_lower(self.original_model)
        if self._graph_eligible:
            return forward_graph(
                self,
                coord,
                atype,
                box,
                fparam,
                aparam,
                charge_spin,
                spin,
                compute_hessian=compute_hessian,
                do_atomic_virial=do_atomic_virial,
            )

        nsel = self.original_model.get_nsel()

        # Periodic extension and neighbor selection depend on the current coordinates.
        coord_3d = coord.detach().reshape(nframes, nloc, 3)
        box_flat = box.detach().reshape(nframes, 9) if box is not None else None

        if box_flat is not None:
            coord_norm = normalize_coord(coord_3d, box_flat.reshape(nframes, 3, 3))
        else:
            coord_norm = coord_3d

        ext_coord, ext_atype, mapping = extend_coord_with_ghosts(
            coord_norm, atype, box_flat, rcut
        )
        nlist = build_neighbor_list(
            ext_coord,
            ext_atype,
            nloc,
            rcut,
            nsel,
            # The lower formats the merged list by type after global truncation.
            # Virtual-site models expand the real list together with coordinates.
            distinguish_types=False,
            pair_excl=self.original_model.atomic_model.pair_excl,
        )
        ext_coord = ext_coord.reshape(nframes, -1, 3)
        ext_spin = None
        if spin is not None:
            spin = spin.reshape(nframes, nloc, 3)
            ext_spin = torch.gather(
                spin,
                1,
                mapping.unsqueeze(-1).expand(-1, -1, 3),
            )

        fparam, charge_spin = frame_parameters(
            self.original_model, ext_coord, nframes, fparam, charge_spin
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
        do_atomic_virial: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Evaluate the caller's neighbor list and fold derivatives to local atoms."""
        nframes, nloc = nlist.shape[:2]
        path = "neighbor-list"
        mode: bool | tuple[bool, str] = self.training
        if compute_hessian:
            path += f"/hessian-{nloc}/atomic-{do_atomic_virial}"
            mode = (self.training, path)
        compiled_lower = self._compiled_lower_by_mode.get(mode)
        if compiled_lower is None:
            compiled_lower = self._compiled_lower_for(
                path,
                lambda: compile_nlist(
                    self.original_model,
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
                    hessian_width=nloc if compute_hessian else None,
                    do_atomic_virial=do_atomic_virial,
                ),
            )
            self._compiled_lower_by_mode[mode] = compiled_lower

        ext_coord = ext_coord.detach().requires_grad_(True)

        # The evaluation graph carries no double-backward, so nothing outside
        # it needs an autograd tape; forces come from the decomposed backward
        # ops baked into the graph itself.
        with nullcontext() if self.training else torch.no_grad():
            result = compiled_lower(
                ext_coord,
                ext_atype,
                ext_spin,
                nlist,
                mapping,
                fparam,
                aparam,
                charge_spin,
                *task_buffer_values(self._task_buffers),
            )
        self._report_pending_compile()

        return fold_extended_outputs(result, mapping, nloc)

    def forward_ragged(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compiled forward over a batch whose node axis is already flat.

        The compiled lower works on that axis in either case -- its trace keeps
        the frame count, the node count and the edge count as independent
        symbols -- so a ragged batch simply skips the padding round trip the
        rectangular :meth:`forward` performs around it.

        Parameters
        ----------
        coord : torch.Tensor
            Local coordinates with shape ``(N, 3)``, frame-major over ``n_node``.
        atype : torch.Tensor
            Local atom types with shape ``(N,)``.
        n_node : torch.Tensor
            Atoms per frame with shape ``(nf,)``.
        box : torch.Tensor or None, optional
            Simulation cell, ``(nf, 3, 3)`` or ``(nf, 9)``.
        fparam : torch.Tensor or None, optional
            Frame parameters with shape ``(nf, ndf)``.
        aparam : torch.Tensor or None, optional
            Atomic parameters with shape ``(N, nda)``.
        do_atomic_virial : bool, default: False
            Whether to return per-atom virials.
        charge_spin : torch.Tensor or None, optional
            Frame-level charge and spin conditioning with shape ``(nf, 2)``.
        spin : torch.Tensor or None, optional
            Native spin with shape ``(N, 3)``. Virtual-atom spin models do
            not expose this ragged entry.

        Returns
        -------
        dict[str, torch.Tensor]
            Public model keys; per-atom entries keep the flat axis.

        Raises
        ------
        NotImplementedError
            If the model reads a rectangular node axis, which cannot represent
            frames of unequal atom count without padding.
        """
        if do_atomic_virial or (not self.training and not self._compile_eval):
            return self._forward_eager(
                coord,
                atype,
                box,
                fparam,
                aparam,
                do_atomic_virial,
                charge_spin,
                spin,
                n_node,
            )
        if self._graph_eligible is None:
            self._graph_eligible = model_uses_graph_lower(self.original_model)
        if not self._graph_eligible:
            raise NotImplementedError(
                "a flat node axis requires a model whose descriptor reads one; "
                "this model compiles the dense (nlist) lower, whose batches "
                "must be padded to a common atom count"
            )
        return forward_graph(
            self,
            coord,
            atype,
            box,
            fparam,
            aparam,
            charge_spin,
            spin,
            n_node=n_node,
        )

    def compiled_graph_lower(
        self,
        graph: NeighborGraph,
        inputs: GraphInputs,
        topologies: dict[str, Any],
        probes: torch.Tensor | None,
        *,
        force_only: bool = False,
        hessian_layout: tuple[torch.Tensor, int] | None = None,
        do_atomic_virial: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Compile the graph once for each derivative contract and execution mode."""
        model = self.original_model
        if not self.training and not self._compile_eval:
            return inputs.evaluate(
                model,
                topologies,
                probes,
                force_only=force_only,
                hessian_layout=hessian_layout,
                do_atomic_virial=do_atomic_virial,
            )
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
            if self._subgraph is None:
                self._subgraph = route.compile_region(model, self._compile_opts)
            with (
                self._subgraph.activate()
                if self._subgraph is not None
                else nullcontext()
            ):
                result = route.evaluate(
                    model,
                    graph,
                    inputs.atype,
                    charge_spin=inputs.charge_spin,
                    fparam=inputs.fparam,
                    aparam=inputs.aparam,
                    spin=inputs.spin,
                    topologies=topologies,
                    compute_virial=not force_only,
                )
            return inputs.translate(model, result, force_only=force_only)
        num_probes = 0 if probes is None else probes.shape[-1]
        mode: bool | tuple[bool, str] = self.training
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
        elif force_only:
            path = "displaced-force"
        elif probes is not None:
            directions = (probes,)
            path = f"hvp-{num_probes}"
        elif hvp_method() is not None:
            path = "center-force"
        if do_atomic_virial:
            path += "/atomic-virial"
        request = requested_outputs() if self.training else None
        if request is not None:
            path += "/" + ",".join(sorted(request))
        regime = pme_mesh_regime(topologies)
        if regime in ("contact", "full_fft"):
            path += f"/pme-{regime}"
        if path != "neighbor-graph":
            mode = (self.training, path)
        compiled_lower = self._compiled_lower_by_mode.get(mode)
        if compiled_lower is None:
            compiled_lower = self._compiled_lower_for(
                path,
                lambda: compile_graph(
                    self.original_model,
                    inputs.fparam,
                    inputs.aparam,
                    inputs.charge_spin,
                    inputs.spin,
                    num_probes=num_probes,
                    compute_hessian=hessian_layout is not None,
                    do_atomic_virial=do_atomic_virial,
                    force_only=force_only,
                    mesh_regime=regime,
                    task_buffers=self._task_buffers,
                    compile_opts=self._compile_opts,
                ),
            )
            self._compiled_lower_by_mode[mode] = compiled_lower

        topology_vals = topology_inputs(topologies)
        with nullcontext() if self.training else torch.no_grad():
            result = compiled_lower(
                *inputs,
                *topology_vals,
                *directions,
                *task_buffer_values(self._task_buffers),
            )
        if hessian_layout is not None:
            result["hessian"] = assemble_hessian(
                result["hessian"], index, inputs.n_node.shape[0], width
            )
        self._report_pending_compile()
        return result
