# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind a joint request to a live model or an isolated deployment model."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    replace,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Literal,
)

from deepmd.atomistic.quantities import (
    ModelOutputs,
    Prediction,
    QuantitySpec,
)
from deepmd.execution.response.request import (
    Request,
    Requirements,
    requirements,
)
from deepmd.tensors.dtypes import (
    interface_dtype,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    import torch

    from deepmd.atomistic.frames import (
        AtomicFrames,
        FrameRequirements,
    )
    from deepmd.atomistic.quantities import (
        Output,
    )
    from deepmd.dpmodel.composition.evaluation.computation import (
        Computation,
        DirectValues,
        Model,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.neighbor.local.ownership import (
        FrameExchange,
    )
    from deepmd.execution.binding.entry import (
        Program,
    )
    from deepmd.execution.binding.executor import (
        ModelExecutor,
    )
    from deepmd.execution.exchange.rows import (
        DomainShares,
        Partition,
    )
    from deepmd.execution.geometry.batch import (
        BatchGraph,
        PreparedGraph,
    )
    from deepmd.execution.geometry.frames import (
        GraphPlan,
    )
    from deepmd.execution.runtime.precision import (
        MatmulPrecisionPolicy,
    )


@dataclass(frozen=True, slots=True)
class Target:
    """Execution device and the neighborhood supplied by the caller.

    Padded frames use the model's search. Candidate rows describe directed
    images of complete frames. Selected rows preserve all physical columns
    and holes in a complete frame. Domain rows require a partition and exchange.
    Geometry uses the interface precision unless a session fixes its own
    floating-point dtype for coordinates, neighbor selection and forces.
    """

    device: torch.device
    layout: Literal["padded", "candidates", "selected", "domain"] = "padded"
    geometry_dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        import torch

        from deepmd.tensors.device import (
            resolve_device,
        )

        if self.layout not in ("padded", "candidates", "selected", "domain"):
            raise ValueError(f"Unknown execution layout {self.layout!r}")
        if self.geometry_dtype not in (None, torch.float32, torch.float64):
            raise ValueError(
                f"Expected float32 or float64 geometry, got {self.geometry_dtype}"
            )
        object.__setattr__(self, "device", resolve_device(self.device))

    def require_deployment(self) -> None:
        """Reject unsupported targets before transferring weights or tracing."""
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError(f"Deployment requires CPU or CUDA, got {self.device}.")


def _detach(value: Output) -> Output:
    if isinstance(value, tuple):
        return tuple(block.detach() for block in value)
    return value.detach()


def select_values(
    values: dict[str, Output], names: tuple[str, ...], gradients: tuple[str, ...]
) -> dict[str, Output]:
    """Expose only requested quantities and their selected outer derivatives."""
    return {
        name: values[name] if name in gradients else _detach(values[name])
        for name in names
    }


def supports_ragged_batches(model: Model) -> bool:
    """Check the row layout before planning training and validation batches.

    The built-in selector preserves its site reduction across modes. Training
    draws and contact observations change only the inputs to the site call.
    The bound program checks the selected outputs before accepting this layout.
    """
    from deepmd.dpmodel.composition.evaluation.selection import (
        has_graph_reduction,
    )
    from deepmd.execution.compile.capture import (
        has_module_hooks,
    )

    return (
        has_graph_reduction(model)
        and not has_module_hooks(model)
        and model.ragged_batches
        and model.can_use_full_neighbors()
    )


@dataclass(frozen=True, slots=True)
class Evaluator:
    """A reusable calculation that borrows state from one selected model.

    Frames use the model's type order and target device. Missing conditions
    must be resolved before evaluation. Each calculation owns its derivative
    graph, while model weights and active contact records are shared.
    """

    model: Model
    request: Request
    target: Target
    computation: Computation
    responses: Requirements
    precision: MatmulPrecisionPolicy | None
    amp: bool
    graph_method: str | None = None
    plan: GraphPlan | None = None
    executor: ModelExecutor | None = None
    frame_program: Callable[..., DirectValues] | None = None
    kernel: Callable[..., DirectValues] | None = None
    operators: tuple[str, ...] = ()
    neighbor_slots: tuple[int, ...] | None = None

    @property
    def frame_requirements(self) -> FrameRequirements:
        return self.computation.frame_requirements

    @property
    def compact_sites(self) -> Callable | None:
        """Expose the selected site function only for an equivalent graph reduction."""
        from deepmd.dpmodel.composition.evaluation.atomic import (
            AtomicEvaluation,
        )
        from deepmd.execution.compile.capture import (
            has_module_hooks,
        )

        compute = self.computation.compute
        if (
            type(compute) is AtomicEvaluation
            and compute.model is self.model
            and compute.graph_neighborhood is not None
            and compute.graph_neighborhood is self.computation.neighborhood
            and compute.outputs == self.responses.direct_outputs
            and not has_module_hooks(self.model)
        ):
            return compute.sites
        return None

    def prepare_graph(self, frames: AtomicFrames) -> PreparedGraph:
        """Prepare the central neighborhood without observing training history."""
        import torch

        from deepmd.execution.geometry.batch import (
            BatchGraph,
            PreparedGraph,
            build_batch_graph,
        )
        from deepmd.execution.geometry.candidates import (
            local_frames,
        )
        from deepmd.execution.response.differentiate import (
            _prepare_frames,
        )

        if self.computation.neighborhood is None or self.target.layout != "padded":
            raise ValueError("Preparing a graph requires an internal neighborhood")
        with torch.no_grad():
            original = frames
            frames = _prepare_frames(
                frames,
                self.computation,
                geometry_dtype=self.target.geometry_dtype,
                batch_graph=self.plan is not None,
            )
            frames = local_frames(frames)
            if self.plan is None:
                batch = BatchGraph(*self.computation.neighborhood(frames))
                return PreparedGraph.capture(self, original, batch)
            conditions = frames.conditions
            batch = build_batch_graph(
                self.plan.model,
                self.graph_method,
                frames.positions,
                frames.atom_types,
                frames.cell.reshape(frames.nframes, 9) if frames.pbc else None,
                frames.slot_offsets.diff() if frames.slot_offsets is not None else None,
                spin=conditions["spin"].values if "spin" in conditions else None,
                grid=conditions["grid"].values if "grid" in conditions else None,
            )
            return PreparedGraph.capture(self, original, batch)

    @property
    def supports_candidates(self) -> bool:
        """Whether physical candidate rows cover the selected calculation."""
        return (
            self.computation.neighborhood is not None
            and "grid" not in self.frame_requirements.conditions
            and self.computation.cutoff is not None
        )

    @property
    def domain_outputs(self) -> tuple[str, ...]:
        """Requested outputs supported on one frame split by centers."""
        from deepmd.dpmodel.composition.terms.learned import (
            DPAtomicModel,
        )
        from deepmd.dpmodel.long_range import (
            LatentChargeLongRange,
        )

        if (
            self.target.layout == "selected"
            or not self.supports_candidates
            or self.model.atomic_model.requires_complete_frames()
            or self.request.features
        ):
            return ()
        atomic = self.model.atomic_model
        supported = {"energy", "atom_energy", "force", "virial"}
        if atomic.has_long_range():
            if not (
                isinstance(atomic, DPAtomicModel)
                and isinstance(atomic.long_range, LatentChargeLongRange)
                and atomic.descriptor.supports_edge_parallel()
            ):
                return ()
        elif atomic.supports_edge_parallel():
            supported.update(("force_mag", "atom_virial"))
        else:
            return ()
        return tuple(name for name in self.request.outputs if name in supported)

    @property
    def remote_sources(self) -> bool:
        """Whether this partition reads sources beyond its spatial halo."""
        return (
            self.target.layout == "domain" and self.model.atomic_model.has_long_range()
        )

    @property
    def neighbor_specs(self) -> dict[str, QuantitySpec]:
        """Ordered neighborhood tensors, excluding the domain exchange."""
        from deepmd.atomistic.neighbors import (
            candidate_specs,
        )

        if self.target.layout == "padded":
            return {}
        return candidate_specs(
            stable_ids=self.target.layout != "selected"
            and self.computation.bounded_neighbors
        )

    @property
    def input_specs(
        self,
    ) -> dict[
        str,
        FrameRequirements
        | QuantitySpec
        | tuple[QuantitySpec | None, ...]
        | type[Partition],
    ]:
        inputs = {"frames": self.frame_requirements, **self.neighbor_specs}
        if self.target.layout == "domain":
            from deepmd.execution.exchange.rows import (
                Partition,
            )

            inputs["partition"] = Partition
        if self.responses.hvp is not None:
            inputs["hvp_probe"] = QuantitySpec(("real_atom", "xyz", "probe"), "1")
        if self.computation.mat_terms:
            inputs["mat_draws"] = tuple(
                QuantitySpec((), "1") if active else None
                for active in self.computation.mat_terms
            )
        return inputs

    def __call__(
        self,
        frames: AtomicFrames,
        *,
        hvp_probe: torch.Tensor | None = None,
        mat_draws: tuple[torch.Tensor | None, ...] | None = None,
        prepared_batch: PreparedGraph | None = None,
        geometries: list[BatchGraph] | None = None,
        offsets: torch.Tensor | None = None,
        source: torch.Tensor | None = None,
        image_shifts: torch.Tensor | None = None,
        stable_ids: torch.Tensor | None = None,
        partition: Partition | None = None,
    ) -> ModelOutputs | Prediction:
        """Evaluate a batch of complete frames or one spatial partition.

        For selected rows, each of the F * S frame slots has exactly
        sum(neighbor_slots) records in model order. Sources are absolute
        slots in the same frame or -1 for a hole with zero image shift.
        The three neighbor tensors are int64 on the target device.

        For a domain, positions, types and site conditions are in owned-then-copy
        order. Offsets have shape (O + 1,) for O owned centers. Sources index
        all supplied rows. The partition fixes the route and group through the
        last backward pass. Every rank submits the same request, including
        ranks with no centers. The result contains only owned rows and
        replicated frame totals. To differentiate a total, distribute its
        upstream weight across the group exactly once.
        """
        if (self.target.layout == "domain") != (partition is not None):
            raise ValueError("Supply a partition exactly for domain execution")
        exchange = None
        if partition is not None:
            from deepmd.execution.exchange.rows import (
                FeatureExchange,
                return_outputs,
            )

            if offsets is None or offsets.ndim != 1:
                raise ValueError("A domain requires offsets for the owned centers")
            if self.remote_sources:
                if frames.pbc:
                    raise ValueError(
                        "Distributed long-range sums require one open frame"
                    )
                if getattr(partition, "remote", None) is None:
                    raise ValueError("Open long-range sums require all remote sources")
            exchange = FeatureExchange(
                partition, offsets.shape[0] - 1, frames.positions.shape[-2]
            )
        from deepmd.execution.runtime.precision import (
            evaluation_amp,
        )

        with evaluation_amp(self.amp):
            results = self._local(
                frames,
                hvp_probe=hvp_probe,
                mat_draws=mat_draws,
                prepared_batch=prepared_batch.consume(self, frames)
                if prepared_batch is not None
                else None,
                geometries=geometries,
                offsets=offsets,
                source=source,
                image_shifts=image_shifts,
                stable_ids=stable_ids,
                exchange=exchange,
            )
        if partition is None:
            return results
        outputs, validity = return_outputs(results, exchange.owned, partition)
        return ModelOutputs(outputs, self.model.output_specs, validity)

    def _local(
        self,
        frames: AtomicFrames,
        *,
        hvp_probe: torch.Tensor | None = None,
        mat_draws: tuple[torch.Tensor | None, ...] | None = None,
        prepared_batch: BatchGraph | None = None,
        geometries: list[BatchGraph] | None = None,
        offsets: torch.Tensor | None = None,
        source: torch.Tensor | None = None,
        image_shifts: torch.Tensor | None = None,
        stable_ids: torch.Tensor | None = None,
        exchange: FrameExchange | None = None,
    ) -> ModelOutputs | Prediction | DomainShares:
        """Compute a local share including unreturned endpoint contributions."""
        from deepmd.execution.response.differentiate import (
            evaluate,
        )

        for name in ("positions", "atom_types", "cell"):
            value = getattr(frames, name)
            if value is not None and value.device != self.target.device:
                raise ValueError(
                    f"Expected {name} on {self.target.device}, got {value.device}"
                )
        if (self.responses.hvp is None) != (hvp_probe is None):
            raise ValueError(
                "Provide hvp_probe exactly when requesting a Hessian-vector product"
            )
        selected = self
        if self.target.layout != "padded":
            from deepmd.execution.geometry.candidates import (
                with_candidates,
            )

            if offsets is None or source is None or image_shifts is None:
                raise ValueError(
                    f"{self.target.layout} inputs require offsets, source and image_shifts"
                )
            if stable_ids is not None and "stable_ids" not in self.input_specs:
                raise ValueError("This calculation does not consume stable_ids")
            if (
                exchange is not None
                and stable_ids is None
                and "stable_ids" in self.input_specs
            ):
                raise ValueError("Ranked domain neighbors require stable atom IDs")
            first = None
            if "first_atom_type" in self.frame_requirements.conditions:
                from deepmd.atomistic.neighbors import (
                    original_first_types,
                )

                first = original_first_types(
                    frames,
                    stable_ids,
                    len(self.model.get_type_map()),
                    layout=self.target.layout,
                )[:, 0]
            selected = with_candidates(
                self,
                offsets,
                source,
                image_shifts,
                stable_ids,
                exchange=exchange,
                first_atom_type=first,
            )
        elif any(x is not None for x in (offsets, source, image_shifts, stable_ids)):
            raise ValueError("Whole-frame calculations build their own neighbors")
        computation = selected.computation
        if mat_draws is None and computation.mat_terms:
            mat_draws = computation.draw_mat(frames.positions, frames.nframes)
        if mat_draws is not None:
            if tuple(draw is not None for draw in mat_draws) != computation.mat_terms:
                raise ValueError("Expected one MAT draw per active expert term")
            for draw in mat_draws:
                if draw is not None and (
                    draw.shape != (frames.nframes,)
                    or draw.device != self.target.device
                    or not draw.is_floating_point()
                ):
                    raise ValueError(
                        "Expected one floating-point MAT draw per frame on the target device"
                    )
            # The center, every displaced force and the training objective
            # consume the same draw for each learned term.
            if self.plan is None:
                computation = replace(
                    computation,
                    compute=partial(computation.compute, mat_draws=mat_draws),
                )
        values, real_offsets = evaluate(
            computation,
            self.responses,
            self.request,
            frames,
            hvp_probe,
            self.precision,
            geometry_dtype=self.target.geometry_dtype,
            kernel=selected.kernel,
            plan=self.plan,
            graph_method=self.graph_method,
            executor=self.executor,
            frame_program=self.frame_program,
            prepared_batch=prepared_batch,
            geometries=geometries,
            mat_draws=mat_draws,
        )
        if self.request.outputs:
            selected_outputs = select_values(
                values.outputs,
                self.request.outputs,
                self.request.parameter_gradients,
            )
            validity = {
                name: values.output_validity[name]
                for name in self.request.outputs
                if name in values.output_validity
            }
            if exchange is not None:
                from deepmd.execution.exchange.rows import (
                    DomainShares,
                )

                return DomainShares.from_local(
                    selected_outputs, validity, exchange.owned
                )
            outputs = ModelOutputs(
                selected_outputs,
                self.model.output_specs,
                validity,
                frames=frames,
                real_atom_offsets=real_offsets,
                contributions={
                    name: values.output_contributions[name]
                    for name in self.request.outputs
                    if name in values.output_contributions
                },
            )
        if self.request.features:
            features = ModelOutputs(
                select_values(
                    values.features,
                    self.request.features,
                    self.request.feature_gradients,
                ),
                self.model.feature_specs,
                values.feature_validity,
                contributions=values.feature_contributions,
                frames=frames,
            )
            return Prediction(outputs, features) if self.request.outputs else features
        return outputs


def _check_precision(model: Model, selected: Computation, target: Target) -> None:
    """Check internal operations separately from host reader precision."""
    import torch

    from deepmd.dpmodel.definition.precision import (
        get_xp_precision,
    )
    from deepmd.tensors.device import (
        require_dtype,
    )
    from deepmd.tensors.transfer import (
        require_state_dtypes,
    )

    for operation, dtype in selected.operation_precisions.items():
        require_dtype(target.device, get_xp_precision(torch, dtype), operation)
    if target.geometry_dtype is not None:
        require_dtype(target.device, target.geometry_dtype, "Coordinate geometry")
    if isinstance(model, torch.nn.Module):
        require_state_dtypes(model, target.device)


def resolve_equations(
    model: Model,
    request: Request,
    target: Target,
    *,
    frame_layout: Literal["padded", "packed"] | None = None,
) -> Evaluator:
    """Select the equations and input contract before matching kernel implementations."""
    from deepmd.execution.runtime.precision import (
        MatmulPrecisionPolicy,
        evaluation_amp_enabled,
    )

    needs = requirements(model, request)
    selected = model.select_computation(needs.direct_outputs, request.features)
    if frame_layout is not None and frame_layout != selected.frame_requirements.layout:
        if (
            frame_layout != "packed"
            or target.layout != "padded"
            or not supports_ragged_batches(model)
            or request.features
        ):
            raise ValueError(f"This calculation cannot use {frame_layout!r} frames")
        selected = replace(
            selected,
            frame_requirements=replace(
                selected.frame_requirements, layout=frame_layout
            ),
        )
    if selected.neighborhood is not None and target.geometry_dtype is None:
        import torch

        target = replace(target, geometry_dtype=interface_dtype(torch))
    if target.device.type == "mps":
        _check_precision(model, selected, target)
    if needs.atom_virial is not None and (
        selected.neighborhood is None or selected.virial_geometry is None
    ):
        raise ValueError(f"No atomic virial decomposition for {needs.source!r}")
    if request.step is not None and not selected.deterministic:
        raise ValueError("Force differences require a deterministic computation")
    precision = None
    if needs.hessian is not None or needs.hvp is not None:
        precision = MatmulPrecisionPolicy(
            enable_tf32=False, device=target.device, eval_precision="highest"
        )
    result = Evaluator(
        model, request, target, selected, needs, precision, evaluation_amp_enabled()
    )
    if target.layout == "domain":
        if request.features or result.domain_outputs != request.outputs:
            raise ValueError("This calculation cannot use a spatial partition")
        if result.remote_sources:
            selected = replace(selected, boundaries=(False,))
            result = replace(result, computation=selected)
    if target.layout == "candidates" and not result.supports_candidates:
        raise ValueError("This calculation cannot use external candidates")
    if target.layout == "selected":
        from deepmd.dpmodel.neighbor.local.neighborhood import (
            selected_slots,
        )

        if request.step is not None:
            raise ValueError("Selected slots cannot cover displaced force differences")
        slots = selected_slots(selected.neighborhood)
        if (
            not result.supports_candidates
            or not selected.bounded_neighbors
            or selected.site_offsets is not None
            or slots is None
        ):
            raise ValueError("This calculation cannot use selected neighbor slots")
        result = replace(result, neighbor_slots=slots)
    if target.layout in ("candidates", "domain") and model.needs_first_atom_type():
        frames = selected.frame_requirements
        frames = replace(
            frames,
            conditions={
                "first_atom_type": QuantitySpec((1,), "1", "index"),
                **frames.conditions,
            },
        )
        result = replace(
            result, computation=replace(selected, frame_requirements=frames)
        )
    return result


def _bind_kernels(source: Evaluator, *, deployment: bool) -> Evaluator:
    """Specialize the selected equations without changing the reference calculation."""
    from deepmd.dpmodel.composition.terms.learned import (
        DPAtomicModel,
    )
    from deepmd.execution.binding.tracing import (
        needs_joint_trace,
    )
    from deepmd.execution.kernels.matching.composition import (
        match,
    )

    model = source.model
    result = match(model, source)
    compute = result.computation.compute
    if result.kernel is not None or not hasattr(compute, "bind_functions"):
        return result
    from deepmd.execution.kernels.matching.operations import (
        choose,
    )

    observe = result.computation.observe_contacts
    if observe is not None and observe == getattr(
        getattr(model, "atomic_model", None), "observe_contacts", None
    ):
        from deepmd.execution.kernels.graph.contact import (
            record_edges,
        )

        observe = partial(observe, record=record_edges)
    operators = set(result.operators) if deployment else None
    bound = compute.bind_functions(
        partial(
            choose,
            device=result.target.device,
            deployment_operators=operators,
            domain=deployment
            and result.target.layout == "domain"
            and type(result.compact_sites) is DPAtomicModel
            and not needs_joint_trace(model),
        )
    )
    return replace(
        result,
        computation=replace(
            result.computation, observe_contacts=observe, compute=bound
        ),
        operators=result.operators if operators is None else tuple(sorted(operators)),
    )


def bind(
    model: Model,
    request: Request,
    target: Target,
    *,
    graph_method: str | None = None,
    compile: bool = False,
    frame_layout: Literal["padded", "packed"] | None = None,
) -> Evaluator:
    """Bind live state and the required derivatives for one execution target.

    A selected graph search admits prefetched batches of the same layout.
    A compiled call traces the tensor operations after discrete selection.
    A packed reader requires a program that also accepts concatenated rows.
    """
    source = resolve_equations(model, request, target, frame_layout=frame_layout)
    evaluator = _bind_kernels(source, deployment=False)
    if evaluator.kernel is not None:
        return evaluator
    if target.layout != "padded":
        if graph_method is not None or compile:
            raise ValueError("External neighbors cannot use an internal graph plan")
        return evaluator
    packed = evaluator.frame_requirements.layout == "packed"
    if evaluator.computation.neighborhood is not None:
        from deepmd.execution.search.method import (
            requested_graph_method,
        )

        graph_method = requested_graph_method(model, graph_method)
        compact = graph_method is not None or compile or packed
        sites = evaluator.compact_sites if compact else None
        if sites is not None:
            from deepmd.execution.geometry.frames import (
                graph_plan,
            )

            evaluator = replace(
                evaluator, graph_method=graph_method, plan=graph_plan(evaluator, sites)
            )
        elif packed:
            raise ValueError("The selected neighborhood requires padded frames")
        elif (
            evaluator.supports_candidates and evaluator.computation.site_offsets is None
        ):
            # Query points and paired sites own their search. A physical
            # atom graph cannot represent their additional endpoints.
            method = "auto" if compile and graph_method is None else graph_method
            evaluator = bind_search(
                replace(evaluator, graph_method=method), method=method
            )
    if compile:
        from deepmd.execution.binding.tracing import (
            compile_callable,
        )

        return compile_callable(evaluator)
    return evaluator


def bind_search(evaluate: Evaluator, *, method: str | None = None) -> Evaluator:
    """Bind a candidate provider without changing the selected local calculation."""
    from deepmd.dpmodel.neighbor.local.neighborhood import (
        AtomicNeighborhood,
    )
    from deepmd.execution.geometry.candidates import (
        FrameSearch,
    )
    from deepmd.execution.geometry.csr import (
        order_full_neighbors,
    )
    from deepmd.execution.search.method import (
        allow_cell_bins,
        resolve_graph_builder,
    )
    from deepmd.execution.search.vesin import (
        VesinNeighborSearch,
    )

    computation = evaluate.computation
    local = computation.neighborhood
    if local is None:
        return evaluate
    if computation.bounded_neighbors:
        if method in (None, "auto") or not isinstance(local, AtomicNeighborhood):
            return evaluate
        local = replace(local, allow_bins=allow_cell_bins(method))
        return replace(evaluate, computation=replace(computation, neighborhood=local))
    if method is None and not isinstance(local, AtomicNeighborhood):
        return evaluate

    device = evaluate.target.device
    search = VesinNeighborSearch(sorted=device.type != "cuda")
    providers: dict[bool, FrameSearch | None] = {}
    requested = "auto" if method is None else method

    def neighborhood(
        frames: AtomicFrames,
    ) -> tuple[NeighborGraph, torch.Tensor, torch.Tensor]:
        if not frames.atom_types.numel():
            return local(frames)
        nf = frames.atom_types.shape[0]
        single = nf == 1
        if single not in providers:
            resolved = resolve_graph_builder(requested, device, nf=nf)
            assert computation.cutoff is not None
            providers[single] = (
                None
                if resolved == "dense"
                else FrameSearch(computation.cutoff, resolved, search)
            )
        provider = providers[single]
        if provider is None:
            return local(frames)
        graph, types, index = local(frames, candidates=provider)
        return order_full_neighbors(graph, types.numel()), types, index

    return replace(
        evaluate,
        computation=replace(computation, neighborhood=neighborhood),
        kernel=None,
    )


def build_entry(
    model: Model,
    request: Request,
    target: Target,
) -> tuple[Program, ...]:
    """Generate an entry from the selected functions of an isolated model."""
    from deepmd.execution.binding.entry import (
        deployment_programs,
    )
    from deepmd.execution.runtime.precision import (
        evaluation_amp,
    )

    if request.parameter_gradients or request.feature_gradients:
        raise ValueError("Deployment cannot retain training gradients")
    target.require_deployment()
    source = resolve_equations(model, request, target)
    evaluate = _bind_kernels(source, deployment=True)

    with evaluation_amp(evaluate.amp):
        return deployment_programs(evaluate, source)
