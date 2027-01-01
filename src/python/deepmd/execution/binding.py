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

from deepmd.execution.response import (
    Request,
    Requirements,
    requirements,
)
from deepmd.quantities import (
    ModelOutputs,
    Prediction,
    QuantitySpec,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    import torch

    from deepmd.dpmodel.computation import (
        Computation,
        DirectValues,
        Model,
        RowExchange,
    )
    from deepmd.execution.compilers import (
        Program,
    )
    from deepmd.execution.exchange import (
        Partition,
    )
    from deepmd.execution.geometry.batch import (
        BatchGraph,
    )
    from deepmd.execution.programs.executor import (
        ModelExecutor,
    )
    from deepmd.execution.programs.graph import (
        GraphPlan,
    )
    from deepmd.execution.runtime.precision import (
        MatmulPrecisionPolicy,
    )
    from deepmd.quantities import (
        Output,
    )
    from deepmd.structures import (
        AtomicFrames,
        FrameRequirements,
    )


@dataclass(frozen=True, slots=True)
class Target:
    """Execution device and the neighborhood supplied by the caller.

    Padded frames use the model's search. Candidate rows describe directed
    images of complete frames. Domain rows require a partition and exchange.
    """

    device: torch.device
    layout: Literal["padded", "candidates", "domain"] = "padded"

    def __post_init__(self) -> None:
        from deepmd.device import (
            resolve_device,
        )

        if self.layout not in ("padded", "candidates", "domain"):
            raise ValueError(f"Unknown execution layout {self.layout!r}")
        object.__setattr__(self, "device", resolve_device(self.device))


def _detach(value: Output) -> Output:
    if isinstance(value, tuple):
        return tuple(block.detach() for block in value)
    return value.detach()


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
    graph_method: str | None = None
    plan: GraphPlan | None = None
    executor: ModelExecutor | None = None
    frame_program: Callable[..., DirectValues] | None = None
    kernel: Callable[..., DirectValues] | None = None
    operators: tuple[str, ...] = ()

    @property
    def frame_requirements(self) -> FrameRequirements:
        return self.computation.frame_requirements

    @property
    def supports_candidates(self) -> bool:
        """Whether physical candidate rows cover the selected calculation."""
        return (
            self.computation.neighborhood is not None
            and "grid" not in self.frame_requirements.conditions
            and self.computation.cutoff is not None
        )

    @property
    def supports_domain(self) -> bool:
        """Whether all requested terms accept a single frame split by centers."""
        from deepmd.dpmodel.atomic_model.dp_atomic_model import (
            DPAtomicModel,
        )
        from deepmd.dpmodel.long_range import (
            LatentChargeLongRange,
        )

        if (
            not self.supports_candidates
            or self.model.atomic_model.requires_complete_frames()
            or self.request.features
        ):
            return False
        atomic = self.model.atomic_model
        outputs = set(self.request.outputs)
        if atomic.has_long_range():
            return (
                isinstance(atomic, DPAtomicModel)
                and isinstance(atomic.long_range, LatentChargeLongRange)
                and atomic.descriptor.supports_edge_parallel()
                and outputs <= {"energy", "atom_energy", "force", "virial"}
            )
        return atomic.supports_edge_parallel() and outputs <= {
            "energy",
            "atom_energy",
            "force",
            "force_mag",
            "virial",
            "atom_virial",
        }

    @property
    def supports_domain_program(self) -> bool:
        """Whether deployment can provide the required partition operations."""
        return self.supports_domain and not self.model.atomic_model.has_long_range()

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
        inputs = {"frames": self.frame_requirements}
        if self.target.layout != "padded":
            from deepmd.structures import (
                candidate_specs,
            )

            inputs.update(
                candidate_specs(stable_ids=self.computation.bounded_neighbors)
            )
        if self.target.layout == "domain":
            from deepmd.execution.exchange import (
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
        prepared_batch: BatchGraph | None = None,
        geometries: list[BatchGraph] | None = None,
        offsets: torch.Tensor | None = None,
        source: torch.Tensor | None = None,
        image_shifts: torch.Tensor | None = None,
        stable_ids: torch.Tensor | None = None,
        partition: Partition | None = None,
    ) -> ModelOutputs | Prediction:
        """Evaluate a batch of complete frames or one spatial partition.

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
            from deepmd.execution.exchange import (
                FeatureExchange,
                exchange_rules,
                return_outputs,
            )

            if offsets is None or offsets.ndim != 1:
                raise ValueError("A domain requires offsets for the owned centers")
            if (
                self.model.atomic_model.has_long_range()
                and getattr(partition, "remote", None) is None
            ):
                raise ValueError("Open long-range sums require all remote sources")
            exchange = FeatureExchange(
                partition, offsets.shape[0] - 1, frames.positions.shape[-2]
            )
        results = self._local(
            frames,
            hvp_probe=hvp_probe,
            mat_draws=mat_draws,
            prepared_batch=prepared_batch,
            geometries=geometries,
            offsets=offsets,
            source=source,
            image_shifts=image_shifts,
            stable_ids=stable_ids,
            exchange=exchange,
        )
        if partition is None:
            return results
        return return_outputs(
            results, exchange_rules(self.request.outputs), exchange.owned, partition
        )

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
        exchange: RowExchange | None = None,
    ) -> ModelOutputs | Prediction:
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
                raise ValueError("Candidates require offsets, source and image_shifts")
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
                from deepmd.structures import (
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
            kernel=selected.kernel,
            plan=self.plan,
            graph_method=self.graph_method,
            executor=self.executor,
            frame_program=self.frame_program,
            prepared_batch=prepared_batch,
            geometries=geometries,
            mat_draws=mat_draws,
        )
        if exchange is not None and "atom_energy" in self.request.outputs:
            for fields in (values.outputs, values.output_validity):
                fields["atom_energy"] = fields["atom_energy"][:, : exchange.owned]
        if self.request.outputs:
            outputs = ModelOutputs(
                {
                    name: values.outputs[name]
                    if name in self.request.parameter_gradients
                    else _detach(values.outputs[name])
                    for name in self.request.outputs
                },
                self.model.output_specs,
                {
                    name: values.output_validity[name]
                    for name in self.request.outputs
                    if name in values.output_validity
                },
                slot_offsets=frames.slot_offsets,
                point_offsets=frames.point_offsets,
                real_atom_offsets=real_offsets,
                contributions={
                    name: values.output_contributions[name]
                    for name in self.request.outputs
                    if name in values.output_contributions
                },
            )
        if self.request.features:
            features = ModelOutputs(
                {
                    name: values.features[name]
                    if name in self.request.feature_gradients
                    else _detach(values.features[name])
                    for name in self.request.features
                },
                self.model.feature_specs,
                values.feature_validity,
                contributions=values.feature_contributions,
                slot_offsets=frames.slot_offsets,
                point_offsets=frames.point_offsets,
            )
            return Prediction(outputs, features) if self.request.outputs else features
        return outputs


def _resolve(model: Model, request: Request, target: Target) -> Evaluator:
    from deepmd.execution.kernels import (
        match,
    )

    needs = requirements(model, request)
    selected = model.select_computation(needs.direct_outputs, request.features)
    if needs.atom_virial is not None and (
        selected.neighborhood is None or selected.virial_geometry is None
    ):
        raise ValueError(f"No atomic virial decomposition for {needs.source!r}")
    if request.step is not None and not selected.deterministic:
        raise ValueError("Force differences require a deterministic computation")
    precision = None
    if needs.hessian is not None or needs.hvp is not None:
        from deepmd.execution.runtime.precision import (
            MatmulPrecisionPolicy,
        )

        precision = MatmulPrecisionPolicy(
            enable_tf32=False, device=target.device, eval_precision="highest"
        )
    result = Evaluator(model, request, target, selected, needs, precision)
    if target.layout == "domain" and not result.supports_domain:
        raise ValueError("This calculation cannot use a spatial partition")
    if target.layout == "candidates" and not result.supports_candidates:
        raise ValueError("This calculation cannot use external candidates")
    if target.layout != "padded" and model.needs_first_atom_type():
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
    return match(model, result)


def bind(
    model: Model,
    request: Request,
    target: Target,
    *,
    graph_method: str | None = None,
    compile: bool = False,
) -> Evaluator:
    """Bind live state and the required derivatives for one execution target.

    A selected graph search admits prefetched batches of the same layout.
    A compiled call traces the tensor operations after discrete selection.
    """
    evaluator = _resolve(model, request, target)
    if evaluator.kernel is not None:
        return evaluator
    if target.layout != "padded":
        if graph_method is not None or compile:
            raise ValueError("Explicit candidates cannot use an internal graph plan")
        return evaluator
    if graph_method is None and not compile:
        from deepmd.execution.geometry.candidates import (
            bind_search,
        )

        return bind_search(evaluator)
    if evaluator.computation.neighborhood is not None:
        from deepmd.execution.programs.graph import (
            graph_plan,
        )

        if request.features:
            raise ValueError("Feature requests require a direct frame computation")
        evaluator = replace(
            evaluator, graph_method=graph_method, plan=graph_plan(evaluator)
        )
    if compile:
        from deepmd.execution.compilers import (
            compile_callable,
        )

        return compile_callable(evaluator)
    return evaluator


def build_entry(
    model: Model,
    request: Request,
    target: Target,
) -> tuple[Program, ...]:
    """Generate an entry from the selected functions of an isolated model."""
    from deepmd.execution.compilers import (
        deployment_programs,
    )

    if request.parameter_gradients or request.feature_gradients:
        raise ValueError("Deployment cannot retain training gradients")
    evaluate = _resolve(model, request, target)
    if target.layout == "domain" and not evaluate.supports_domain_program:
        raise ValueError("This program cannot exchange remote long-range sources")
    return deployment_programs(evaluate)
