# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind a joint request to a live model or an isolated deployment model."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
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
    import torch

    from deepmd.dpmodel.computation import (
        Computation,
        Model,
    )
    from deepmd.execution.compilers import (
        Program,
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
    target: torch.device
    computation: Computation
    responses: Requirements
    precision: MatmulPrecisionPolicy | None

    @property
    def frame_requirements(self) -> FrameRequirements:
        return self.computation.frame_requirements

    @property
    def input_specs(self) -> dict[str, FrameRequirements | QuantitySpec]:
        inputs = {"frames": self.frame_requirements}
        if self.responses.hvp is not None:
            inputs["hvp_probe"] = QuantitySpec(("real_atom", "xyz", "probe"), "1")
        return inputs

    def __call__(
        self, frames: AtomicFrames, *, hvp_probe: torch.Tensor | None = None
    ) -> ModelOutputs | Prediction:
        """Evaluate one batch, preserving only the requested outer gradients."""
        from deepmd.execution.response.differentiate import (
            evaluate,
        )

        for name in ("positions", "atom_types", "cell"):
            value = getattr(frames, name)
            if value is not None and value.device != self.target:
                raise ValueError(
                    f"Expected {name} on {self.target}, got {value.device}"
                )
        if (self.responses.hvp is None) != (hvp_probe is None):
            raise ValueError(
                "Provide hvp_probe exactly when requesting a Hessian-vector product"
            )
        values, real_offsets = evaluate(
            self.computation,
            self.responses,
            self.request,
            frames,
            hvp_probe,
            self.precision,
        )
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


def _resolve(model: Model, request: Request, target: torch.device) -> Evaluator:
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
            enable_tf32=False, device=target, eval_precision="highest"
        )
    return Evaluator(model, request, target, selected, needs, precision)


def bind(model: Model, request: Request, target: torch.device) -> Evaluator:
    """Select direct values, features and derivatives without copying live state."""
    from deepmd.execution.geometry.candidates import (
        bind_search,
    )

    return bind_search(_resolve(model, request, target))


def build_entry(
    model: Model, request: Request, target: torch.device
) -> tuple[Program, ...]:
    """Generate an entry from the selected functions of an isolated model."""
    from deepmd.execution.compilers import (
        compile_program,
    )

    if request.parameter_gradients or request.feature_gradients:
        raise ValueError("Deployment cannot retain training gradients")
    return compile_program(_resolve(model, request, target))
