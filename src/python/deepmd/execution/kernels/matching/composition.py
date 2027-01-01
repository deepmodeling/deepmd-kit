# SPDX-License-Identifier: LGPL-3.0-or-later
"""Match a model and its requested derivatives to installed operators."""

from __future__ import (
    annotations,
)

from functools import (
    singledispatch,
)
from typing import (
    TYPE_CHECKING,
    Protocol,
    runtime_checkable,
)

from deepmd.execution.kernels.device.nv.launch.policy import (
    cuda_infer_level,
)
from deepmd.execution.runtime.precision import (
    supports_inference_kernels,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)

if TYPE_CHECKING:
    import torch

    from deepmd.dpmodel.composition.evaluation.computation import (
        Model,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )


@runtime_checkable
class Installed(Protocol):
    """A complete installed operator with immutable deployment state.

    The operator takes the ordered input tensors, its state tensors and
    the output names including masks, and returns tensors in that order.
    The state layout belongs to the operator and its matching installation.
    """

    operator: str

    def constants(self) -> tuple[torch.Tensor, ...]: ...


@singledispatch
def match(model: Model, evaluate: Evaluator) -> Evaluator:
    """Select equivalent functions for the joint values and derivatives.

    A specialization must preserve the selected computation's geometry,
    conditions and state reads. A complete kernel also owns every requested
    physical response. Otherwise the ordinary response remains in charge.
    """
    atomic = getattr(model, "atomic_model", None)
    if (
        not hasattr(atomic, "fused_decomposition")
        or evaluate.frame_requirements.layout == "packed"
        or evaluate.compact_sites is not atomic
    ):
        return evaluate
    from deepmd.execution.kernels.matching.compact import (
        ModelParts,
    )

    parts = ModelParts.resolve(atomic)
    if parts is None or not getattr(parts.learned.descriptor, "compress", False):
        return evaluate
    from deepmd.execution.kernels.dpa4c.frames import (
        select,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    with kernel_target(evaluate.target.device):
        return select(evaluate, parts)


def _fused_inference_enabled(cuda_level: int) -> bool:
    if not supports_inference_kernels():
        return False
    device = backend_device_type()
    return device == "cpu" or (is_nvidia(device) and cuda_infer_level() >= cuda_level)


def fused_operators_enabled() -> bool:
    """Return whether the fused graph operators may serve an inference call.

    CPU kernels are enabled by default. CUDA kernels require level one or
    higher. Each operator also checks its target registration and the
    supported model configuration.

    Returns
    -------
    bool
        Whether the descriptor, fitting and force-assembly operators of the
        backend device are selectable.
    """
    return _fused_inference_enabled(1)


def fused_energy_force_enabled() -> bool:
    """Return whether the end-to-end energy-force operator may serve a call.

    The operator collapses the descriptor, the fitting and the analytic force
    and virial assembly into one call that returns the force as a value
    instead of through an autograd tape.

    Returns
    -------
    bool
        Whether the composition is selectable on the backend device.
    """
    return _fused_inference_enabled(2)
