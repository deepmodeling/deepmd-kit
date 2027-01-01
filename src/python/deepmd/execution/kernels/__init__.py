# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor operators for graph evaluation, training and deployment.

Native schemas load once before the corresponding modules bind tracing and
autograd rules. Python kernels live beside the algorithms they implement.
Device selection uses the execution target, including during a host trace.
"""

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

if TYPE_CHECKING:
    import torch

    from deepmd.dpmodel.computation import (
        Model,
    )
    from deepmd.execution.binding import (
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
    if not hasattr(atomic, "fused_decomposition"):
        return evaluate
    from deepmd.execution.contract import (
        ModelParts,
    )

    parts = ModelParts.resolve(atomic)
    if parts is None or not getattr(parts.learned.descriptor, "compress", False):
        return evaluate
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    from .dpa4c.frames import (
        select,
    )

    with kernel_target(evaluate.target.device):
        return select(evaluate, parts)


def register_archive_kernels() -> None:
    """Register deployment operators without constructing their descriptors.

    The Triton modules define operator schemas. Native operators acquire
    their fake implementations here for exported program placement.
    """
    from deepmd.execution.kernels.dpa4.gpu.nv.cuda import (  # noqa: F401
        edge_radial,
        grid_pair,
        so2_conv,
        wigner_dense,
        wigner_runs,
        zonal_scatter,
    )
    from deepmd.execution.kernels.dpa4.gpu.nv.triton import (  # noqa: F401
        flash_atten,
        gated_activation,
        radial_mix,
        segment_softmax,
        so2_block_gemm,
        so2_rotate_mix,
        so2_rotation,
        so2_stack,
        so2_stack_fp16x3,
        wigner_monomials,
    )
    from deepmd.execution.kernels.environment.gpu.nv import (  # noqa: F401
        env_mat,
    )
    from deepmd.execution.kernels.graph.gpu.nv import (  # noqa: F401
        triton_force,
    )
