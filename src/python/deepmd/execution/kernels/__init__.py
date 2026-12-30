# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor operators for graph evaluation, training and deployment.

Native schemas load once before the corresponding modules bind tracing and
autograd rules. Python kernels live beside the algorithms they implement.
Device selection uses the execution target, including during a host trace.
"""

import deepmd.execution.runtime.cxx_op  # noqa: F401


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
