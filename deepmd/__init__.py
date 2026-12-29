# SPDX-License-Identifier: LGPL-3.0-or-later
"""DeePMD-kit is a package written in Python/C++, designed to
minimize the effort required to build deep learning-based model
of interatomic potential energy and force field and to perform
molecular dynamics (MD).

The top module (deepmd.__init__) should not import any third-party
modules for performance.
"""

import os
from typing import (
    TYPE_CHECKING,
    Any,
)

# PyTorch initializes C++ logging on import. Set its default before any backend
# can load it, so recoverable CUDA allocator retries do not emit warnings.
os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")

_MPI_RANK_VARS = (
    "OMPI_COMM_WORLD_RANK",
    "PMIX_RANK",
    "PMI_RANK",
    "MV2_COMM_WORLD_RANK",
)
# Enable expandable CUDA allocator segments before PyTorch initializes to avoid
# caching-allocator fragmentation on variable-size batches and large systems.
# Preserve any explicit user policy under either spelling, and skip under MPI
# launchers where expandable segments conflict with Open MPI over UCX.
if (
    "PYTORCH_ALLOC_CONF" not in os.environ
    and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    and not any(var in os.environ for var in _MPI_RANK_VARS)
):
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

if TYPE_CHECKING:
    from deepmd.infer import DeepPotential as DeepPotentialType

try:
    from deepmd._version import version as __version__
except ImportError:
    from .__about__ import (
        __version__,
    )


def DeepPotential(*args: Any, **kwargs: Any) -> "DeepPotentialType":
    """Factory function that forwards to DeepEval (for compatibility
    and performance).

    Parameters
    ----------
    *args
        positional arguments
    **kwargs
        keyword arguments

    Returns
    -------
    DeepEval
        potentials
    """
    from deepmd.infer import (
        DeepPotential,
    )

    return DeepPotential(*args, **kwargs)


__all__ = [
    "DeepPotential",
    "__version__",
]
