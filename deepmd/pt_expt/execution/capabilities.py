# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch requirements of graph tracing, compilation and deployment."""

import torch

from deepmd.dpmodel.neighbor.graph import (
    PME_MESH,
)
from deepmd.pt_expt.execution.compat import (
    _torch_release,
)


def check_graph_trace_torch_version(model: torch.nn.Module) -> None:
    """Require support for the data-dependent lengths of compact edge pairs.

    The compact pair enumeration in graph attention uses unbacked symbolic
    sizes from nonzero and repeat. The atomic model aggregates this capability
    across all its descriptors, including those in compositions.

    Raises
    ------
    RuntimeError
        If the model uses compact edge pairs and PyTorch is older than 2.6.
    """
    if model.atomic_model.uses_compact_edge_pairs() and _torch_release() < (2, 6):
        raise RuntimeError(
            "Graph tracing with compact edge pairs requires torch >= 2.6 "
            f"for unbacked symbolic sizes. Found torch {torch.__version__}. "
            "Upgrade torch or use the dense neighbor-list path."
        )


def mesh_freeze_supported() -> bool:
    """Whether AOTInductor can run a graph lower with mesh derivatives.

    The FFT derivatives allocate complex buffers through the AOTInductor
    proxy executor. Runtimes before PyTorch 2.12 allocate boolean buffers
    instead, which the complex-to-complex transform rejects.
    """
    return _torch_release() >= (2, 12)


def mesh_compile_supported(device: torch.device) -> bool:
    """Whether Inductor computes the mesh strain derivative correctly."""
    return device.type != "cpu" or _torch_release() >= (2, 13)


def check_mesh_freeze_torch_version(metadata: dict) -> None:
    """Check the runtime requirements of a packaged mesh evaluation.

    Parameters
    ----------
    metadata
        The lower input kind and topology names of the traced program.

    Raises
    ------
    RuntimeError
        If the runtime cannot execute the mesh derivatives in a graph lower.
    """
    if (
        metadata.get("lower_input_kind") == "graph"
        and PME_MESH in metadata.get("topologies", ())
        and not mesh_freeze_supported()
    ):
        raise RuntimeError(
            "Freezing a periodic long-range model into a .pt2 graph lower "
            "requires torch >= 2.12. "
            f"With torch {torch.__version__}, AOTInductor allocates the complex "
            "buffers of the mesh derivatives as booleans. Upgrade torch, "
            "freeze to a .pte file, or compress the model for the long-range "
            "operator on a CUDA device."
        )


def check_mesh_compile_torch_version(
    model: torch.nn.Module, device: torch.device
) -> None:
    """Check the mesh virial implementation on the training device.

    Raises
    ------
    RuntimeError
        If Inductor forms an incorrect virial for the model's PME mesh.
    """
    if (
        PME_MESH in model.atomic_model.required_topologies()
        and not mesh_compile_supported(device)
    ):
        raise RuntimeError(
            "Compiled training of a periodic long-range model on the PME mesh "
            "requires torch >= 2.13 on the CPU. "
            f"With torch {torch.__version__}, Inductor generates incorrect CPU "
            "code for the virial. Upgrade torch, train on a CUDA device, "
            "or set `training.enable_compile` to false."
        )
