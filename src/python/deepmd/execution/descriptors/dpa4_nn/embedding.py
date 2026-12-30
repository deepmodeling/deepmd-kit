# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch runtime bindings for DPA4 initial embeddings."""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4_nn import (
    embedding,
)
from deepmd.dpmodel.precision import (
    get_xp_precision,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.kernels.dispatch import (
    cuda_infer_level,
)
from deepmd.execution.kernels.dpa4.topology import (
    cached_edge_csr,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.precision import (
    supports_block_kernels,
)

from ..type_tables import (
    ElementPrior,
    SeZMTypeEmbedding,
)


class EnvironmentInitialEmbedding(Module, embedding.EnvironmentInitialEmbedding):
    """Environment and spin contractions with an independent type embedding."""

    _type_embedding_cls = SeZMTypeEmbedding
    _element_prior_cls = ElementPrior


class ChargeSpinEmbedding(Module, embedding.ChargeSpinEmbedding):
    """Frame charge and multiplicity embeddings."""

    _type_embedding_cls = SeZMTypeEmbedding


class SpinEmbedding(Module, embedding.SpinEmbedding):
    """Time-even scalar and edge spin features."""


class GeometricInitialEmbedding(Module, embedding.GeometricInitialEmbedding):
    """Geometric initial embedding with an optional fused CUDA scatter."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # === Fused message-and-scatter operator ===
        # The reference composition materializes the per-edge message, an
        # (E, D-1, C) tensor that dominates the cost of this module. The fused
        # operator keeps it in registers and reduces through the destination CSR.
        self._cuda_scatter = False
        # ``None`` keeps the runtime ``zonal_coupling.is_cuda`` dispatch; the
        # freeze pins it to the AOTI target because tracing always runs on CPU.
        self._force_fused_scatter: bool | None = None
        if (
            cuda_infer_level() >= 1
            and get_xp_precision(torch, self.precision) is torch.float32
        ):
            from deepmd.execution.kernels.dpa4.gpu.nv.cuda.zonal_scatter import (
                op_available,
                supported,
            )

            self._cuda_scatter = op_available() and supported(
                self.lmax, self.ebed_dim - 1, self.channels
            )

    def set_export_device(self, device: torch.device) -> None:
        """Select fused scattering for NVIDIA deployments."""
        self._force_fused_scatter = is_nvidia(device)

    def _can_fuse_scatter(self, zonal_coupling: torch.Tensor) -> bool:
        """Return whether the fused scatter serves the runtime or trace target."""
        target_is_cuda = (
            zonal_coupling.is_cuda
            if self._force_fused_scatter is None
            else self._force_fused_scatter
        )
        return (
            self._cuda_scatter
            and not self.training
            and target_is_cuda
            and supports_block_kernels(self.training)
        )

    def _scatter(
        self,
        n_nodes: int | torch.SymInt,
        edge_cache: Any,
        radial_feat: torch.Tensor,
        zonal_coupling: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse the unmasked zonal product and destination reduction when supported."""
        if (
            edge_cache.edge_mask is not None
            or edge_cache.csr_cache is None
            or not self._can_fuse_scatter(zonal_coupling)
        ):
            return super()._scatter(n_nodes, edge_cache, radial_feat, zonal_coupling)

        from deepmd.execution.kernels.dpa4.gpu.nv.cuda.zonal_scatter import (
            zonal_scatter,
        )

        # === Step 1. Destination CSR, shared with every other edge consumer ===
        order, row_ptr = cached_edge_csr(edge_cache, "dst", n_nodes)

        # === Step 2. Fused message build, reduction, padding and normalization ===
        # The operator emits the packed node layout already normalized, so the
        # scalar row and the degree scaling cost no extra pass. The scaling is
        # differentiated: the smooth degree is a sum over the cutoff envelope
        # and carries a gradient back to the geometry.
        return zonal_scatter(
            zonal_coupling.contiguous(),
            radial_feat.contiguous(),
            edge_cache.dst,
            order,
            row_ptr,
            edge_cache.inv_sqrt_deg.reshape(-1),
            n_nodes,
        )  # (N, D, C)
