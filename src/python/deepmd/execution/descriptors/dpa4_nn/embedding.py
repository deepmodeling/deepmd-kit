# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch runtime bindings for DPA4 initial embeddings."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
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
from deepmd.execution.runtime.precision import (
    supports_block_kernels,
)

from .edge_cache import (
    cached_edge_csr,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )


class TypeSelection(embedding.TypeSelection):
    """Keep the selected rows registered as leaf parameters or buffers."""

    def rows(self, value: torch.Tensor, *, padding: bool = True) -> torch.Tensor:
        selected = super().rows(value, padding=padding)
        if isinstance(value, torch.nn.Parameter):
            return torch.nn.Parameter(selected, requires_grad=value.requires_grad)
        return selected


class ElementPrior(Module, embedding.ElementPrior):
    """Learned projection of the checkpoint's periodic-table descriptors."""

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adamw_element_prior, "adamw"


class SeZMTypeEmbedding(Module, embedding.SeZMTypeEmbedding):
    """Type embedding whose folded element-prior buffer clears on return to training."""

    _element_prior_cls = ElementPrior

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_type_embedding, "adam"

    @torch.no_grad()
    def fold_element_prior(self) -> None:
        """Store the composed table on its device without retaining a gradient graph."""
        super().fold_element_prior()

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> SeZMTypeEmbedding:
        """Recompose a prepared table in the destination precision."""
        folded = self._folded_table is not None
        super()._apply(fn, recurse=recurse)
        if folded and recurse:
            self.fold_element_prior()
        return self

    def _clear_inference_weights(self) -> None:
        """Discard the table composed from the embedding and prior weights."""
        super()._clear_inference_weights()
        self._folded_table = None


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

    def forward_fused_scatter(
        self,
        n_nodes: int | torch.SymInt,
        edge_cache: Any,
        radial_feat: torch.Tensor,
        zonal_coupling: torch.Tensor,
    ) -> torch.Tensor:
        """
        Build and reduce the geometric message with the fused CUDA operator.

        Parameters
        ----------
        n_nodes : int or torch.SymInt
            Number of nodes (nf * nloc).
        edge_cache : EdgeCache
            Per-edge cache supplying the destination endpoint, its CSR view and
            the smooth degree normalization.
        radial_feat : torch.Tensor
            Per-edge radial features with shape (E, lmax, C) for degrees
            1 to lmax.
        zonal_coupling : torch.Tensor
            Zonal coupling with shape (E, D-1).

        Returns
        -------
        torch.Tensor
            Initial features to add with shape (N, D, C), with l=0 zero.
        """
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
