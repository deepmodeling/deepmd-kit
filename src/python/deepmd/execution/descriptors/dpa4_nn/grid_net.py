# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 grid nets with the optional fused pair projections."""

from functools import (
    partial,
)
from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.descriptor.dpa4_nn import (
    grid_net,
    projection,
)
from deepmd.execution.kernels.dispatch import (
    cuda_infer_level,
    triton_train_level,
)
from deepmd.execution.layers.module import (
    Module,
)
from deepmd.execution.layers.network import (
    SwiGLU,
)
from deepmd.execution.runtime.precision import (
    supports_block_kernels,
)

from .so3 import (
    ChannelLinear,
    FocusLinear,
)


class S2GridProjector(Module, projection.S2GridProjector):
    """Projection between S2 coefficients and spherical samples."""


class SO3GridProjector(Module, projection.SO3GridProjector):
    """Projection between Wigner-D coefficients and oriented frames."""


def _antipodal_half(
    points: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Keep one point of every antipodal pair and fold the partner weight into it.

    Returns ``None`` when the set is not closed under exact inversion with
    matching weights, in which case halving the sphere would not integrate an
    even integrand exactly. The nearest antipode must lie within ``1e-6`` of
    the exact inversion: a merely nearby point would shift the quadrature
    without any weight change to reveal it.
    """
    used = np.zeros(len(points), dtype=bool)
    keep: list[int] = []
    for index in range(len(points)):
        if used[index]:
            continue
        partner = int(np.abs(points + points[index]).max(axis=1).argmin())
        if (
            partner == index
            or used[partner]
            or np.linalg.norm(points[partner] + points[index]) > 1e-6
            or abs(weights[partner] - weights[index]) > 1e-12
        ):
            return None
        used[index] = True
        used[partner] = True
        keep.append(index)
    index_array = np.asarray(keep)
    return points[index_array], 2.0 * weights[index_array]


def prepare_sphere_grid(module: Any) -> None:
    """Substitute a smaller quadrature only if its product tensor agrees.

    Two reductions are attempted. A full product quadrature of the model degree
    may replace a larger checkpoint grid when every entry of the bilinear
    coefficient map agrees. A parity grid whose bilinear product splits into
    even and odd degree reads may instead keep one point of every antipodal
    pair with the partner weight folded in: even output rows pair operands of
    equal parity and odd output rows pair operands of opposite parity, so every
    retained integrand stays even and the halved quadrature is exact. The
    entries outside that split vanish for an inversion-closed rule and are
    never evaluated by the parity kernel.
    """
    from deepmd.dpmodel.math.lebedev import (
        product_quadrature,
    )
    from deepmd.execution.kernels.dpa4.sphere_grid import (
        GRID_PRODUCT_ATOL,
        GRID_PRODUCT_RTOL,
        product_tensor,
    )

    projector = module.projector
    if projector.n_frames != 1 or module._project_inversion or projector.lmax > 6:
        return
    points, weights = product_quadrature(projector.lmax)
    to_original = to_numpy_array(module._to_grid_mat)
    from_original = to_numpy_array(module._from_grid_mat)
    dtype = to_original.dtype

    # The actual checkpoint can use a deliberately underintegrated grid, or a
    # truncated order layout. Compare every coefficient of its bilinear map.
    # The contraction reads both tables in (grid, coefficient) order.
    original = product_tensor(to_original, from_original.T)
    parity = module._grid_parity()
    retained = (
        parity[:, None, None] ^ parity[None, :, None] ^ parity[None, None, :]
    ) == 0
    scale = float(np.abs(original[retained]).max()) if retained.any() else 0.0
    # A single branch has unit routing probability. The two input maps
    # preserve its bilinear product and coefficient parity.
    pair_branch = getattr(module.grid_op, "n_branches", 1) == 1
    bilinear = module.parity and module.op_type != "mlp" and pair_branch
    candidates = []
    if bilinear:
        half = _antipodal_half(points, weights)
        if half is not None:
            candidates.append((half[0], half[1], True))
    candidates.append((points, weights, False))
    for candidate, candidate_weights, halved in candidates:
        if len(candidate) >= module._grid_size:
            continue
        to_grid, from_grid = projector.sphere_projection_matrices(
            candidate, candidate_weights
        )
        matrices = (
            np.ascontiguousarray(to_grid, dtype=dtype),
            np.ascontiguousarray(from_grid, dtype=dtype),
        )
        tensor = product_tensor(matrices[0], matrices[1].T)
        if halved:
            # The parity kernel evaluates only the retained parity triples; the
            # omitted ones are zero for an inversion-closed rule, a property of
            # the checkpoint grid itself rather than of the halved candidate.
            agrees = np.allclose(
                tensor[retained],
                original[retained],
                rtol=GRID_PRODUCT_RTOL,
                atol=GRID_PRODUCT_ATOL,
            ) and bool(np.abs(original[~retained]).max(initial=0.0) <= 1e-6 * scale)
        else:
            agrees = np.allclose(
                tensor, original, rtol=GRID_PRODUCT_RTOL, atol=GRID_PRODUCT_ATOL
            )
        if not agrees:
            continue
        # The reduced grid keeps one point per antipodal pair. Project
        # by parity so every retained integrand is even.
        module._set_grid_projection(matrices, antipodal_half=halved)
        return


def _refresh_grid_projection(module: Any, incompatible_keys: Any) -> None:
    """Restore projection tables and their kernel bindings from the checkpoint."""
    module._set_grid_projection()


class GridProduct(Module, grid_net.GridProduct):
    """Parameter-free quadratic grid product."""


class GridMLP(Module, grid_net.GridMLP):
    """Point-wise grid projections with independent channel maps."""

    _channel_linear_cls = ChannelLinear


class GridBranch(Module, grid_net.GridBranch):
    """Point-wise grid projections with a scalar router."""

    _channel_linear_cls = ChannelLinear


class FrameExpand(Module, grid_net.FrameExpand):
    """Expand the channel axis into frames."""


class FrameContract(Module, grid_net.FrameContract):
    """Contract the frame axis into channels."""


class _GridNet(Module):
    """Projector-dependent training and inference kernels."""

    _scalar_activation_cls = SwiGLU
    _focus_linear_cls = FocusLinear
    _grid_mlp_cls = GridMLP
    _grid_branch_cls = GridBranch
    _grid_product_cls = GridProduct

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._export_device: torch.device | None = None
        self._cuda_infer = cuda_infer_level() >= 1
        self._triton_train = triton_train_level() >= 1
        super().__init__(*args, **kwargs)
        self.register_load_state_dict_post_hook(_refresh_grid_projection)
        # A single wider projection reduces launch overhead for small
        # coefficient counts. Separate larger inputs to bound peak storage.
        self._combine_grid_projection = self.projector.coeff_dim // self.n_frames <= 25

    @property
    def _from_grid_t(self) -> torch.Tensor:
        """Expose the grid-major analysis as a view unless a kernel needs it packed."""
        if self._packed_analysis is not None:
            return self._packed_analysis
        return self._from_grid_mat.mT

    @torch.inference_mode(False)
    def _set_grid_projection(
        self,
        matrices: tuple[np.ndarray, np.ndarray] | None = None,
        *,
        antipodal_half: bool = False,
    ) -> None:
        """Bind kernels and their packed analysis to the current projection."""
        super()._set_grid_projection(matrices, antipodal_half=antipodal_half)
        self._grid_pair_fn = None
        self._grid_pair_train_fn = None
        self._full_readout = False
        self.register_buffer("_packed_analysis", None, persistent=False)
        if self.projector.to_grid_mat.dtype != torch.float32:
            return
        slots = self.projector.coeff_dim
        if self._cuda_infer:
            self._bind_cuda_product(slots)
        # Inversion uses disjoint parity tiles at every width. Ordinary
        # training grids cross the measured fusion threshold at 75 slots.
        if self._triton_train and (self._project_inversion or slots >= 75):
            from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
                TRITON_AVAILABLE,
            )

            if TRITON_AVAILABLE:
                from deepmd.execution.kernels.dpa4.gpu.nv.triton.grid_pair import (
                    grid_pair_train,
                )

                self._grid_pair_train_fn = grid_pair_train
        if self._grid_pair_fn is not None or self._grid_pair_train_fn is not None:
            self._packed_analysis = self._from_grid_mat.mT.contiguous()

    def _bind_cuda_product(self, slots: int) -> None:
        """Choose the CUDA product and its scalar quadrature convention."""
        from deepmd.execution.kernels.dpa4.gpu.nv.cuda.grid_pair import (
            FULL_READOUT_SLOTS,
            SUPPORTED_PARITY_SLOTS,
            SUPPORTED_SLOTS,
            coefficient_grid_pair,
            op_available,
        )

        if not op_available():
            return
        even = self._grid_even_count
        if even:
            supported = (slots, even) in SUPPORTED_PARITY_SLOTS
        else:
            supported = slots in SUPPORTED_SLOTS
        if not supported:
            return
        self._grid_pair_fn = coefficient_grid_pair
        if self._export_device is not None:
            self.set_export_device(self._export_device)
        full = not even or self.channels % 32 == 0
        if self._scalar_product_weight is None:
            self._full_readout = full
        elif self.projector.lebedev_precision < 2 * self.lmax:
            # The CUDA scalar readout uses quadrature on selected layouts
            # even if the channel width prevents fusion. With underintegration
            # this differs from the Haar contraction used in training.
            self._full_readout = slots in FULL_READOUT_SLOTS
        else:
            self._full_readout = full and self.n_frames != 1

    @property
    def _paired_projection(self) -> bool:
        return self.training and self._combine_grid_projection

    @property
    def _full_grid_scalar(self) -> bool:
        return self._full_readout and not self.training

    def set_export_device(self, device: torch.device) -> None:
        """Bind an available grid kernel to the deployment device."""
        self._export_device = device
        if self._grid_pair_fn is not None:
            self._grid_pair_fn = partial(self._grid_pair_fn, target_device=device)

    def _pair_grid(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Ordinary multi-branch products mix the fields before analysis.
        # Inversion-projected branches mix the resulting coefficients.
        kernel = self._grid_pair_train_fn if self.training else self._grid_pair_fn
        if self.training and kernel is not None:
            from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
                supports_tensor,
            )

            if not supports_tensor(left) or (left.shape[-1] // self.n_frames) % 32:
                kernel = None
        if (
            kernel is not None
            and (weights is None or self._project_inversion)
            and supports_block_kernels(self.training)
            and left.shape == right.shape
        ):
            coeff = kernel(
                left,
                right,
                self._to_grid_mat,
                self._from_grid_t,
                self.n_frames,
                self._grid_order,
                self._grid_even_count,
            )
            if coeff is not None:
                return self._mix_parity_branches(coeff, weights)
        return super()._pair_grid(left, right, weights)


class S2GridNet(_GridNet, grid_net.S2GridNet):
    """S2 grid net with an opt-in fused CUDA pair projection."""

    _projector_cls = S2GridProjector

    @torch.inference_mode(False)
    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        """Bind the recorded automatic quadrature before loading its matrices."""
        matrix = state_dict.get(prefix + "projector.to_grid_mat")
        if self._automatic_grid and matrix is not None:
            target = self.projector.to_grid_mat
            if self._restore_quadrature(matrix.shape[0]):
                self.projector.to(target).train(self.training)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class SO3GridNet(_GridNet, grid_net.SO3GridNet):
    """SO(3) grid net with an opt-in fused CUDA pair projection."""

    _projector_cls = SO3GridProjector
    _frame_expand_cls = FrameExpand
    _frame_contract_cls = FrameContract
