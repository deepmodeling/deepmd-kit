# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 grid nets with the optional fused pair projections."""

from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.descriptor.dpa4_nn import (
    grid_net,
    projection,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.kernels.dispatch import (
    cuda_infer_level,
    triton_train_level,
)
from deepmd.execution.runtime.precision import (
    supports_block_kernels,
)

from .activation import (
    SwiGLU,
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


def _host_array(value: Any) -> np.ndarray:
    """Copy a tensor or array attribute into host memory."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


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

    projector = module.projector
    if projector.n_frames != 1 or module._project_inversion or projector.lmax > 6:
        return
    points, weights = product_quadrature(projector.lmax)
    to_original = _host_array(module._to_grid_mat)
    from_original = _host_array(module._from_grid_mat)
    dtype = to_original.dtype
    slots = int(to_original.shape[1])

    def product_tensor(synthesis: np.ndarray, analysis: np.ndarray) -> np.ndarray:
        synthesis = synthesis.astype(np.float64)
        products = synthesis[:, :, None] * synthesis[:, None, :]
        tensor = analysis.astype(np.float64) @ products.reshape(len(synthesis), -1)
        return tensor.reshape(slots, slots, slots)

    # The actual checkpoint can use a deliberately underintegrated grid, or a
    # truncated order layout. Compare every coefficient of its bilinear map.
    original = product_tensor(to_original, from_original)
    parity = np.zeros(slots, dtype=np.int64)
    parity[_host_array(module._grid_odd).astype(np.int64)] = 1
    retained = (
        parity[:, None, None] ^ parity[None, :, None] ^ parity[None, None, :]
    ) == 0
    scale = float(np.abs(original[retained]).max()) if retained.any() else 0.0
    # A single-branch grid branch is a plain bilinear product: the router
    # softmax is identically one and the channel projections act on the
    # operands, so the coefficient-slot parity split still applies. Multi-branch
    # routing mixes branch values after the product and is excluded.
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
        tensor = product_tensor(*matrices)
        if halved:
            # The parity kernel evaluates only the retained parity triples; the
            # omitted ones are zero for an inversion-closed rule, a property of
            # the checkpoint grid itself rather than of the halved candidate.
            agrees = np.allclose(
                tensor[retained], original[retained], rtol=2e-7, atol=1e-7
            ) and bool(np.abs(original[~retained]).max(initial=0.0) <= 1e-6 * scale)
        else:
            agrees = np.allclose(tensor, original, rtol=2e-7, atol=1e-7)
        if not agrees:
            continue
        module._set_grid_projection(matrices)
        if halved:
            # ``_set_grid_projection`` derives the flag from the projector; the
            # halved grid is closed under inversion by construction, so the
            # parity kernel serves it and the pair binding must follow.
            module._project_inversion = True
            module.grid_op.project_inversion = True
            _bind_grid_pair(module)
        return


def _refresh_grid_projection(module: Any, incompatible_keys: Any) -> None:
    """Rebuild derived matrices after the saved projector buffers are loaded."""
    module._set_grid_projection()


def _bind_grid_pair(module: Any) -> None:
    """Bind the fused coefficient-grid pair operators that serve the layout.

    The inference operator (CUDA, register-resident walk) and the training
    operator (Triton tensor-core sandwich with analytic first and second
    order) are independent bindings; ``_pair_grid`` dispatches on the
    training mode. The training binding follows the measured crossover:
    unprojected grids below 75 slots retain the compiler composition.
    Inversion-projected products use disjoint parity tiles at every width,
    avoiding grid fields in the forward and both derivative orders.
    """
    if module.projector.to_grid_mat.dtype is not torch.float32:
        return
    module._kernel_policy = supports_block_kernels
    slots = int(module.projector.to_grid_mat.shape[1])
    if cuda_infer_level() >= 1:
        from deepmd.execution.kernels.dpa4.gpu.nv.cuda.grid_pair import (
            bind_grid_pair,
        )

        even_count = module._grid_even_count if module._project_inversion else 0
        bind_grid_pair(module, even_count)
    if triton_train_level() >= 1 and (module._project_inversion or slots >= 75):
        from deepmd.execution.kernels.dpa4.gpu.nv.triton.grid_pair import (
            GRID_PAIR_TRITON_AVAILABLE,
            grid_pair_train,
        )

        if GRID_PAIR_TRITON_AVAILABLE:
            module._grid_pair_train_fn = grid_pair_train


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
        super().__init__(*args, **kwargs)
        self.register_load_state_dict_post_hook(_refresh_grid_projection)
        _bind_grid_pair(self)


class S2GridNet(_GridNet, grid_net.S2GridNet):
    """S2 grid net with an opt-in fused CUDA pair projection."""

    _projector_cls = S2GridProjector


class SO3GridNet(_GridNet, grid_net.SO3GridNet):
    """SO(3) grid net with an opt-in fused CUDA pair projection."""

    _projector_cls = SO3GridProjector
    _frame_expand_cls = FrameExpand
    _frame_contract_cls = FrameContract
