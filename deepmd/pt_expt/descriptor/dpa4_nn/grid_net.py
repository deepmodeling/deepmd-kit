# SPDX-License-Identifier: LGPL-3.0-or-later
"""pt_expt DPA4 grid nets with the optional fused pair projections."""

from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import S2GridNet as S2GridNetDP
from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import SO3GridNet as SO3GridNetDP
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.kernels.utils import (
    cuda_infer_level,
    triton_train_level,
)


def prepare_sphere_grid(module: Any) -> None:
    """Substitute a smaller quadrature only if its full product tensor agrees."""
    from deepmd.dpmodel.utils.lebedev import (
        product_quadrature,
    )

    projector = module.projector
    if projector.n_frames != 1 or module._project_inversion or projector.lmax > 6:
        return
    points, weights = product_quadrature(projector.lmax)
    if len(points) >= module._grid_size:
        return
    to_grid, from_grid = projector.sphere_projection_matrices(points, weights)
    dtype = module._to_grid_mat.detach().numpy().dtype
    matrices = (
        np.ascontiguousarray(to_grid, dtype=dtype),
        np.ascontiguousarray(from_grid, dtype=dtype),
    )

    def product_tensor(synthesis: np.ndarray, analysis: np.ndarray) -> np.ndarray:
        synthesis = synthesis.astype(np.float64)
        products = synthesis[:, :, None] * synthesis[:, None, :]
        return analysis.astype(np.float64) @ products.reshape(len(synthesis), -1)

    # The actual checkpoint can use a deliberately underintegrated grid, or a
    # truncated order layout. Compare every coefficient of its bilinear map.
    original = product_tensor(
        module._to_grid_mat.detach().numpy(), module._from_grid_mat.detach().numpy()
    )
    if np.allclose(product_tensor(*matrices), original, rtol=2e-7, atol=1e-7):
        module._set_grid_projection(matrices)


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
    slots = int(module.projector.to_grid_mat.shape[1])
    if cuda_infer_level() >= 1:
        from deepmd.pt_expt.kernels.cuda.dpa4.grid_pair import (
            bind_grid_pair,
        )

        even_count = module._grid_even_count if module._project_inversion else 0
        bind_grid_pair(module, even_count)
    if triton_train_level() >= 1 and (module._project_inversion or slots >= 75):
        from deepmd.pt_expt.kernels.triton.sezm.grid_pair import (
            GRID_PAIR_TRITON_AVAILABLE,
            grid_pair_train,
        )

        if GRID_PAIR_TRITON_AVAILABLE:
            module._grid_pair_train_fn = grid_pair_train


@torch_module
class S2GridNet(S2GridNetDP):
    """S2 grid net with an opt-in fused CUDA pair projection."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.register_load_state_dict_post_hook(_refresh_grid_projection)
        _bind_grid_pair(self)


@torch_module
class SO3GridNet(SO3GridNetDP):
    """SO(3) grid net with an opt-in fused CUDA pair projection."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.register_load_state_dict_post_hook(_refresh_grid_projection)
        _bind_grid_pair(self)
