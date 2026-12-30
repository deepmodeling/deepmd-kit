# SPDX-License-Identifier: LGPL-3.0-or-later
"""Factory binding the cuTile operators into the SO(2) convolution value path.

The value path replaces the dense rotate-to-local, radial degree mixing and
multi-layer gated mixing of ``so2_message`` with two operators, returning the
same pre-rotate-back per-focus local features the aggregation consumes.

Supported configuration
-----------------------
The focus width is a tile extent and must be a power of two. The radial
mixer must be rank-one ``degree_channel``, giving one scalar per degree
pair. Two-source messages and competition across multiple focus streams
use the dense path.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch
from torch import (
    Tensor,
)

from deepmd.execution.kernels.dpa4.so2 import (
    mixing_stack_supported,
    mixing_weights,
    uniform_mixer,
    value_radial_inputs,
)
from deepmd.execution.kernels.launch.gpu.nv.cutile_configs import (
    CUTILE_AVAILABLE,
)

from .codegen import (
    next_pow2,
)
from .so2_mixing_stack import (
    so2_mixing_stack,
)
from .so2_rotate_mix import (
    so2_rotate_mix,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
        SO2Convolution,
    )

__all__ = ["make_cutile_value_path", "value_layout_supported"]

_MAX_LMAX = 6


def value_layout_supported(lmax: int, focus_dim: int) -> bool:
    """Check degree and tile extent for rotation and the mixing stack."""
    return (
        1 <= lmax <= _MAX_LMAX and focus_dim > 0 and focus_dim == next_pow2(focus_dim)
    )


class CuTileValuePath:
    """Run the SO(2) value path of one convolution through the cuTile operators.

    The outputs match those of ``_local_message``. The operator returns
    the per-focus local features ``(E, F, D_m, Cf)`` and the projected radial
    features whose ``l = 0`` slice feeds the attention aggregation.

    The stacked weights are assembled from the live parameters on every call and
    are never cached: the first call may run inside a ``make_fx`` fake-tensor
    trace, where a cache would capture fake weights, and the parameters
    themselves change whenever a checkpoint is loaded or a training run reaches
    its next validation. The assembly is a short chain of parameter-only
    operations that the compile pipeline folds out of the hot path, and the
    padding and fp16 split that follow it happen inside the operator, where a
    compiler cannot elide the narrowing.
    """

    def __init__(self, conv: SO2Convolution) -> None:
        self._conv = conv

    def __call__(
        self, x: Tensor, edge_cache: EdgeCache, radial_feat: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Project per-degree radial features and rotate dense Wigner blocks.

        The cuTile binding consumes the original three-dimensional features.
        Precomposed mixer and attention coefficients use other bindings.
        """
        if radial_feat.ndim != 3:
            raise ValueError(
                "cuTile requires radial features with shape (E, lmax + 1, C), "
                f"got {tuple(radial_feat.shape)}"
            )
        conv = self._conv
        n_edge = edge_cache.src.shape[0]
        w0, w1, gw = mixing_weights(conv, differentiable=False, compact_parity=False)

        rad_feat, compact, basis, _ = value_radial_inputs(conv, radial_feat)
        u0 = so2_rotate_mix(
            x.contiguous(),
            edge_cache.src,
            edge_cache.D_full,
            compact.contiguous(),
            basis.contiguous(),
            conv.lmax,
            conv.so2_focus_dim,
            conv.n_focus,
        )
        x_local = so2_mixing_stack(u0, w0, w1, gw, conv.lmax, conv.so2_focus_dim)
        return (
            x_local.view(n_edge, conv.n_focus, 3 * conv.lmax + 1, conv.so2_focus_dim),
            rad_feat,
        )


def _is_supported(conv: SO2Convolution) -> bool:
    """Return whether ``conv`` matches the configuration the cuTile path serves.

    The block layout is decided before any submodule is inspected. A convolution
    outside the layout may not have built the SO(2) stack at all -- a Cartesian
    edge frame skips it entirely -- and the contract of this predicate is to
    decline, never to raise: the caller falls back to the dense reference.
    """
    if (
        conv.mmax != 1
        or not value_layout_supported(conv.lmax, conv.so2_focus_dim)
        or conv.mixing_layers < 2
        or conv.edge_cartesian
        or not conv.needs_local_frame
        or conv.node_wise_grid_product is not None
        or (conv.focus_compete and conv.n_focus > 1)
        # The rotate-mix operator gathers only the source rows.
        or conv.two_source_message
    ):
        return False
    mixer = conv.radial_degree_mixer
    return (
        mixer is not None
        and uniform_mixer(mixer)
        and mixer.rank == 1
        and conv.so2_linears[0].weight_m0.dtype is torch.float32
        and mixing_stack_supported(conv)
    )


def make_cutile_value_path(conv: SO2Convolution) -> CuTileValuePath | None:
    """Build the cuTile value-path entry for a convolution block.

    Parameters
    ----------
    conv : SO2Convolution
        The convolution block to accelerate.

    Returns
    -------
    CuTileValuePath or None
        The entry callable when ``cuda.tile`` is available and ``conv`` matches
        the supported configuration; otherwise ``None``, and the caller keeps the
        dense reference path.
    """
    if not CUTILE_AVAILABLE or not _is_supported(conv):
        return None
    return CuTileValuePath(conv)
