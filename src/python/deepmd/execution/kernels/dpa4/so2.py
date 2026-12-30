# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared tensor layouts and eligibility for fused SO(2) kernels."""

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

from deepmd.dpmodel.descriptor.dpa4_nn.activation import (
    GatedActivation,
)
from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
    compact_degree_kernel_layout,
)
from deepmd.dpmodel.nn.network import (
    Identity,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
        DynamicRadialDegreeMixer,
        SO2Convolution,
    )


def uniform_mixer(mixer: DynamicRadialDegreeMixer) -> bool:
    """Whether all degree pairs use the same low-rank channel basis."""
    return mixer.mode == "degree_channel" and mixer.rank > 0


def rotate_mix_supported(conv: SO2Convolution) -> bool:
    """Check the reduced rotation and radial mixer of a fused value stream."""
    if conv.edge_cartesian or not conv.mixing_layers:
        return False
    mixer = conv.radial_degree_mixer
    return (
        conv.mmax == 1
        and 1 <= conv.lmax <= 6
        and conv.so2_focus_dim in (32, 64, 96, 128)
        and conv.node_wise_grid_product is None
        and conv.so2_linears[0].weight_m0.dtype is torch.float32
        and (mixer is None or (mixer.mode == "degree_channel" and 1 <= mixer.rank <= 4))
    )


def mixing_stack_supported(conv: SO2Convolution) -> bool:
    """Check the fixed-width gated stack with an identity final layer."""
    if conv.mixing_layers < 2 or conv.use_so2_attn_res or conv.layer_scale:
        return False
    if any(not isinstance(norm, Identity) for norm in conv.so2_inter_norms):
        return False
    if any(linear.bias0 is not None for linear in conv.so2_linears):
        return False
    if any(
        linear.in_channels != conv.so2_focus_dim
        or linear.out_channels != conv.so2_focus_dim
        for linear in conv.so2_linears
    ):
        return False
    for layer in range(conv.mixing_layers - 1):
        gate = conv.non_linearities[layer]
        if not isinstance(gate, GatedActivation) or gate.activation_function != "silu":
            return False
    return isinstance(conv.non_linearities[-1], Identity)


def value_path_supported(conv: SO2Convolution) -> bool:
    """Check the fused local value stream shared by Triton and CUDA training."""
    return rotate_mix_supported(conv) and mixing_stack_supported(conv)


def mixing_weights(
    conv: SO2Convolution, *, differentiable: bool, compact_parity: bool = True
) -> tuple[Tensor, Tensor, Tensor]:
    """Assemble the SO(2) block weights and gate projections per layer.

    Returns ``(w0_all, w1_all, gw_all)`` with shapes
    ``(n_layers, F, M0, M0)``, ``(n_layers, F, M1, M1)`` and
    ``(n_gated, F, Cf, lmax * Cf)``, all in the ``(in, out)`` convention.
    Kernels with compact parity storage read one of the two identical
    diagonal blocks of the parity-preserving ``|m| = 1`` map.
    """
    m0 = (conv.lmax + 1) * conv.so2_focus_dim
    m1 = (1 if conv.parity and compact_parity else 2) * conv.lmax * conv.so2_focus_dim
    w0_list, w1_list = [], []
    for linear in conv.so2_linears:
        weight = linear._build_so2_weight()
        if not differentiable:
            weight = weight.detach()
        weight = weight.permute(1, 0, 2)  # (F, D_m*Cf, D_m*Cf)
        w0_list.append(weight[:, :m0, :m0])
        w1_list.append(weight[:, m0 : m0 + m1, m0 : m0 + m1])
    return (
        torch.stack(w0_list).contiguous(),
        torch.stack(w1_list).contiguous(),
        gate_weights(conv, differentiable=differentiable),
    )


def gate_weights(conv: SO2Convolution, *, differentiable: bool) -> Tensor:
    """Pack the gated layers as (n_gated, F, Cf, lmax * Cf)."""
    gates = []
    for activation in conv.non_linearities:
        if isinstance(activation, GatedActivation):
            gate = activation.gate_linear.weight
            if not differentiable:
                gate = gate.detach()
            gates.append(
                gate.view(
                    conv.so2_focus_dim,
                    conv.n_focus,
                    conv.lmax * conv.so2_focus_dim,
                ).permute(1, 0, 2)
            )
    return torch.stack(gates).contiguous()


def split_precomposed_radial(
    conv: SO2Convolution, radial_feat: Tensor
) -> tuple[Tensor, Tensor]:
    """Split block-precomposed radial coefficients into the mixer and attention terms.

    Parameters
    ----------
    conv : SO2Convolution
        The convolution consuming the coefficients.
    radial_feat : Tensor
        Compact degree kernel followed by the ``l = 0`` radial features
        or their precomposed single-head logit.

    Returns
    -------
    kc : Tensor
        Compact degree kernel with shape (E, n_kc), a strided view.
    rad_l0 : Tensor
        ``l = 0`` radial features with shape (E, 1, C_wide), a strided view
        standing in for the per-degree features, of which every consumer of a
        precomposed block reads only the ``l = 0`` row. The precomposed
        single-head logit occupies one column with shape (E, 1).

    Raises
    ------
    ValueError
        If the packed width differs from the mixer and attention widths.
    """
    n_kc = conv.radial_degree_mixer.proj_out_dim
    attention_width = 1 if conv._precomposed_radial_logit else conv.hidden_channels
    if radial_feat.shape[1] != n_kc + attention_width:
        raise ValueError(
            f"precomposed radial coefficients must have width {n_kc} + "
            f"{attention_width}; got {radial_feat.shape[1]}"
        )
    if conv._precomposed_radial_logit:
        return radial_feat[:, :n_kc], radial_feat[:, n_kc:]
    return radial_feat[:, :n_kc], radial_feat[:, None, n_kc:]


def degree_kernel(
    conv: SO2Convolution, rad_feat: Tensor
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Build the radial operands from projected or precomposed features.

    Returns the radial features for attention, the compact edge kernel, its
    channel-basis matrix and the mixer rank. With no mixer, the kernel is the
    full radial feature tensor and the basis is an unused placeholder.
    """
    mixer = conv.radial_degree_mixer
    if mixer is None:
        return rad_feat, rad_feat, rad_feat.new_zeros(1), 0
    if rad_feat.ndim == 2:
        kc, rad_feat = split_precomposed_radial(conv, rad_feat)
    else:
        kc = torch.matmul(rad_feat.flatten(1), mixer.weight)
    basis = mixer.channel_basis
    rows = mixer.rank
    if basis.shape != (rows, mixer.channels):
        raise ValueError(
            f"expected channel basis with shape {(rows, mixer.channels)}, "
            f"got {tuple(basis.shape)}"
        )
    layout = compact_degree_kernel_layout(conv.lmax, 1, mixer.rank)
    if kc.shape[1] != layout.projection_width:
        raise ValueError(
            f"expected {layout.projection_width} compact degree columns, got {kc.shape[1]}"
        )
    return rad_feat, kc, basis, mixer.rank


def value_radial_inputs(
    conv: SO2Convolution, radial_feat: Tensor
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Project the value stream's radial inputs and flatten the channel basis."""
    if radial_feat.ndim != 2 and conv.radial_hidden_proj is not None:
        radial_feat = conv.radial_hidden_proj(radial_feat)
    rad_feat, kc, basis, rank = degree_kernel(conv, radial_feat)
    return rad_feat, kc, basis.flatten(), rank


def value_wigner_operand(conv: SO2Convolution, edge_cache: EdgeCache) -> Tensor:
    """Wigner operand of the value and attention streams.

    The dense block-diagonal blocks are the general interface: the array-API
    rotation, the dense rotation kernels and the zonal coupling gather all read
    arbitrary entries of them. A block whose fused inference path reads only the
    structural non-zeros never needs them, and the operators consume one packed
    run per edge instead (see :mod:`.triton.sezm.wigner_packed`). The transposed
    rotate-back of the attention span reads the same run. A slot addresses an entry
    ``(row, column)`` of ``D``, and ``Dt = D^T`` at ``(column, row)`` is that
    slot.

    Parameters
    ----------
    conv : SO2Convolution
        The convolution block whose value stream is being evaluated.
    edge_cache : EdgeCache
        The step's edge feature cache.

    Returns
    -------
    Tensor
        Dense blocks with shape (E, D, D), or packed runs with shape
        (E, 3 D - 2).

    Raises
    ------
    RuntimeError
        If the dense blocks were skipped and the active mode binds no provider
        for the packed runs.
    """
    if edge_cache.D_full is not None:
        return edge_cache.D_full
    provider = (
        getattr(conv, "_cuda_value_train", None)
        if getattr(conv, "training", False)
        else getattr(conv, "_inference_runs", None)
    )
    if provider is None:
        raise RuntimeError(
            "the value stream has no Wigner operand: the dense blocks were "
            "skipped and the active mode binds no packed-run provider"
        )
    return provider.edge_runs(edge_cache)
