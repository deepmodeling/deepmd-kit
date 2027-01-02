# SPDX-License-Identifier: LGPL-3.0-or-later
"""Launch tables for DPA4 Triton kernels.

``LaunchTables`` resolves the current GPU. Runtime decisions override built-in
entries. A missing key has no decision, while ``None`` selects the default
path. Tile widths are measured for each shape.

Keys and launches
-----------------
* ``(focus_dim, lmax)`` selects pointwise kernels and stack GEMMs.
  Pointwise triples are ``(BLOCK_M, num_warps, num_stages)``. At
  ``focus_dim >= GATE_BMM_MIN_FOCUS_DIM`` cuBLAS projects the gate, so the
  gate kernel reads the sigmoid and no separate recompute kernel runs.
  ``point_recompute`` selects fused backward recomputation when it wins.
* ``(n_focus * focus_dim, lmax)`` selects rotation and flash backward.
  Rotation backward adds the mixer rank above
  ``ROTATE_MIX_BWD_BLOCK_MAX_RANK``. Forward rotation and per-edge flash
  launches are ``(num_warps, num_stages)``. A missing per-edge flash launch
  uses Triton's autotuner. Backward block triples prepend ``BLOCK_E`` and
  select the block schedule only when it clears the per-edge speed threshold.
* Each stack GEMM uses ``(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)``.
  Both stacks list forward m0 and m1 first. FP32 uses a combined backward,
  fp16x3 separate m0 and m1 backwards. The fused FP32 m0 gate omits ``BLOCK_N``.
  With no fusion decision the gate runs separately.
* A third key field of 1 separates packed flash edge launches from dense
  schedules, and parity m0 fusion choices from the ordinary GEMM baseline.
  A missing layout-specific entry uses the shared launch until tuning.

Only validated fp16x3 launches may replace FP32. A different parity layout
changes the kernel binary. Regenerate each table with the fp64 sweep after
kernel changes, since the Triton pipeliner can produce non-finite rows at
some launch sizes.
"""

from __future__ import (
    annotations,
)

import torch

from deepmd.execution.kernels.device.nv.launch.tables import (
    LaunchTables,
)
from deepmd.execution.kernels.device.nv.launch.triton_config_data import (
    BUILTIN_TILE_CONFIGS,
)

__all__ = [
    "GATE_BMM_MIN_FOCUS_DIM",
    "ROTATE_MIX_BWD_BLOCK_MAX_RANK",
    "TILE_CONFIG_FAMILIES",
    "flash_bwd_block_config",
    "flash_bwd_edge_config",
    "flash_bwd_edge_key",
    "gate_config",
    "gated_second_order_config",
    "has_tile_config",
    "point_config",
    "point_recompute_config",
    "point_train_config",
    "recompute_config",
    "register_tile_configs",
    "rotate_mix_bwd_block_config",
    "rotate_mix_bwd_block_key",
    "rotate_mix_fwd_config",
    "stack_fp16x3_configs",
    "stack_fp32_configs",
    "stack_m0_gate_config",
    "stack_m0_gate_key",
]

# Per-focus channel width at or above which the gate sigmoid projection and
# the gate-logit contraction are delegated to cuBLAS batched matmuls.
GATE_BMM_MIN_FOCUS_DIM = 96

# Highest mixer rank the shape-keyed ``rotate_mix_bwd_block`` entries cover.
# The sweep of that family ran at rank one and re-judged the recorded entries
# at rank two; a wider mixer is looked up under its own rank-bearing key.
ROTATE_MIX_BWD_BLOCK_MAX_RANK = 2

TILE_CONFIG_FAMILIES = (
    "gate",
    "recompute",
    "point",
    "point_train",
    "point_recompute",
    "gated_second_order",
    "rotate_mix_fwd",
    "flash_bwd_block",
    "flash_bwd_edge",
    "rotate_mix_bwd_block",
    "stack_fp32",
    "stack_fp32_parity",
    "stack_m0_gate",
    "stack_fp16x3",
    "stack_fp16x3_parity",
)

_POINTWISE_FALLBACK = (16, 8, 2)
_ROTATE_MIX_FWD_DEFAULT = (2, 2)
_STACK_GEMM_DEFAULT = (64, 64, 32, 4, 2)
_STACK_FP32_DEFAULT = (_STACK_GEMM_DEFAULT,) * 3

_TABLES = LaunchTables(TILE_CONFIG_FAMILIES, BUILTIN_TILE_CONFIGS)


# The deployment target and its completed sweep decisions are fixed for
# a trace. Only the selected launch, never the mutable maps, enters the graph.
@torch.compiler.assume_constant_result
def _lookup(
    family: str, key: tuple[int, ...], device: torch.device | None = None
) -> tuple | None:
    return _TABLES.entries(family, device).get(key)


def register_tile_configs(
    family: str, entries: dict[tuple[int, ...], tuple | None]
) -> None:
    """Record decisions on the current GPU. ``None`` keeps the default path."""
    _TABLES.entries(family).update(entries)


@torch.compiler.assume_constant_result
def has_tile_config(family: str, key: tuple[int, ...]) -> bool:
    """Return whether a decision is available, including an explicit default."""
    return key in _TABLES.entries(family)


def gate_config(focus_dim: int, lmax: int) -> tuple[int, int, int]:
    """Return the gate forward launch."""
    return _lookup("gate", (focus_dim, lmax)) or _POINTWISE_FALLBACK


def recompute_config(focus_dim: int, lmax: int) -> tuple[int, int, int]:
    """Return the separate sigmoid recomputation launch."""
    return _lookup("recompute", (focus_dim, lmax)) or _POINTWISE_FALLBACK


def point_config(focus_dim: int, lmax: int) -> tuple[int, int, int]:
    """Return the backward pointwise launch."""
    return _lookup("point", (focus_dim, lmax)) or _POINTWISE_FALLBACK


def point_train_config(focus_dim: int, lmax: int) -> tuple[int, int, int]:
    """Use the inference point launch when training has no dedicated tile."""
    return _lookup("point_train", (focus_dim, lmax)) or point_config(focus_dim, lmax)


def gated_second_order_config(focus_dim: int, lmax: int) -> tuple[int, int, int]:
    """Return the double-backward launch of a gated layer."""
    return _lookup("gated_second_order", (focus_dim, lmax)) or _POINTWISE_FALLBACK


def point_recompute_config(focus_dim: int, lmax: int) -> tuple[int, int, int] | None:
    """Return the fused backward launch or keep separate projection and point work."""
    # The wide gate rounds both the batched projection and sigmoid to the
    # operand precision. A register dot cannot reproduce that computation.
    if focus_dim >= GATE_BMM_MIN_FOCUS_DIM:
        return None
    return _lookup("point_recompute", (focus_dim, lmax))


def rotate_mix_fwd_config(c_wide: int, lmax: int) -> tuple[int, int]:
    """Return the rotate-and-mix forward launch."""
    return _lookup("rotate_mix_fwd", (c_wide, lmax)) or _ROTATE_MIX_FWD_DEFAULT


def flash_bwd_block_config(c_wide: int, lmax: int) -> tuple[int, int, int] | None:
    """Return the block launch or keep the per-edge flash backward kernel."""
    return _lookup("flash_bwd_block", (c_wide, lmax))


def flash_bwd_edge_key(c_wide: int, lmax: int, packed: bool) -> tuple[int, ...]:
    """Separate packed launches from the dense block-versus-edge comparison."""
    return (c_wide, lmax, 1) if packed else (c_wide, lmax)


def flash_bwd_edge_config(
    c_wide: int, lmax: int, packed: bool
) -> tuple[int, int] | None:
    """Return the per-edge launch or use Triton's first-call autotuner."""
    key = flash_bwd_edge_key(c_wide, lmax, packed)
    if packed and not has_tile_config("flash_bwd_edge", key):
        key = (c_wide, lmax)
    return _lookup("flash_bwd_edge", key)


def rotate_mix_bwd_block_key(
    c_wide: int, lmax: int, rank: int | None = None
) -> tuple[int, ...]:
    """Share the low-rank sweep and measure wider mixers independently."""
    if rank is None or int(rank) <= ROTATE_MIX_BWD_BLOCK_MAX_RANK:
        return c_wide, lmax
    return c_wide, lmax, int(rank)


def rotate_mix_bwd_block_config(
    c_wide: int, lmax: int, rank: int | None = None
) -> tuple[int, int, int] | None:
    """Return the block launch or keep the per-edge rotation backward kernel."""
    return _lookup("rotate_mix_bwd_block", rotate_mix_bwd_block_key(c_wide, lmax, rank))


def stack_fp32_configs(
    focus_dim: int, lmax: int, parity: bool = False
) -> tuple[
    tuple[int, int, int, int, int],
    tuple[int, int, int, int, int],
    tuple[int, int, int, int, int],
]:
    """Only a missing parity key falls back to the plain FP32 table."""
    key = (focus_dim, lmax)
    if parity and has_tile_config("stack_fp32_parity", key):
        return _lookup("stack_fp32_parity", key) or _STACK_FP32_DEFAULT
    return _lookup("stack_fp32", key) or _STACK_FP32_DEFAULT


def stack_fp16x3_configs(
    focus_dim: int,
    lmax: int,
    parity: bool = False,
    *,
    device: torch.device | None = None,
) -> (
    tuple[
        tuple[int, int, int, int, int],
        tuple[int, int, int, int, int],
        tuple[int, int, int, int, int],
        tuple[int, int, int, int, int],
    ]
    | None
):
    """Use only launches validated for the requested parity layout and device."""
    family = "stack_fp16x3_parity" if parity else "stack_fp16x3"
    return _lookup(family, (focus_dim, lmax), device)


def stack_m0_gate_key(focus_dim: int, lmax: int, parity: bool) -> tuple[int, ...]:
    """Compare fusion against the matching parity-specific m0 GEMM."""
    return (focus_dim, lmax, 1) if parity else (focus_dim, lmax)


def stack_m0_gate_config(
    focus_dim: int, lmax: int, parity: bool
) -> tuple[int, int, int, int] | None:
    """Return the fused m0 gate launch or keep separate GEMM and gate kernels."""
    if focus_dim >= GATE_BMM_MIN_FOCUS_DIM:
        return None
    key = stack_m0_gate_key(focus_dim, lmax, parity)
    if parity and not has_tile_config("stack_m0_gate", key):
        key = (focus_dim, lmax)
    return _lookup("stack_m0_gate", key)
