# SPDX-License-Identifier: LGPL-3.0-or-later
"""Launch configurations for cuTile graph and DPA4 kernels.

Each configuration selects the edge tile width and target block occupancy.
Per-device measurements take precedence over built-in tables. Unswept
shapes use their family's default.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.execution.kernels.device.nv.launch.cutile_config_data import (
    BUILTIN_TILE_CONFIGS,
    LaunchConfig,
)
from deepmd.execution.kernels.device.nv.launch.tables import (
    LaunchTables,
)

if TYPE_CHECKING:
    import torch

try:
    from cuda import tile as _cuda_tile
except ImportError:
    CUTILE_AVAILABLE = False
else:
    CUTILE_AVAILABLE = hasattr(_cuda_tile, "kernel")

__all__ = [
    "CUTILE_AVAILABLE",
    "TILE_CONFIG_FAMILIES",
    "LaunchConfig",
    "has_tile_config",
    "register_tile_configs",
    "tile_config",
]


# Forward and backward have independent traversal and register requirements.
# The shape-independent kernels leave occupancy to the compiler.
_DEFAULTS: dict[str, LaunchConfig] = {
    "rotate_mix_fwd": LaunchConfig(tile=64, occupancy=2),
    "rotate_mix_bwd": LaunchConfig(tile=8, occupancy=2),
    "mixing_stack_fwd": LaunchConfig(tile=32, occupancy=2),
    "mixing_stack_bwd": LaunchConfig(tile=32, occupancy=2),
    "flash_fwd": LaunchConfig(tile=32, occupancy=2),
    "flash_bwd": LaunchConfig(tile=16, occupancy=2),
    "wigner_monomials": LaunchConfig(tile=256),
    "force_assembly": LaunchConfig(tile=16),
}

TILE_CONFIG_FAMILIES = tuple(_DEFAULTS)
_TABLES = LaunchTables(TILE_CONFIG_FAMILIES, BUILTIN_TILE_CONFIGS)


def tile_config(
    family: str, key: tuple[int, ...] = (), *, device: torch.device | None = None
) -> LaunchConfig:
    """Resolve a measured or built-in launch, or use the family default."""
    return _TABLES.entries(family, device).get(key) or _DEFAULTS[family]


def has_tile_config(family: str, key: tuple[int, ...] = ()) -> bool:
    """Return whether a decision is available, including an explicit default."""
    return key in _TABLES.entries(family)


def register_tile_configs(
    family: str, key: tuple[int, ...], config: LaunchConfig | None
) -> None:
    """Record one decision for the current GPU. ``None`` selects the default."""
    _TABLES.entries(family)[key] = config
