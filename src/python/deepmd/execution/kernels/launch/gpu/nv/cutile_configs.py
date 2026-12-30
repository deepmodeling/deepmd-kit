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

from deepmd.execution.kernels.launch.autotune import (
    LaunchTables,
)

from .cutile_config_data import (
    BUILTIN_TILE_CONFIGS,
    LaunchConfig,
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


#: One family per launchable kernel. Forward and backward tune independently:
#: they differ in grid shape, in live-tile count and often in traversal order.
TILE_CONFIG_FAMILIES = (
    "rotate_mix_fwd",
    "rotate_mix_bwd",
    "mixing_stack_fwd",
    "mixing_stack_bwd",
    "flash_fwd",
    "flash_bwd",
    "wigner_monomials",
    "force_assembly",
)

#: Family defaults. Each is a modest tile at an occupancy of two, the setting that
#: never collapsed on any shape measured: the compiler's own choice regularly
#: over-allocates shared memory, and higher occupancies spill. The two
#: shape-independent families are latency bound rather than register bound and are
#: left to the compiler.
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

_TABLES = LaunchTables(TILE_CONFIG_FAMILIES, BUILTIN_TILE_CONFIGS)


def tile_config(
    family: str, key: tuple[int, ...] = (), *, device: torch.device | None = None
) -> LaunchConfig:
    """Return the launch configuration of one kernel on the running GPU.

    Parameters
    ----------
    family : str
        A member of :data:`TILE_CONFIG_FAMILIES`.
    key : tuple[int, ...]
        Shape key: ``(lmax, focus_dim)`` for the SO(2) kernels, empty for the
        shape-independent ones.
    device : torch.device, optional
        Device of the input tensor. A sweep defaults to its active device.

    Returns
    -------
    LaunchConfig
        The registered entry, else the built-in entry for this GPU, else the
        family default.

    Raises
    ------
    KeyError
        If ``family`` is not a known family.
    """
    return _TABLES.entries(family, device).get(key) or _DEFAULTS[family]


def has_tile_config(family: str, key: tuple[int, ...] = ()) -> bool:
    """Return whether ``key`` was ever swept for ``family`` on this GPU."""
    return key in _TABLES.entries(family)


def register_tile_configs(
    family: str, key: tuple[int, ...], config: LaunchConfig | None
) -> None:
    """Install a launch configuration for the current process.

    Parameters
    ----------
    family : str
        A member of :data:`TILE_CONFIG_FAMILIES`.
    key : tuple[int, ...]
        Shape key the configuration applies to.
    config : LaunchConfig or None
        The configuration to install, or ``None`` to record that the family
        default is the measured optimum.

    Raises
    ------
    KeyError
        If ``family`` is not a known family.
    ValueError
        If the tile width is not a power of two.
    """
    if config is not None and (config.tile <= 0 or config.tile & (config.tile - 1)):
        raise ValueError(f"tile width must be a power of two, got {config.tile}")
    _TABLES.entries(family)[key] = config
