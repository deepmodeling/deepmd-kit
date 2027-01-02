# SPDX-License-Identifier: LGPL-3.0-or-later
"""Built-in cuTile launches for DPA4 and graph kernels.

SO(2) kernels use ``(lmax, focus_dim)``. Wigner monomials and force assembly
use ``()``. An explicit ``None`` selects the family default. An absent key
has no recorded decision.

``LaunchTables`` selects the longest device-name prefix that ends at a space
or at the end of the name. See ``cutile_configs`` for family defaults.
Regenerate with ``python tools/kernels/sweep_cutile_dpa4.py --lmax 2 --cf 32``
for each layout. Measurements use 8000 local atoms, 216000 extended atoms
and 1264000 edges with TF32 disabled.
"""

from __future__ import (
    annotations,
)

import dataclasses

__all__ = ["BUILTIN_TILE_CONFIGS", "LaunchConfig"]


@dataclasses.dataclass(frozen=True)
class LaunchConfig:
    """Tile width and occupancy hint of one kernel launch.

    Attributes
    ----------
    tile : int
        Edges per block, or per segment-walk iteration. Must be a power of two.
    occupancy : int
        Blocks per multiprocessor the compiler must accommodate; ``0`` leaves the
        choice to the compiler.
    """

    tile: int
    occupancy: int = 0

    def __post_init__(self) -> None:
        if self.tile <= 0 or self.tile & (self.tile - 1):
            raise ValueError(f"tile width must be a power of two, got {self.tile}")

    @property
    def hints(self) -> dict[str, int]:
        """Return the keyword hints to apply to the kernel."""
        return {"occupancy": self.occupancy} if self.occupancy else {}


BUILTIN_TILE_CONFIGS: dict[
    str, dict[str, dict[tuple[int, ...], LaunchConfig | None]]
] = {
    "NVIDIA RTX PRO 6000 Blackwell": {
        "rotate_mix_fwd": {
            (1, 32): LaunchConfig(tile=64, occupancy=3),
            (2, 32): LaunchConfig(tile=64, occupancy=2),
            (2, 64): LaunchConfig(tile=32, occupancy=0),
            (2, 128): LaunchConfig(tile=32, occupancy=2),
            (3, 32): LaunchConfig(tile=32, occupancy=0),
            (3, 64): LaunchConfig(tile=32, occupancy=2),
        },
        "rotate_mix_bwd": {
            (1, 32): LaunchConfig(tile=8, occupancy=4),
            (2, 32): LaunchConfig(tile=8, occupancy=3),
        },
        "mixing_stack_fwd": {
            (1, 32): LaunchConfig(tile=32, occupancy=3),
            (2, 32): LaunchConfig(tile=32, occupancy=0),
        },
        "mixing_stack_bwd": {
            (1, 32): LaunchConfig(tile=32, occupancy=3),
            (2, 32): LaunchConfig(tile=32, occupancy=2),
        },
        "flash_fwd": {
            (1, 32): LaunchConfig(tile=16, occupancy=3),
            (2, 32): LaunchConfig(tile=16, occupancy=4),
        },
        "flash_bwd": {
            (1, 32): LaunchConfig(tile=32, occupancy=2),
            (2, 32): LaunchConfig(tile=16, occupancy=2),
        },
        "force_assembly": {(): LaunchConfig(tile=16)},
    },
}
