# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 mode choices, radial factorization and degree profiles."""

from collections.abc import (
    Mapping,
)
from typing import (
    Any,
)

DEFAULT_ENV_EXP = (7, 5)
DEFAULT_SEL = 256
DEFAULT_RADIAL_MLP = (0,)
DEFAULT_SANDWICH_NORM = (False, True, True, False)
DEFAULT_S2_ACTIVATION = (False, True)

SUPPORTED_CHANNELS = (8, 16, 32, 64, 128)
SUPPORTED_LMAX = (2, 3, 4)

ATTN_RES_MODES = ("none", "independent", "dependent")
RADIAL_SO2_MODES = ("none", "degree", "degree_channel")
SO3_READOUT_MODES = ("none", "glu", "mlp")


def normalize_mode(
    name: str, value: str, choices: tuple[str, ...] = ATTN_RES_MODES
) -> str:
    """Normalize a descriptor mode and check its supported values."""
    mode = str(value).lower()
    if mode not in choices:
        allowed = ", ".join(map(repr, choices))
        raise ValueError(f"`{name}` must be one of {allowed}, got {value!r}")
    return mode


def radial_mixing(mode: str, rank: int) -> tuple[str, int]:
    """Resolve the radial SO(2) layout before constructing any degree blocks."""
    mode = normalize_mode("radial_so2_mode", mode, RADIAL_SO2_MODES)
    rank = int(rank)
    if rank < 0:
        raise ValueError("`radial_so2_rank` must be non-negative")
    return mode, rank


def validate_dpa4_options(config: Mapping[str, Any]) -> None:
    """Check the radial factorization of a normalized descriptor."""
    radial_mixing(
        config.get("radial_so2_mode", "degree_channel"),
        config.get("radial_so2_rank", 1),
    )
