# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C components shared by the descriptor and compressed inference."""

from .attention import (
    BlockAttention,
)
from .bispectrum import (
    BispectrumLayout,
    build_bispectrum_layout,
    derive_bispectrum_ranks,
    enumerate_degree_triples,
)
from .charge_state import (
    ChargeStateEmbedding,
)
from .geometry import (
    degree_offsets,
    derive_degree_channels,
    validate_degree_channels,
)
from .pair_film import (
    OrderedPairFiLM,
)
from .readout import (
    InvariantReadout,
)
from .spin import (
    NEIGHBOR_QUADRUPOLE_CHANNELS,
    SpinChannels,
    derive_spin_channels,
)
from .utils import (
    orthonormal_columns,
    soft_saturate,
)

__all__ = [
    "NEIGHBOR_QUADRUPOLE_CHANNELS",
    "BispectrumLayout",
    "BlockAttention",
    "ChargeStateEmbedding",
    "InvariantReadout",
    "OrderedPairFiLM",
    "SpinChannels",
    "build_bispectrum_layout",
    "degree_offsets",
    "derive_bispectrum_ranks",
    "derive_degree_channels",
    "derive_spin_channels",
    "enumerate_degree_triples",
    "orthonormal_columns",
    "soft_saturate",
    "validate_degree_channels",
]
