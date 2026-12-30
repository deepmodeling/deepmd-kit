# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C model components and independent numerical tools.

The descriptor and compressed inference share the moment layout and
invariant contractions. Bispectrum couplings use degree-13 Lebedev
quadrature independently of the antipodal harmonic transforms.
"""

from deepmd.dpmodel.charge_state import (
    canonicalize_charge_spin,
)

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
    MAX_ANGULAR_DEGREE,
    MIN_COVALENT_DIAMETER,
    build_angular_basis,
    build_antipodal_harmonic_tables,
    degree_offsets,
    derive_degree_channels,
    hemisphere_analyze,
    hemisphere_synthesize,
    packed_l2_to_stf,
    padded_covalent_radii,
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
    hill6,
    init_swiglu_unit_var,
    orthonormal_columns,
    rms_norm,
    septic_step,
    silu,
    soft_saturate,
    tanh_cap,
    unit_rms_norm,
)

__all__ = [
    "MAX_ANGULAR_DEGREE",
    "MIN_COVALENT_DIAMETER",
    "NEIGHBOR_QUADRUPOLE_CHANNELS",
    "BispectrumLayout",
    "BlockAttention",
    "ChargeStateEmbedding",
    "InvariantReadout",
    "OrderedPairFiLM",
    "SpinChannels",
    "build_angular_basis",
    "build_antipodal_harmonic_tables",
    "build_bispectrum_layout",
    "canonicalize_charge_spin",
    "degree_offsets",
    "derive_bispectrum_ranks",
    "derive_degree_channels",
    "derive_spin_channels",
    "enumerate_degree_triples",
    "hemisphere_analyze",
    "hemisphere_synthesize",
    "hill6",
    "init_swiglu_unit_var",
    "orthonormal_columns",
    "packed_l2_to_stf",
    "padded_covalent_radii",
    "rms_norm",
    "septic_step",
    "silu",
    "soft_saturate",
    "tanh_cap",
    "unit_rms_norm",
    "validate_degree_channels",
]
