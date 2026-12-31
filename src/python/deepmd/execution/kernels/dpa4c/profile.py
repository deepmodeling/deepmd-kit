# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compiled DPA4C descriptor profiles and block dimensions."""

from dataclasses import (
    dataclass,
)
from functools import (
    cache,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4c_nn import (
    BispectrumLayout,
    build_bispectrum_layout,
    derive_bispectrum_ranks,
    derive_degree_channels,
)
from deepmd.dpmodel.descriptor.dpa4c_nn.geometry import (
    SUPPORTED_CHANNELS,
    SUPPORTED_LMAX,
)
from deepmd.dpmodel.descriptor.dpa4c_nn.spin import (
    SpinLayout,
)
from deepmd.execution.kernels.dispatch import (
    backend_device_type,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

SUPPORTED_RADIAL_MODES = (0, 2, 4, 8)

#: Heads of the attention, a width the compiled operator specializes on.
HEADS = 2
#: Hidden width of the state encoder, a width the compiled operator
#: specializes on.
STATE_WIDTH = 16

# Width of the low-rank expansion per channel count, mirroring
# ``low_rank_basis`` on the device side; absent widths admit none.
_LOW_RANK_BASIS = {64: 32, 128: 32}
_NATIVE_LOW_RANK_BASIS = {128: 64}


def supports_compression_profile(descriptor: Any) -> bool:
    """Check for a supported float32 channel, degree and radial-mode profile.

    Spin widths follow the descriptor profile and symmetry. Subsequent
    blocks retain the widths of the first block. Device availability and
    compiled shapes are independent of these table constraints.
    """
    return (
        int(getattr(descriptor, "channels", -1)) in SUPPORTED_CHANNELS
        and int(getattr(descriptor, "lmax", -1)) in SUPPORTED_LMAX
        and int(getattr(descriptor, "radial_modes", -1)) in SUPPORTED_RADIAL_MODES
        and str(getattr(descriptor, "precision", "")).lower() in ("float32", "single")
        and not bool(getattr(descriptor, "_custom_degree_channels", False))
    )


@dataclass(frozen=True)
class DescriptorProfile:
    r"""Describe every width the compiled operator derives from its inputs.

    Attributes
    ----------
    channels
        Scalar degree-zero width :math:`C_0`.
    lmax
        Maximum angular degree.
    degree_channels
        Channel width of each degree from zero through ``lmax``.
    ranks
        Bispectrum probe rank of each degree from one through ``lmax``.
    moment_width
        Geometric width :math:`\sum_\ell(2\ell+1)C_\ell` plus
        ``spin.moment_width`` for a spin-conditioned descriptor.
    output_width
        Invariant descriptor width consumed by the fitting network.
    bispectrum_base
        Descriptor coordinate of the first bispectrum entry.
    spin
        Channel layout for the native-spin block, absent for spin-free profiles.
    basis
        Width of the low-rank expansion of the scalar-only channels, zero for
        a profile that admits no expansion.
    """

    channels: int
    lmax: int
    degree_channels: tuple[int, ...]
    ranks: tuple[int, ...]
    moment_width: int
    output_width: int
    bispectrum_base: int
    spin: SpinLayout | None
    basis: int

    @property
    def state_width(self) -> int:
        """Return the 32-byte aligned stride of the moments and both normalizers."""
        return (self.moment_width + 2 + 7) // 8 * 8

    @property
    def has_spin(self) -> bool:
        """Return whether the compiled profile carries the spin families."""
        return self.spin is not None


def _geometric_widths(
    degree_channels: tuple[int, ...],
) -> tuple[int, int]:
    """Count the raw moments and the upper triangles of the projected Gram matrices."""
    moment_width = sum(
        (2 * degree + 1) * width for degree, width in enumerate(degree_channels)
    )
    gram_width = sum(width * (width + 1) // 2 for width in degree_channels[1:])
    return moment_width, gram_width


@cache
def bispectrum_layout(lmax: int, ranks: tuple[int, ...]) -> BispectrumLayout:
    """Share the fixed angular coupling and probe layout across compiled profiles."""
    return build_bispectrum_layout(lmax, ranks)


def descriptor_profile(
    channels: int,
    lmax: int,
    has_spin: bool = False,
    spin_mode: str = "orbit",
    *,
    output_width: int | None = None,
) -> DescriptorProfile:
    """Derive every compiled width from the structural parameters.

    The widths mirror ``Profile<Channels, Lmax, SpinMode>`` on the device side,
    so a mismatch is caught by the operator's own shape validation rather than
    producing a silently misread buffer.

    Parameters
    ----------
    channels
        Scalar degree-zero width.
    lmax
        Maximum angular degree.
    has_spin
        Whether the native spin families are present.
    spin_mode
        Spin symmetry, either ``orbit`` or ``exchange``.
    output_width
        Calibration width that determines the spin symmetry when reading an
        operator payload. The operator validates the complete layout.

    Returns
    -------
    DescriptorProfile
        Widths and descriptor-block offsets shared by all backends.
    """
    degree_channels = tuple(derive_degree_channels(int(channels), int(lmax)))
    ranks = tuple(derive_bispectrum_ranks(degree_channels))
    moment_width, gram_total = _geometric_widths(degree_channels)
    bispectrum_dim = bispectrum_layout(int(lmax), ranks).dim_out
    bispectrum_base = degree_channels[0] + gram_total
    geometric_width = (
        bispectrum_base + bispectrum_dim + ranks[0] * ranks[1] + 2 + degree_channels[0]
    )

    spin = None
    if has_spin:
        # Native payloads encode spin symmetry in the calibration width.
        mode = "orbit" if output_width is not None else spin_mode
        spin = SpinLayout(degree_channels, mode)
        if (
            output_width is not None
            and output_width != geometric_width + spin.get_dim_out()
        ):
            spin = SpinLayout(degree_channels, "exchange")
        moment_width += spin.moment_width
    return DescriptorProfile(
        channels=int(channels),
        lmax=int(lmax),
        degree_channels=degree_channels,
        ranks=ranks,
        moment_width=moment_width,
        output_width=geometric_width + (spin.get_dim_out() if spin is not None else 0),
        bispectrum_base=bispectrum_base,
        spin=spin,
        basis=(_NATIVE_LOW_RANK_BASIS if has_spin else _LOW_RANK_BASIS).get(
            int(channels), 0
        ),
    )


def cuda_shape_available(descriptor: Any) -> bool:
    """Check the compiled width, degree and spin layout on CUDA."""
    if not is_nvidia(backend_device_type()):
        return True
    has_blocks = int(getattr(descriptor, "n_blocks", 1)) > 1
    fn = getattr(torch.ops.deepmd, "dpa4c_shape_compiled", None)
    if fn is None:
        return True
    spin = getattr(descriptor, "spin", None)
    if spin is None:
        spin_mode_int = 0
    else:
        is_orbit = str(getattr(descriptor, "spin_mode", "orbit")) == "orbit"
        spin_mode_int = 1 if is_orbit else 2
    return bool(
        fn(
            int(descriptor.channels),
            int(descriptor.lmax),
            has_blocks,
            spin_mode_int,
        )
    )
