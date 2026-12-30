# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compiled DPA4C descriptor profiles and block dimensions."""

from dataclasses import (
    dataclass,
)

from deepmd.dpmodel.descriptor.dpa4c_nn import (
    build_bispectrum_layout,
    derive_bispectrum_ranks,
    derive_degree_channels,
    derive_spin_channels,
)

SUPPORTED_CHANNELS = (8, 16, 32, 64, 128)
SUPPORTED_LMAX = (2, 3, 4)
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
        Flat moment width :math:`S=\sum_\ell(2\ell+1)C_\ell`.
    output_width
        Invariant descriptor width consumed by the fitting network.
    gram_base
        Descriptor coordinate of the first degree-one Gram entry.
    bispectrum_base
        Descriptor coordinate of the first bispectrum entry.
    spin_width
        Width of the trailing native-spin invariant block.
    spin_mode
        Spin symmetry of the native-spin block.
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
    gram_base: int
    bispectrum_base: int
    spin_channels: int
    spin_width: int
    spin_mode: str
    basis: int
    split_spec: tuple[int, ...] = ()
    has_elec: bool = False

    @property
    def state_width(self) -> int:
        """Return the 32-byte aligned saved-state stride: moments plus both normalizers."""
        return (self.moment_width + 2 + 7) // 8 * 8

    @property
    def has_spin(self) -> bool:
        """Return whether the compiled profile carries the spin families."""
        return self.spin_channels > 0

    @property
    def spin_slice(self) -> slice:
        """Return the descriptor columns holding the spin invariants.

        The layout closes with the spin invariants, the two moment divisors
        and the center type tail, so the block is addressed from the end and
        is empty for a spin-free profile.
        """
        stop = self.output_width - 2 - self.degree_channels[0]
        return slice(stop - self.spin_width, stop)


def _geometric_widths(
    degree_channels: tuple[int, ...], gram_c1_proj: int = 0
) -> tuple[int, int]:
    """Count the raw moments and the upper triangles of the projected Gram matrices."""
    moment_width = sum(
        (2 * degree + 1) * width for degree, width in enumerate(degree_channels)
    )
    gram_channels = (gram_c1_proj or degree_channels[1], *degree_channels[2:])
    gram_width = sum(width * (width + 1) // 2 for width in gram_channels)
    return moment_width, gram_width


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
    layout = build_bispectrum_layout(int(lmax), ranks)
    bispectrum_dim = int(layout.probe_index.shape[0])
    gram_base = degree_channels[0]
    bispectrum_base = gram_base + gram_total
    geometric_width = (
        bispectrum_base + bispectrum_dim + ranks[0] * ranks[1] + 2 + degree_channels[0]
    )

    def _inner_spin_dim(orbit_flag: bool) -> int:
        c_s = derive_spin_channels(degree_channels)
        v_w = 1 + (2 if orbit_flag else 1) * c_s
        return (
            v_w * (v_w + 1) // 2
            + 2
            + (2 * degree_channels[2] if orbit_flag else 0)
            + 2 * c_s
        )

    if has_spin and output_width is not None:
        spin_mode = (
            "orbit"
            if output_width == geometric_width + _inner_spin_dim(True)
            else "exchange"
        )

    orbit = spin_mode == "orbit"
    if has_spin:
        spin_channels = derive_spin_channels(degree_channels)
        moment_width += (8 if orbit else 5) * spin_channels + 5 + 8
        spin_dim = _inner_spin_dim(orbit)
    else:
        spin_channels = 0
        spin_dim = 0
    resolved_output_width = geometric_width + spin_dim
    return DescriptorProfile(
        channels=int(channels),
        lmax=int(lmax),
        degree_channels=degree_channels,
        ranks=ranks,
        moment_width=moment_width,
        output_width=resolved_output_width,
        gram_base=gram_base,
        bispectrum_base=bispectrum_base,
        spin_channels=spin_channels,
        spin_width=spin_dim,
        spin_mode=spin_mode,
        basis=(_NATIVE_LOW_RANK_BASIS if has_spin else _LOW_RANK_BASIS).get(
            int(channels), 0
        ),
    )
