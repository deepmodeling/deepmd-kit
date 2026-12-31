# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Immutable compression tables for degree-wise DPA4C descriptors.

The radial table stores the learned scalar-distance maps

.. math::

   r\mapsto g_c(r)=\operatorname{RadialMLP}(\operatorname{RBF}(r))_c,\qquad
   r\mapsto q_\rho(r)=\operatorname{ModeHead}(\operatorname{RadialMLP}
   _{\rm hidden}(\operatorname{RBF}(r)))_\rho,

so its width is ``channels + radial_modes``. The fixed C³ envelope remains
analytical and gates the complete FiLM amplitude once. Non-scalar
moments carry a second explicit envelope factor. Ordered scale, shift, and
mode-mixing caches, the readout projections, and the sparse angular coupling
tables are materialized once when compression is enabled.

Channels from :math:`C_1` onward contribute only to degree zero. When
:func:`build_low_rank_table` finds a basis that meets the interpolation error bounds,
single-type and few-type scans can read it in place of those channels.

Degrees one and two dominate the readout and are contracted in closed form.
Degrees three and four carry a single channel each, so their couplings are
driven by a compact sparse Cartesian Gaunt table rather than by specialized
code.
"""

from __future__ import (
    annotations,
)

import copy
import math
from dataclasses import (
    dataclass,
)
from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import numpy as np
import torch

from deepmd.dpmodel.charge_state import (
    validate_charge_state,
)
from deepmd.dpmodel.compression.tables import (
    quintic_coefficients,
)

from .attention import (
    build_block_artifacts,
)
from .profile import (
    SUPPORTED_CHANNELS,
    SUPPORTED_LMAX,
    SUPPORTED_RADIAL_MODES,
    DescriptorProfile,
    bispectrum_layout,
    descriptor_profile,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
        Sequence,
    )

#: Compression artifacts that carry the frame charge state. They are the
#: complete image of a charge state in a compressed snapshot: overwriting
#: exactly these four re-specializes the snapshot to a different state, and
#: every other artifact depends on the trained weights alone.
CHARGE_STATE_ARTIFACTS = (
    "pair_film",
    "pair_mixing",
    "spin_pair",
    "type_embedding",
)

# Degrees one and two carry the wide channel blocks and are contracted by
# specialized closed forms in every backend; the remaining triples run through
# the shared sparse coupling path.
_CLOSED_FORM_TRIPLES = ((1, 1, 2), (2, 2, 2))

# Lebedev quadrature leaves rounding noise around eighteen orders of magnitude
# below the retained coupling entries, far below the fp32 working precision.
_COUPLING_TOLERANCE = 1.0e-9

# The fp64 projection error must remain below the rounding precision of
# one stored coefficient. The fp32 tables and expansion have a separate
# interpolation budget of eight single-precision epsilons.
_LOW_RANK_TOLERANCE = 1.0e-8
_STORED_TABLE_TOLERANCE = 8.0 * torch.finfo(torch.float32).eps

# Length in Å over which the radial derivatives enter the fit of that basis,
# so that a channel value and its change over this length weigh alike.
_LOW_RANK_SLOPE_LENGTH = 1.0

# Mode profiles a folded single-type scan carries, mirroring ``kFoldedModes``
# on the device side. A descriptor with more modes scans unfolded and never
# reads a low-rank table.
_FOLDED_MODES = 4


def mega_eligible(descriptor: Any) -> bool:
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


def compression_ineligibility_reason(descriptor: Any) -> str | None:
    """Return why a DPA4C descriptor cannot build a compressed snapshot.

    The same device-independent conditions govern explicit compression and
    automatic deployment. Kernel availability is checked by the inference
    dispatcher rather than by artifact construction.

    Parameters
    ----------
    descriptor
        DPA4C descriptor with its configuration and parameters loaded.

    Returns
    -------
    str or None
        Diagnostic for an unsupported configuration or initial charge state,
        or ``None`` when these compression prerequisites are satisfied.
    """
    if descriptor.compress:
        return "Compression is already enabled."
    if descriptor.exclude_types:
        return (
            "DPA4C compression does not support non-empty `exclude_types`. "
            "Deploy the uncompressed graph archive to preserve these exclusions."
        )
    if descriptor.stddev.dtype != torch.float32:
        return (
            "DPA4C compression requires descriptor precision `float32`, "
            f"got {descriptor.stddev.dtype}"
        )
    if not mega_eligible(descriptor):
        if getattr(descriptor, "_custom_degree_channels", False):
            return "DPA4C compression requires the standard degree profile"
        return (
            "DPA4C compression supports "
            f"channels {SUPPORTED_CHANNELS}, lmax {SUPPORTED_LMAX} and "
            f"radial_modes {SUPPORTED_RADIAL_MODES}, got "
            f"channels={descriptor.channels}, lmax={descriptor.lmax}, "
            f"radial_modes={descriptor.radial_modes}"
        )
    if descriptor.has_chg_spin_ebd() and descriptor.default_chg_spin is None:
        return (
            "A charge-conditioned DPA4C snapshot requires `default_chg_spin` "
            "to supply its initial frame condition."
        )
    return None


@dataclass(frozen=True)
class CouplingRecord:
    r"""Describe one sparse angular coupling consumed by the operator.

    Attributes
    ----------
    degrees
        Degree triple :math:`(\ell_1,\ell_2,\ell_3)`.
    nonzero_begin
        First entry index of the coupling nonzeros.
    nonzero_count
        Number of coupling nonzeros.
    probe_begin
        First entry index of the packed probe coordinates.
    probe_count
        Number of emitted probe contractions.
    coordinate
        Descriptor coordinate of the first emitted contraction.
    """

    degrees: tuple[int, int, int]
    nonzero_begin: int
    nonzero_count: int
    probe_begin: int
    probe_count: int
    coordinate: int


@dataclass(frozen=True)
class CouplingLayout:
    """Static coordinates shared by table construction and reference readout."""

    records: tuple[CouplingRecord, ...]
    coordinate_222: int


@cache
def coupling_layout(
    lmax: int, ranks: tuple[int, ...], bispectrum_base: int
) -> CouplingLayout:
    """Locate sparse couplings and the closed-form 222 block in descriptor order.

    Native kernels read the flattened records from ``coupling_meta``. The
    reference obtains the same offsets from the fixed degree profile, so
    tracing never has to read metadata back from a device tensor.
    """
    layout = bispectrum_layout(lmax, ranks)
    records = []
    offset = 0
    for index, degrees in enumerate(layout.degree_triples):
        if degrees in _CLOSED_FORM_TRIPLES:
            continue
        start, end = layout.coupling_offsets[index : index + 2]
        nonzero = np.abs(layout.coupling[start:end]) > _COUPLING_TOLERANCE
        count = int(np.count_nonzero(nonzero))
        start, end = layout.probe_offsets[index : index + 2]
        records.append(
            CouplingRecord(
                degrees=degrees,
                nonzero_begin=offset,
                nonzero_count=count,
                probe_begin=offset + count,
                probe_count=end - start,
                coordinate=bispectrum_base + start,
            )
        )
        offset += count + end - start
    index = layout.degree_triples.index((2, 2, 2))
    return CouplingLayout(tuple(records), bispectrum_base + layout.probe_offsets[index])


def _coupling_tables(
    profile: DescriptorProfile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack native records, angular components and probe coordinates.

    A record addresses consecutive runs of nonzero Gaunt coefficients and
    probe scales. Each run packs three component or channel indices into
    the low three bytes of a word, in increasing degree order.
    """
    layout = bispectrum_layout(profile.lmax, profile.ranks)
    records = coupling_layout(
        profile.lmax, profile.ranks, profile.bispectrum_base
    ).records
    metadata = np.empty((len(records), 8), dtype=np.int32)
    size = sum(record.nonzero_count + record.probe_count for record in records)
    entries = np.empty(size, dtype=np.int32)
    values = np.empty(size, dtype=np.float32)
    for row, record in enumerate(records):
        metadata[row] = (
            *record.degrees,
            record.nonzero_begin,
            record.nonzero_count,
            record.probe_begin,
            record.probe_count,
            record.coordinate,
        )
        index = layout.degree_triples.index(record.degrees)
        start, end = layout.coupling_offsets[index : index + 2]
        shape = tuple(2 * degree + 1 for degree in record.degrees)
        coupling = layout.coupling[start:end].reshape(shape)
        first, second, third = np.nonzero(np.abs(coupling) > _COUPLING_TOLERANCE)
        components = slice(record.nonzero_begin, record.probe_begin)
        entries[components] = first | (second << 8) | (third << 16)
        values[components] = coupling[first, second, third]

        start, end = layout.probe_offsets[index : index + 2]
        ranks = tuple(profile.ranks[degree - 1] for degree in record.degrees)
        first, second, third = np.unravel_index(layout.probe_index[start:end], ranks)
        probes = slice(record.probe_begin, record.probe_begin + record.probe_count)
        entries[probes] = first | (second << 8) | (third << 16)
        values[probes] = layout.probe_scale[start:end]
    return metadata, entries, values


def validate_coupling_layout(
    descriptor: Any,
    tensors: Mapping[str, torch.Tensor | np.ndarray],
    prefix: str = "",
) -> None:
    """Check saved angular indices before a native scan can dereference them.

    The descriptor profile fixes all sparse offsets and component indices.
    Only the floating-point weights are supplied by the snapshot. Partial
    state loads may leave individual buffers unchanged.
    """
    profile = descriptor_profile(descriptor.channels, descriptor.lmax)
    metadata, entries, values = _coupling_tables(profile)
    for field, expected in (("coupling_meta", metadata), ("coupling_entry", entries)):
        actual = tensors.get(prefix + field)
        if actual is None:
            continue
        if isinstance(actual, torch.Tensor):
            actual = actual.detach().cpu().numpy()
        if not np.array_equal(actual, expected):
            raise ValueError(
                f"DPA4C {field} does not match the angular layout for "
                f"{profile.channels} channels and lmax={profile.lmax}."
            )
    weights = tensors.get(prefix + "coupling_value")
    if weights is not None and weights.shape != values.shape:
        raise ValueError(
            f"DPA4C coupling_value must have shape {values.shape}, got {weights.shape}."
        )


def _pack_quintic(coefficients: torch.Tensor) -> torch.Tensor:
    """Group the first four and last two powers for vector loads per channel."""
    channels = coefficients.transpose(1, 2)
    return torch.cat(
        (channels[:, :, :4].flatten(1), channels[:, :, 4:].flatten(1)), 1
    ).float()


@torch.inference_mode(False)
@torch.enable_grad()
def _radial_knots(
    descriptor: Any,
    stride: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate every tabulated distance map at the knots of the radial table.

    Parameters
    ----------
    descriptor
        DPA4C descriptor whose DPA4 radial modules define the maps.
    stride
        Uniform distance spacing in Å.

    Returns
    -------
    values
        Channel maps followed by the mode profiles at the knots
        ``0, stride, ..., S * stride``, with shape
        ``(S + 1, channels + radial_modes)``, fp64.
    first
        Their first radial derivatives in Å⁻¹, with the same shape, fp64.
    second
        Their second radial derivatives in Å⁻², with the same shape, fp64.

    Raises
    ------
    ValueError
        If ``stride`` is not positive.
    """
    if stride <= 0.0:
        raise ValueError(f"`stride` must be positive, got {stride}")
    device = descriptor.stddev.device
    radial_basis = copy.deepcopy(descriptor.radial_basis).to(
        device=device,
        dtype=torch.float64,
    )
    radial_embedding = copy.deepcopy(descriptor.radial_embedding).to(
        device=device,
        dtype=torch.float64,
    )
    radial_mode_head = (
        None
        if descriptor.radial_mode_head is None
        else copy.deepcopy(descriptor.radial_mode_head).to(
            device=device,
            dtype=torch.float64,
        )
    )
    interval_count = math.ceil(float(descriptor.rcut) / float(stride))
    distance = torch.arange(
        interval_count + 1,
        dtype=torch.float64,
        device=device,
    )
    distance = (distance * float(stride)).requires_grad_(True)

    # === Step 1. Evaluate every tabulated distance map at the table knots ===
    hidden = radial_embedding.call_hidden(radial_basis(distance[:, None]))
    values = radial_embedding.call_output(hidden)
    if radial_mode_head is not None:
        values = torch.cat([values, radial_mode_head(hidden)], dim=-1)

    # === Step 2. Differentiate each output channel independently ===
    return _differentiate_knots(values, distance)


def build_radial_table(
    descriptor: Any,
    stride: float = 0.002,
    *,
    knots: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tabulate the composed DPA4C radial branch and its mode profiles.

    The table width is ``channels + radial_modes``: the leading block holds the
    shared radial map read by every degree, and the trailing block holds the
    shared mode profiles that each ordered type pair mixes.

    Parameters
    ----------
    descriptor
        DPA4C descriptor whose DPA4 radial modules define the table.
    stride
        Uniform distance spacing in Å.
    knots
        The knot data of the maps at this stride, as ``_radial_knots`` returns
        it, or ``None`` to evaluate it here.

    Returns
    -------
    table
        Quintic coefficients with shape ``(S, 6 * (channels + radial_modes))``,
        fp32.
    info
        CPU metadata ``[stride, table_max, rcut, eps, degree_floor]``, fp64.

    Raises
    ------
    ValueError
        If ``stride`` is not positive.
    """
    if stride <= 0.0:
        raise ValueError(f"`stride` must be positive, got {stride}")
    values, first, second = (
        _radial_knots(descriptor, stride) if knots is None else knots
    )
    table = torch.stack(quintic_coefficients(values, first, second, stride), dim=1)
    info = torch.tensor(
        [
            float(stride),
            (values.shape[0] - 1) * float(stride),
            float(descriptor.rcut),
            float(descriptor._EPS),
            float(descriptor._degree_floor()),
        ],
        dtype=torch.float64,
        device="cpu",
    )
    return _pack_quintic(table), info


def build_low_rank_table(
    descriptor: Any,
    stride: float = 0.002,
    *,
    knots: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Tabulate a low-rank basis of the scalar-only radial channels.

    Channels from :math:`C_1` onward contribute only to degree zero, whose
    moments are linear in the channel values. A single-type scan accumulates
    :math:`K` basis moments per node and expands them once per node. A scan
    over several types expands them once per node and type.

    Each channel is normalized by its peak magnitude at the knots. The
    sample matrix stacks the normalized values and the radial derivatives
    scaled by ``_LOW_RANK_SLOPE_LENGTH`` and the same normalization. Its
    leading right singular subspace gives the best rank-:math:`K` approximation
    in Frobenius norm. The basis combines channels linearly, so its knot
    values, derivatives and quintic coefficients use the same projection.

    The interpolation error is bounded over each entire interval, separately
    for values and first derivatives, relative to each channel's peak knot
    magnitude of the corresponding quantity. The fp64 projection and the
    coefficients rounded to fp32 have separate error budgets.

    The scan reads the direct table when the profile has no expansion,
    the mode count exceeds the folded scan limit, or either error bound
    fails. Nonfinite samples and sample counts at most :math:`K` also
    require the direct table. With so few samples, the basis can reproduce
    all sampled data regardless of the radial maps between knots.

    The expansion sums the basis functions in increasing order of their
    singular values so that smaller contributions enter first.

    Parameters
    ----------
    descriptor
        DPA4C descriptor whose DPA4 radial modules define the table.
    stride
        Uniform distance spacing in Å, equal to that of the radial table.
    knots
        The knot data of the maps at this stride, as ``_radial_knots`` returns
        it, or ``None`` to evaluate it here.

    Returns
    -------
    basis_table
        Quintic coefficients with shape ``(S, 6 * (C1 + K + radial_modes))``,
        fp32: the degree-one channels, the basis functions and the mode
        profiles, in the layout and on the knots of the radial table. Empty
        when no basis is adopted.
    basis_matrix
        Expansion with shape ``(K, channels - C1)``, fp32: channel ``C1 + c``
        is the sum over ``k`` of ``basis_matrix[k, c]`` times basis function
        ``k``. Empty when no basis is adopted.

    Raises
    ------
    ValueError
        If ``stride`` is not positive.
    """
    if stride <= 0.0:
        raise ValueError(f"`stride` must be positive, got {stride}")
    profile = descriptor_profile(
        descriptor.channels,
        descriptor.lmax,
        descriptor.spin is not None,
        descriptor.spin_mode,
    )

    def empty() -> tuple[torch.Tensor, torch.Tensor]:
        # Two distinct tensors, which the descriptor stores as two buffers.
        device = descriptor.stddev.device
        return (
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
        )

    if profile.basis == 0 or int(descriptor.radial_modes) > _FOLDED_MODES:
        return empty()
    values, first, second = (
        _radial_knots(descriptor, stride) if knots is None else knots
    )
    split = profile.degree_channels[1]
    scalar = slice(split, profile.channels)
    tiny = torch.finfo(torch.float64).tiny
    value_scale = values[:, scalar].abs().amax(0).clamp_min(tiny)
    slope_scale = first[:, scalar].abs().amax(0)

    # === Step 1. Leading singular subspace of the scaled channels ===
    samples = (
        torch.cat(
            [values[:, scalar], first[:, scalar] * _LOW_RANK_SLOPE_LENGTH],
            dim=0,
        )
        / value_scale
    )
    if samples.shape[0] <= profile.basis or not bool(torch.isfinite(samples).all()):
        return empty()
    _, _, right = torch.linalg.svd(samples, full_matrices=False)
    # Rows of ``right`` follow decreasing singular values; the flip stores the
    # basis in increasing order.
    subspace = right[: profile.basis].flip(0).T
    expansion = subspace.T * value_scale

    # === Step 2. Bound value and derivative errors on each interval ===
    # Each quintic is linear in the endpoint data, so the same projection
    # applies to every coefficient, including the curvature terms.
    coefficients = torch.stack(
        quintic_coefficients(values, first, second, stride), dim=1
    )
    direct = coefficients[:, :, scalar]
    basis = (direct / value_scale) @ subspace
    powers = torch.arange(6, device=direct.device, dtype=direct.dtype)[:, None]
    value_weights = stride**powers
    slope_weights = powers * stride ** (powers - 1)

    def within_budget(dtype: torch.dtype, tolerance: float) -> torch.Tensor:
        # For 0 <= x <= h, sum |delta_c[j]| h^j bounds the absolute error
        # of the polynomial, and sum j |delta_c[j]| h^(j-1) bounds its
        # derivative. Reconstruct in fp64 from the actual stored operands.
        error = (
            basis.to(dtype).double() @ expansion.to(dtype).double()
            - direct.to(dtype).double()
        ).abs()
        value_bound = (error * value_weights).sum(1).amax(0)
        slope_bound = (error * slope_weights).sum(1).amax(0)
        return (
            (value_bound <= tolerance * value_scale)
            & (slope_bound <= tolerance * slope_scale)
        ).all()

    if not bool(within_budget(torch.float64, _LOW_RANK_TOLERANCE)):
        return empty()
    if not bool(within_budget(torch.float32, _STORED_TABLE_TOLERANCE)):
        return empty()

    # === Step 3. Tabulate the degree-one channels, the basis and the modes ===
    table = torch.cat(
        (coefficients[:, :, :split], basis, coefficients[:, :, profile.channels :]),
        dim=2,
    )
    return _pack_quintic(table), expansion.float().contiguous()


def _differentiate_knots(
    values: torch.Tensor,
    coordinate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiate each tabulated channel twice with respect to ``coordinate``."""
    first_columns = []
    second_columns = []
    for channel in range(int(values.shape[1])):
        (first_channel,) = torch.autograd.grad(
            values[:, channel].sum(),
            coordinate,
            create_graph=True,
            retain_graph=True,
        )
        (second_channel,) = torch.autograd.grad(
            first_channel.sum(),
            coordinate,
            retain_graph=True,
        )
        first_columns.append(first_channel)
        second_columns.append(second_channel)
    return (
        values.detach(),
        torch.stack(first_columns, dim=-1).detach(),
        torch.stack(second_columns, dim=-1).detach(),
    )


def output_calibration(
    descriptor: Any, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold the inline spin gate into the calibrated columns of a frozen descriptor."""
    mean = descriptor.mean.detach().to(device=device, dtype=torch.float32)
    inv_std = (
        descriptor.stddev.detach().to(device=device, dtype=torch.float32).reciprocal()
    )
    if descriptor.spin is not None:
        gate = descriptor.spin.spin_gate.detach().to(device=device, dtype=torch.float32)
        inv_std[descriptor.spin_output_slice()] *= gate.reshape(())
    return mean.contiguous(), inv_std.contiguous()


def build_compression_artifacts(
    descriptor: Any,
    stride: float = 0.002,
) -> dict[str, torch.Tensor]:
    """Build all immutable tensors consumed by compressed inference.

    Parameters
    ----------
    descriptor
        Evaluated DPA4C descriptor.
    stride
        Uniform radial spline spacing in Å.

    Returns
    -------
    dict[str, torch.Tensor]
        Radial spline coefficients, the low-rank table of the scalar-only
        channels and its expansion (empty when no basis is adopted), metadata,
        ordered FiLM, mixing and type caches, padded readout projections,
        sparse angular couplings, the output calibration, and the records of
        subsequent message-passing blocks (empty for a single block).

    Raises
    ------
    ValueError
        If the descriptor profile or initial charge state cannot be compressed.
    """
    reason = compression_ineligibility_reason(descriptor)
    if reason is not None:
        raise ValueError(reason)
    device = descriptor.stddev.device
    profile = descriptor_profile(
        descriptor.channels,
        descriptor.lmax,
        descriptor.spin is not None,
        descriptor.spin_mode,
    )
    knots = _radial_knots(descriptor, stride)
    table, info = build_radial_table(descriptor, stride, knots=knots)
    basis_table, basis_matrix = build_low_rank_table(descriptor, stride, knots=knots)
    with torch.no_grad():
        readout_matrices = _build_readout_matrices(descriptor, profile, device)
    metadata, c_entry, c_value = _coupling_tables(profile)
    coupling_meta = torch.as_tensor(metadata, dtype=torch.int32, device=device)
    coupling_entry = torch.as_tensor(c_entry, dtype=torch.int32, device=device)
    coupling_value = torch.as_tensor(c_value, dtype=torch.float32, device=device)

    output_mean, output_inv_std = output_calibration(descriptor, device)
    _, charge_tables = build_charge_state_artifacts(
        descriptor, descriptor.default_chg_spin
    )

    return {
        "data": table,
        "basis_table": basis_table,
        "basis_matrix": basis_matrix,
        "info": info,
        "spin_type": _build_spin_type_cache(descriptor, device),
        "readout_matrices": readout_matrices,
        "coupling_meta": coupling_meta,
        "coupling_entry": coupling_entry,
        "coupling_value": coupling_value,
        "output_mean": output_mean,
        "output_inv_std": output_inv_std,
        "blocks": build_block_artifacts(descriptor, profile),
        **charge_tables,
    }


def charge_state_artifacts(
    descriptor: Any,
    charge_spin: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Compute the charge-dependent tables from a validated device tensor.

    Parameters
    ----------
    descriptor
        Evaluated DPA4C descriptor.
    charge_spin
        Frame condition with shape (2,) or (1, 2). Read only when the descriptor is
        charge conditioned, and mandatory in that case.

    Returns
    -------
    dict[str, torch.Tensor]
        The artifacts named by :data:`CHARGE_STATE_ARTIFACTS`.

    Raises
    ------
    ValueError
        If a charge-conditioned descriptor is given no condition.
    """
    device = descriptor.stddev.device
    # Without a charge shift this tensor becomes the snapshot table
    # directly and must own its storage independently of the live weights.
    type_embedding = descriptor.type_embedding().to(
        device=device,
        dtype=torch.float32,
        copy=descriptor.charge_spin_embedding is None,
    )
    pair_hidden_bias, type_shift = None, None
    if descriptor.charge_spin_embedding is not None:
        if charge_spin is None:
            raise ValueError(
                "A charge-conditioned DPA4C snapshot must be built against a "
                "frame condition. Set `default_chg_spin` to supply the state "
                "the snapshot starts from."
            )
        type_shift, pair_hidden_bias = descriptor.charge_spin_embedding(
            charge_spin.to(dtype=torch.float32).reshape(1, 2)
        )

    # The ordered pair encoder reads the unconditioned type table and receives
    # the condition as a pre-activation bias, while the centre type tail
    # carries it as an additive shift on its real rows. Both mirror the
    # portable path exactly.
    (
        pair_scale,
        pair_shift,
        pair_mixing,
        spin_scale,
        spin_shift,
    ) = descriptor.pair_film(
        type_embedding,
        hidden_bias=None if pair_hidden_bias is None else pair_hidden_bias[0],
    )
    if type_shift is not None:
        rows = torch.arange(type_embedding.shape[0], dtype=torch.int64, device=device)
        type_embedding = descriptor.build_center_type_features(
            type_embedding, rows, type_shift
        )

    empty = torch.zeros(0, dtype=torch.float32, device=device)
    return {
        "pair_film": torch.stack((pair_scale, pair_shift), dim=-1).contiguous(),
        # The mode axis is innermost so that the coefficients a lane needs for
        # one channel arrive in one or two vector loads.
        "pair_mixing": (
            empty if pair_mixing is None else pair_mixing.to(torch.float32).contiguous()
        ),
        "spin_pair": (
            empty
            if descriptor.spin is None
            else torch.stack((spin_scale, spin_shift), dim=-1)
            .to(device=device, dtype=torch.float32)
            .contiguous()
        ),
        "type_embedding": type_embedding.contiguous(),
    }


def build_charge_state_artifacts(
    descriptor: Any,
    charge_spin: Sequence[float] | None,
) -> tuple[list[float] | None, dict[str, torch.Tensor]]:
    """Validate a frame charge state and build its compression artifacts.

    Parameters
    ----------
    descriptor
        Evaluated DPA4C descriptor.
    charge_spin
        Frame condition ``[charge, multiplicity]``. Read only when the
        descriptor is charge conditioned, and mandatory in that case.

    Returns
    -------
    list[float] or None
        The validated condition, or None for an unconditioned descriptor.
    dict[str, torch.Tensor]
        The artifacts named by :data:`CHARGE_STATE_ARTIFACTS`, detached.

    Raises
    ------
    ValueError
        If a charge-conditioned descriptor is given no condition, or one that
        does not address a row of both embedding tables.
    """
    values = state = None
    if descriptor.charge_spin_embedding is not None and charge_spin is not None:
        values = validate_charge_state(charge_spin)
        state = torch.tensor(
            values,
            dtype=torch.float32,
            device=descriptor.stddev.device,
        )
    with torch.no_grad():
        return values, {
            name: value.detach().contiguous()
            for name, value in charge_state_artifacts(descriptor, state).items()
        }


def _build_spin_type_cache(descriptor: Any, device: torch.device) -> torch.Tensor:
    """Freeze the per-type table of the native spin branch ``(T + 1, 4)``."""
    if descriptor.spin is None:
        return torch.zeros(0, dtype=torch.float32, device=device)
    spin = descriptor.spin
    gate = spin.spin_mask.to(device=device, dtype=torch.float32)
    reference = spin.spin_reference.to(device=device, dtype=torch.float32)
    scale = gate / reference
    vec_w = spin.adam_spin_vector_weight.to(device=device, dtype=torch.float32)
    quad_w = spin.adam_spin_quadrupole_weight.to(device=device, dtype=torch.float32)
    with torch.no_grad():
        return torch.stack((scale, gate, vec_w, quad_w), dim=-1).detach().contiguous()


def _build_readout_matrices(
    descriptor: Any,
    profile: DescriptorProfile,
    device: torch.device,
) -> torch.Tensor:
    """Pack the degree-one and degree-two readout projections.

    The kernel reads the residual channel alignment and the probe projection of
    each wide degree together with its transpose, so all eight matrices are
    stored in one square block padded to the degree-one width. Degrees three
    and above carry a single channel, for which both maps are the identity.

    Parameters
    ----------
    descriptor
        Evaluated DPA4C descriptor.
    profile
        Compiled profile of this descriptor.
    device
        Device that receives the packed table.

    Returns
    -------
    torch.Tensor
        Packed projections with shape ``(8, C_1, C_1)``, fp32.
    """
    width = profile.degree_channels[1]
    packed = torch.zeros(8, width, width, dtype=torch.float32, device=device)

    def residual(layer: Any, size: int) -> torch.Tensor:
        return layer.w.to(torch.float32) + torch.eye(
            size,
            dtype=torch.float32,
            device=device,
        )

    def probe(layer: Any, size: int) -> torch.Tensor:
        if layer is None:
            return torch.eye(size, dtype=torch.float32, device=device)
        return layer.w.to(torch.float32)

    alignment_one = residual(
        descriptor.readout.channel_alignment[0],
        profile.degree_channels[1],
    )
    alignment_two = residual(
        descriptor.readout.channel_alignment[1],
        profile.degree_channels[2],
    )
    probe_one = probe(
        descriptor.readout.probe_projections[0],
        profile.degree_channels[1],
    )
    probe_two = probe(
        descriptor.readout.probe_projections[1],
        profile.degree_channels[2],
    )
    for index, matrix in enumerate(
        (
            alignment_one,
            alignment_one.T,
            alignment_two,
            alignment_two.T,
            probe_one,
            probe_one.T,
            probe_two,
            probe_two.T,
        )
    ):
        packed[index, : matrix.shape[0], : matrix.shape[1]] = matrix
    return packed.detach().contiguous()


def contact_edges_input(descriptor: Any) -> torch.Tensor:
    """Build the data edges of the contact clamp in the form the operator consumes.

    The edges are flattened from the ``(T + 1, T + 1)`` table in row
    ``center * (T + 1) + neighbor``, the layout of every ordered-pair table of
    the operator. A descriptor without a contact clamp supplies an empty tensor.

    A compressed descriptor freezes the result alongside its other artifacts, so
    an operator call on the deployment path reads the buffer rather than
    building the table again.

    Parameters
    ----------
    descriptor
        DPA4C descriptor.

    Returns
    -------
    torch.Tensor
        Data edges in Å with shape ``((ntypes + 1) ** 2,)`` or ``(0,)``,
        contiguous fp32 on the descriptor's device.
    """
    clamp = descriptor.contact_clamp
    if clamp is None:
        return torch.empty(0, dtype=torch.float32, device=descriptor.stddev.device)
    return (
        torch.as_tensor(clamp.edges)
        .to(device=descriptor.stddev.device, dtype=torch.float32)
        .reshape(-1)
        .contiguous()
    )


class OperatorTables(NamedTuple):
    """Tensor fields in the order shared by all compressed operator schemas.

    The magnetic moment is supplied at evaluation time. All other fields
    belong to the immutable snapshot, including empty optional tables.
    """

    table: torch.Tensor
    basis_table: torch.Tensor
    basis_matrix: torch.Tensor
    pair_film: torch.Tensor
    pair_mixing: torch.Tensor
    type_embedding: torch.Tensor
    readout_matrices: torch.Tensor
    coupling_meta: torch.Tensor
    coupling_entry: torch.Tensor
    coupling_value: torch.Tensor
    output_mean: torch.Tensor
    output_inv_std: torch.Tensor
    spin: torch.Tensor
    spin_pair: torch.Tensor
    spin_type: torch.Tensor
    contact_edges: torch.Tensor

    def profile(self, lmax: int) -> DescriptorProfile:
        """Recover the compiled profile from table dimensions without device reads."""
        return descriptor_profile(
            int(self.type_embedding.shape[1]),
            int(lmax),
            self.spin.ndim == 2,
            output_width=self.output_inv_std.numel(),
        )


def compressed_operator_arguments(
    descriptor: Any,
    spin: torch.Tensor | None = None,
) -> OperatorTables:
    """Pack the frozen tables and optional per-node magnetic moments of shape (N, 3)."""
    return OperatorTables(
        table=descriptor.compress_data,
        basis_table=descriptor.compress_basis_table,
        basis_matrix=descriptor.compress_basis_matrix,
        pair_film=descriptor.compress_pair_film,
        pair_mixing=descriptor.compress_pair_mixing,
        type_embedding=descriptor.compress_type_embedding,
        readout_matrices=descriptor.compress_readout_matrices,
        coupling_meta=descriptor.compress_coupling_meta,
        coupling_entry=descriptor.compress_coupling_entry,
        coupling_value=descriptor.compress_coupling_value,
        output_mean=descriptor.compress_output_mean,
        output_inv_std=descriptor.compress_output_inv_std,
        spin=(
            descriptor.compress_spin_type.new_empty(0)
            if spin is None
            else spin.to(torch.float32).contiguous()
        ),
        spin_pair=descriptor.compress_spin_pair,
        spin_type=descriptor.compress_spin_type,
        contact_edges=descriptor.compress_contact_edges,
    )
