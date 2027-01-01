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
a low-rank basis meets the interpolation error bounds,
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
)

import numpy as np
import torch

from deepmd.atomistic.charge_state import (
    validate_charge_state,
)
from deepmd.dpmodel.compression.tables import (
    quintic_coefficients,
)
from deepmd.dpmodel.descriptor.dpa4c.compression.blocks import (
    BlockLayout,
    block_layout,
    build_block_artifacts,
)
from deepmd.dpmodel.descriptor.dpa4c.compression.profile import (
    SUPPORTED_CHANNELS,
    SUPPORTED_LMAX,
    SUPPORTED_RADIAL_MODES,
    DescriptorProfile,
    bispectrum_layout,
    descriptor_profile,
    supports_compression_profile,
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
    if not supports_compression_profile(descriptor):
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


def compression_profile(descriptor: Any) -> DescriptorProfile:
    """Resolve the widths shared by table construction, validation and evaluation."""
    return descriptor_profile(
        descriptor.channels,
        descriptor.lmax,
        descriptor.spin is not None,
        descriptor.spin_mode,
    )


@dataclass(frozen=True)
class CompressionLayout:
    """Device-independent offsets of a compressed descriptor snapshot."""

    profile: DescriptorProfile
    coupling: CouplingLayout
    attention: BlockLayout

    @classmethod
    def from_profile(cls, profile: DescriptorProfile) -> CompressionLayout:
        """Resolve the static offsets without retaining any tensor storage."""
        return cls(
            profile,
            coupling_layout(profile.lmax, profile.ranks, profile.bispectrum_base),
            block_layout(profile),
        )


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


def _check_radial_grid(
    info: torch.Tensor | np.ndarray,
    table: torch.Tensor | np.ndarray,
    rcut: float,
) -> float:
    """Validate the physical interval covered by a quintic radial table."""
    if info.shape != (5,):
        raise ValueError(
            f"DPA4C compression info must have shape (5,), got {info.shape}."
        )
    stride, upper, cutoff, eps, floor = info.tolist()
    if not math.isfinite(cutoff) or cutoff != rcut:
        raise ValueError(f"DPA4C compression cutoff must match {rcut}, got {cutoff}.")
    if not all(math.isfinite(value) and value > 0 for value in (stride, eps, floor)):
        raise ValueError(
            "DPA4C compression stride, epsilon and degree floor must be finite and positive."
        )
    if not math.isfinite(upper) or upper < math.nextafter(rcut, 0.0):
        raise ValueError(f"DPA4C table_max must cover rcut {rcut}, got {upper}.")
    if table.ndim != 2 or upper > table.shape[0] * stride * (1.0 + 1e-12):
        raise ValueError(f"DPA4C table_max {upper} exceeds the radial table extent.")
    return stride


def validate_compression_update(
    descriptor: Any,
    state_dict: Mapping[str, torch.Tensor],
    prefix: str,
    metadata: Mapping[str, Any],
) -> list[float] | None:
    """Check a partial state load before binding any of its tensors.

    Omitted buffers retain their values. The submitted keys distinguish a
    replacement of a coupled group from a reinterpretation of retained data.
    Metadata travels with a filtered state dictionary even if it supplies
    none of the tensors that encode the charge state.
    """
    effective = {
        name: getattr(descriptor, "compress_" + name)
        for name in descriptor._COMPRESSION_BUFFER_NAMES
    }
    updates: dict[str, torch.Tensor] = {}
    for name, current in effective.items():
        key = prefix + "compress_" + name
        if key not in state_dict:
            continue
        value = state_dict[key]
        if (
            not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
            or value.is_meta
        ):
            raise ValueError(f"DPA4C {key} must be a materialized dense tensor.")
        if value.shape != current.shape:
            raise ValueError(
                f"DPA4C {key} must have shape {current.shape}, got {value.shape}."
            )
        if value.dtype != current.dtype:
            if metadata.get("assign_to_params_buffers"):
                raise ValueError(
                    f"DPA4C {key} must have dtype {current.dtype}, got {value.dtype}."
                )
            # Copy loads retain the target precision. Validate the values
            # that will actually be read, including rounded grid metadata.
            value = value.to(dtype=current.dtype)
        updates[name] = value

    effective.update(updates)
    stride = validate_compression_layout(descriptor, effective)
    _check_radial_update(descriptor, updates, stride)
    state = descriptor.default_chg_spin
    if descriptor.charge_spin_embedding is None or "default_chg_spin" not in metadata:
        return state
    required = {
        name
        for name in CHARGE_STATE_ARTIFACTS
        if getattr(descriptor, "compress_" + name).numel()
    }
    if required.isdisjoint(updates):
        return state
    incoming = validate_charge_state(metadata["default_chg_spin"])
    if incoming != state and not required.issubset(updates):
        missing = sorted(required.difference(updates))
        raise ValueError(f"DPA4C charge state change requires tables {missing}.")
    return incoming


def _check_radial_update(
    descriptor: Any, updates: Mapping[str, torch.Tensor], stride: float
) -> None:
    """Require coordinated updates of the grid and its two representations."""
    changed_grid = stride != descriptor._compression_scalars[0]
    if changed_grid and "data" not in updates:
        raise ValueError("Changing the DPA4C stride requires new radial coefficients.")

    names = {"data", "basis_table", "basis_matrix"}
    if not descriptor.compress_basis_table.numel() or names.issubset(updates):
        return
    # The spline and its expansion come from one factorization. A partial
    # load may repeat existing values but cannot replace one representation.
    for name in names.intersection(updates):
        previous = getattr(descriptor, "compress_" + name)
        if changed_grid or not torch.equal(updates[name].to(previous), previous):
            raise ValueError(
                "DPA4C low-rank replacement requires data, basis_table "
                "and basis_matrix."
            )


def _check_radial_tables(
    descriptor: Any,
    profile: DescriptorProfile,
    tensors: Mapping[str, torch.Tensor | np.ndarray],
) -> float:
    """Validate both representations of the radial spline and return its stride."""
    data = tensors["data"]
    stride = _check_radial_grid(tensors["info"], data, descriptor.rcut)
    width = descriptor.channels + descriptor.radial_modes
    if data.shape[1] != 6 * width:
        raise ValueError(f"DPA4C radial table must have {6 * width} columns.")

    basis = tensors["basis_table"]
    matrix = tensors["basis_matrix"]
    if not math.prod(basis.shape) and not math.prod(matrix.shape):
        return stride
    split = profile.degree_channels[1]
    columns = split + profile.basis + descriptor.radial_modes
    if (
        not profile.basis
        or basis.shape != (data.shape[0], 6 * columns)
        or matrix.shape != (profile.basis, descriptor.channels - split)
    ):
        raise ValueError("DPA4C low-rank tables do not match the radial profile.")
    return stride


def validate_compression_layout(
    descriptor: Any,
    tensors: Mapping[str, torch.Tensor | np.ndarray],
) -> float:
    """Validate a complete snapshot and return the grid stride in Å."""
    profile = compression_profile(descriptor)
    metadata, entries, values = _coupling_tables(profile)
    for field, expected in (("coupling_meta", metadata), ("coupling_entry", entries)):
        actual = tensors[field]
        if isinstance(actual, torch.Tensor):
            actual = actual.detach().cpu().numpy()
        if not np.array_equal(actual, expected):
            raise ValueError(
                f"DPA4C {field} does not match the angular layout for "
                f"{profile.channels} channels and lmax={profile.lmax}."
            )
    weights = tensors["coupling_value"]
    if weights.shape != values.shape:
        raise ValueError(
            f"DPA4C coupling_value must have shape {values.shape}, got {weights.shape}."
        )

    stride = _check_radial_tables(descriptor, profile, tensors)
    blocks = tensors["blocks"]
    if descriptor.n_blocks == 1 and blocks.shape in ((0,), (0, 0)):
        return stride
    shape = (descriptor.n_blocks - 1, block_layout(profile).width)
    if blocks.shape != shape:
        raise ValueError(f"DPA4C blocks must have shape {shape}, got {blocks.shape}.")
    # The first FP32 word of each record sets the block envelope. The CUDA
    # prefilter uses the descriptor cutoffs and must select the same edges.
    cutoffs = blocks[:, 0]
    if isinstance(cutoffs, torch.Tensor):
        cutoffs = cutoffs.detach().float().cpu().numpy()
    expected = np.asarray(descriptor.block_rcut[1:], dtype=np.float32)
    if not np.array_equal(np.asarray(cutoffs, dtype=np.float32), expected):
        raise ValueError(f"DPA4C block cutoffs must match {expected}, got {cutoffs}.")
    return stride


def _pack_quintic(coefficients: torch.Tensor) -> torch.Tensor:
    """Group the first four and last two powers for vector loads per channel."""
    channels = coefficients.transpose(1, 2)
    return torch.cat(
        (channels[:, :, :4].flatten(1), channels[:, :, 4:].flatten(1)), 1
    ).float()


@torch.inference_mode(False)
@torch.no_grad()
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
        If ``stride`` is not finite and positive.
    """
    if not math.isfinite(stride) or stride <= 0.0:
        raise ValueError(f"Expected a finite positive table stride, got {stride!r}.")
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
    distance = distance * float(stride)
    direction = torch.ones_like(distance)

    def maps(radius: torch.Tensor) -> torch.Tensor:
        hidden = radial_embedding.call_hidden(radial_basis(radius[:, None]))
        values = radial_embedding.call_output(hidden)
        if radial_mode_head is not None:
            values = torch.cat([values, radial_mode_head(hidden)], dim=-1)
        return values

    # Each knot depends only on its own distance. Two unit-direction JVPs
    # give all channel slopes and curvatures. The reverse-mode construction
    # keeps table preparation independent of TorchScript decompositions.
    def value_and_slope(radius: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.autograd.functional.jvp(maps, radius, direction, create_graph=True)

    (values, first), (_, second) = torch.autograd.functional.jvp(
        value_and_slope, distance, direction
    )
    return values, first, second


def _radial_tables(
    descriptor: Any,
    profile: DescriptorProfile,
    stride: float,
    knots: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack the direct table, metadata and optional basis from one fp64 spline."""
    values, first, second = knots
    coefficients = torch.stack(
        quintic_coefficients(values, first, second, stride), dim=1
    )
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
    basis, expansion = _low_rank_table(profile, stride, values, first, coefficients)
    return _pack_quintic(coefficients), info, basis, expansion


def _low_rank_table(
    profile: DescriptorProfile,
    stride: float,
    values: torch.Tensor,
    first: torch.Tensor,
    coefficients: torch.Tensor,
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

    """

    def empty() -> tuple[torch.Tensor, torch.Tensor]:
        # The table and expansion occupy distinct descriptor buffers.
        return values.new_empty(0, dtype=torch.float32), values.new_empty(
            0, dtype=torch.float32
        )

    if not profile.basis or values.shape[1] - profile.channels > _FOLDED_MODES:
        return empty()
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
    profile = compression_profile(descriptor)
    knots = _radial_knots(descriptor, stride)
    table, info, basis_table, basis_matrix = _radial_tables(
        descriptor, profile, stride, knots
    )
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
    type_embedding = descriptor.type_embedding().to(device=device, dtype=torch.float32)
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

    # The pair encoder reads the original type table. The centre readout
    # tabulates its own features for every type, including the padding row,
    # even when the descriptor has no frame-dependent shift.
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
    rows = torch.arange(type_embedding.shape[0], dtype=torch.int64, device=device)
    centers = descriptor.build_center_type_features(type_embedding, rows, type_shift)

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
        "type_embedding": centers.contiguous(),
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
