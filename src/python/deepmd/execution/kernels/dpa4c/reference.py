# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiable DPA4C equations shared by the generic and compact graphs.

The reference evaluates the full radial table. Low-rank coefficients and CSR
permutations affect only the native scans. Compact graphs reconstruct their
endpoints once before entering these equations.
"""

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np
import torch

from deepmd.dpmodel.descriptor.dpa4c.moments.bispectrum import (
    contract_bispectrum,
)
from deepmd.dpmodel.descriptor.dpa4c.moments.gram import (
    half_gram,
    half_gram_layout,
)
from deepmd.dpmodel.math.cartesian_harmonics import (
    build_angular_basis,
    harmonic_blocks,
    packed_l2_to_stf,
)
from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    contact_separation,
)
from deepmd.dpmodel.neighbor.environment.cutoff import (
    c3_envelope,
)
from deepmd.execution.kernels.dpa4c.block_tables import (
    block_layout,
    further_block_moments,
)
from deepmd.execution.kernels.dpa4c.tables import (
    SCALAR_COUNT,
    TABLE_COUNT,
    OperatorTables,
    check_split_tensors,
    compressed_operator_arguments,
    coupling_layout,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.descriptor.dpa4c.moments.spin import (
        SpinLayout,
    )
    from deepmd.execution.kernels.dpa4c.profile import (
        DescriptorProfile,
    )
    from deepmd.execution.kernels.dpa4c.tables import (
        CouplingRecord,
    )

# Unit-Frobenius Cartesian normalizations of the two closed-form couplings.
_INV_SQRT_FIVE = 1.0 / math.sqrt(5.0)
_BIS222_SCALE = math.sqrt(12.0 / 35.0)


def pullback_operand(tensor: torch.Tensor) -> torch.Tensor:
    """Detach a reference input, copying inference tensors so autograd can save them."""
    return tensor.clone() if tensor.is_inference() else tensor.detach()


def _table_lookup(
    table: torch.Tensor,
    radius: torch.Tensor,
    stride: float,
    table_max: float,
    width: int,
) -> torch.Tensor:
    """Evaluate a uniform quintic table with a clamped high-distance tail."""
    coordinate = radius.clamp(min=0.0, max=table_max)
    index = torch.floor(coordinate / stride).to(torch.int64)
    index = index.clamp(max=table.shape[0] - 1)
    dx = (coordinate - index.to(coordinate.dtype) * stride)[:, None]
    row = table[index]
    quartet = row[:, : 4 * width].reshape(-1, width, 4)
    pair = row[:, 4 * width :].reshape(-1, width, 2)
    return (
        quartet[..., 0]
        + (
            quartet[..., 1]
            + (
                quartet[..., 2]
                + (quartet[..., 3] + (pair[..., 0] + pair[..., 1] * dx) * dx) * dx
            )
            * dx
        )
        * dx
    )


def from_graph(
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    destination_order: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    *tail: Any,
    blocks_record: torch.Tensor | None = None,
) -> ReferenceInputs:
    """Decode the generic operator arguments for reference evaluation."""
    first_scalar = TABLE_COUNT + 1
    end = first_scalar + SCALAR_COUNT
    check_split_tensors(*tail[end:])
    return ReferenceInputs.from_tables(
        edge_vec,
        edge_index,
        edge_mask,
        atype,
        *tail[:TABLE_COUNT],
        *tail[first_scalar:end],
        blocks_record=blocks_record,
    )


@dataclass(frozen=True)
class ReferenceInputs:
    """Graph endpoints, dense tables and physical parameters of one evaluation.

    ``tables.spin`` has shape (N, 3) in a spin-conditioned model and is empty
    otherwise. For a multiblock model, ``blocks_record`` contains one row per
    subsequent block. The optional exchange refreshes the halo features
    before each such block.
    """

    edge_vec: torch.Tensor
    edge_index: torch.Tensor
    edge_mask: torch.Tensor
    atype: torch.Tensor
    tables: OperatorTables
    profile: DescriptorProfile
    table_stride: float
    table_max: float
    rcut: float
    eps: float
    degree_floor: float
    contact_inner: float
    blocks_record: torch.Tensor | None
    exchange: Callable[[torch.Tensor], torch.Tensor] | None

    @classmethod
    def from_tables(
        cls,
        edge_vec: torch.Tensor,
        edge_index: torch.Tensor,
        edge_mask: torch.Tensor,
        atype: torch.Tensor,
        *tail: Any,
        blocks_record: torch.Tensor | None = None,
        exchange: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> ReferenceInputs:
        """Extract the reference tables and scalars in native descriptor order."""
        tables = OperatorTables(*tail[:TABLE_COUNT])
        lmax, *geometry = tail[TABLE_COUNT:]
        return cls(
            edge_vec,
            edge_index,
            edge_mask,
            atype,
            tables,
            tables.profile(lmax),
            *geometry,
            blocks_record,
            exchange,
        )

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the descriptor and a zero state matching the native saved-state shape.

        The reference backward recomputes the descriptor from its inputs.
        """
        value = self.descriptor()
        return value, value.new_zeros((value.shape[0], self.profile.state_width))

    @torch.inference_mode(False)
    def cotangents(
        self,
        descriptor_gradient: torch.Tensor,
        pair_table: torch.Tensor | None = None,
        pair_seed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiate the descriptor and optional seeded analytical pair energy.

        A destination scan emits the on-site spin gradient per node and the
        neighbor part per edge. Treating the source moments of individual
        edges as independent leaves reproduces this split. The caller reduces
        the edge gradients onto their source nodes.
        """
        has_spin = self.profile.has_spin
        value = pullback_operand(self.edge_vec).requires_grad_(True)
        tables = OperatorTables(*map(pullback_operand, self.tables))
        moment = tables.spin.requires_grad_(has_spin)
        edge_moment = (
            moment.detach()[self.edge_index[0].to(torch.long)].requires_grad_(True)
            if has_spin
            else None
        )
        pair_energy = value.new_empty((0,), dtype=torch.float64)
        with torch.enable_grad():
            inputs = replace(
                self,
                edge_vec=value,
                edge_index=pullback_operand(self.edge_index),
                edge_mask=pullback_operand(self.edge_mask),
                atype=pullback_operand(self.atype),
                tables=tables,
                blocks_record=pullback_operand(self.blocks_record)
                if self.blocks_record is not None
                else None,
            )
            descriptor = inputs.descriptor(edge_moment)
            seed = pullback_operand(descriptor_gradient).to(descriptor.dtype)
            objective = (descriptor * seed).sum()
            if pair_table is not None and pair_table.numel():
                assert pair_seed is not None
                from deepmd.dpmodel.composition.terms.inner_potential import (
                    atomic_pair_energies,
                )

                pair_energy = atomic_pair_energies(
                    value,
                    inputs.edge_index,
                    inputs.atype,
                    inputs.edge_mask,
                    pullback_operand(pair_table),
                    inputs.atype.shape[0],
                )
                objective = (
                    objective
                    + (
                        pair_energy[:, 0] * pullback_operand(pair_seed).reshape(-1)
                    ).sum()
                )
            gradients = torch.autograd.grad(
                objective,
                (value, moment, edge_moment) if has_spin else (value,),
                materialize_grads=True,
            )
        return (
            gradients[0],
            gradients[1] if has_spin else value.new_empty((0,), dtype=torch.float32),
            gradients[2] if has_spin else value.new_empty((0,), dtype=torch.float32),
            pair_energy.detach(),
        )

    def _unpack_coupling(
        self, record: CouplingRecord
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode a Gaunt tensor, flattened probe indices and scales for all blocks."""
        components = slice(record.nonzero_begin, record.probe_begin)
        packed = self.tables.coupling_entry[components]
        shape = tuple(2 * degree + 1 for degree in record.degrees)
        coupling = self.tables.coupling_value.new_zeros(shape)
        coupling[packed & 0xFF, (packed >> 8) & 0xFF, (packed >> 16) & 0xFF] = (
            self.tables.coupling_value[components]
        )
        probes = slice(record.probe_begin, record.probe_begin + record.probe_count)
        selection = self.tables.coupling_entry[probes]
        _, degree_2, degree_3 = record.degrees
        rank_2 = self.profile.ranks[degree_2 - 1]
        rank_3 = self.profile.ranks[degree_3 - 1]
        flat = ((selection & 0xFF) * rank_2 + ((selection >> 8) & 0xFF)) * rank_3 + (
            (selection >> 16) & 0xFF
        )
        return coupling, flat.to(torch.long), self.tables.coupling_value[probes]

    def descriptor(self, edge_spin: torch.Tensor | None = None) -> torch.Tensor:
        """Evaluate the descriptor with optional independent source spins per edge.

        The radial table and envelopes read the contact-clamped separation.
        Bond directions always use the true geometry. Pair tables are indexed
        by ``center * (T + 1) + neighbor``, including the padding type.
        """
        tables = self.tables
        compute = self.edge_vec.to(torch.float32)
        source, destination = self.edge_index.to(torch.long)
        node_count = self.atype.shape[0]
        channels = tables.type_embedding.shape[1]
        type_count = tables.type_embedding.shape[0]
        profile = self.profile
        xp = array_api_compat.array_namespace(compute)
        radial_modes = (
            0 if tables.pair_mixing.numel() == 0 else int(tables.pair_mixing.shape[2])
        )

        # === Step 1. Build the masked edge geometry ===
        radius = torch.sqrt((compute * compute).sum(dim=-1) + float(self.eps) ** 2)
        direction = compute / radius[:, None]
        center_type = self.atype[destination]
        neighbor_type = self.atype[source]
        mask = (
            self.edge_mask
            & (neighbor_type < type_count - 1)
            & (center_type < type_count - 1)
        )
        maskf = mask.to(compute.dtype)
        pair_index = center_type * type_count + neighbor_type
        seen = radius
        if tables.contact_edges.numel() != 0:
            edge = tables.contact_edges.to(compute.dtype)[pair_index]
            seen, _ = contact_separation(radius, edge, float(self.contact_inner))
        envelope = c3_envelope(seen, float(self.rcut)) * maskf

        # === Step 2. Evaluate the ordered FiLM amplitude ===
        tabulated = _table_lookup(
            tables.table.to(compute.device),
            seen,
            float(self.table_stride),
            float(self.table_max),
            channels + radial_modes,
        )
        film = tables.pair_film[pair_index]
        amplitude = tabulated[:, :channels] * film[..., 0] + film[..., 1]
        if radial_modes > 0:
            amplitude = amplitude + torch.einsum(
                "ecr,er->ec",
                tables.pair_mixing[pair_index],
                tabulated[:, channels:],
            )
        amplitude = amplitude * envelope[:, None]
        basis = build_angular_basis(direction, profile.lmax) * maskf[:, None]

        # === Step 3. Reduce both envelope masses and every degree-wise moment ===
        envelope_squared = envelope * envelope
        scalar_mass = torch.zeros(
            node_count,
            dtype=compute.dtype,
            device=compute.device,
        ).index_add_(0, destination, envelope_squared)
        angular_mass = torch.zeros(
            node_count,
            dtype=compute.dtype,
            device=compute.device,
        ).index_add_(0, destination, envelope_squared * envelope_squared)
        scalar_divisor = torch.sqrt(scalar_mass + float(self.degree_floor))[:, None]
        angular_divisor = torch.sqrt(angular_mass + float(self.degree_floor))[:, None]
        scalar_norm = torch.reciprocal(scalar_divisor)
        angular_norm = torch.reciprocal(angular_divisor)[:, :, None]

        blocks = [
            torch.zeros(
                node_count,
                1,
                channels,
                dtype=compute.dtype,
                device=compute.device,
            ).index_add_(0, destination, amplitude[:, None, :])
            * scalar_norm[:, None]
        ]
        for degree, width in enumerate(profile.degree_channels[1:], start=1):
            payload = (
                basis[:, degree**2 : (degree + 1) ** 2, None]
                * amplitude[:, None, :width]
                * envelope[:, None, None]
            )
            blocks.append(
                torch.zeros(
                    node_count,
                    2 * degree + 1,
                    width,
                    dtype=compute.dtype,
                    device=compute.device,
                ).index_add_(0, destination, payload)
                * angular_norm
            )

        # === Step 4. Prepare the common readout of every block ===
        center_type_embedding = tables.type_embedding[self.atype]
        layout = coupling_layout(profile.lmax, profile.ranks, profile.bispectrum_base)
        couplings = [
            (record, *self._unpack_coupling(record)) for record in layout.records
        ]
        gram_widths = profile.degree_channels[1:]
        if profile.spin is not None:
            gram_widths += (profile.spin.vector_width, profile.spin.quadrupole_width)
        grams = {
            width: tuple(
                torch.as_tensor(array, device=compute.device)
                for array in half_gram_layout(width, np.float32)
            )
            for width in dict.fromkeys(gram_widths)
        }

        def gram(block: torch.Tensor) -> torch.Tensor:
            return half_gram(block, *grams[block.shape[-1]], xp)

        # === Step 5. Reduce the native spin families ===
        # Spin moments remain fixed after the first block. Only the cross
        # Gram with geometric moments depends on the current block.
        spin_grams = []
        spin_scalars = []
        orbit_quadrupole = None
        if profile.spin is not None:
            edge_moment = tables.spin[source] if edge_spin is None else edge_spin
            magnitude, coordination, vector, tensor = _reference_spin_moments(
                tables.spin,
                edge_moment,
                tables.spin_pair,
                tables.spin_type,
                self.atype,
                source,
                destination,
                pair_index,
                direction,
                tabulated,
                envelope,
                angular_norm,
                node_count,
                profile.spin,
            )
            # The first quadrupole entry is the on-site self-term.
            # Homogeneity gives |B_2(s)|^2 = |s|^4, so it is a per-type
            # multiple of the squared on-site vector self-term.
            spin_grams = [gram(vector), gram(tensor)[:, 1:]]
            spin_scalars = [magnitude, coordination]
            if profile.spin.spin_mode == "orbit":
                orbit_quadrupole = tensor.transpose(1, 2)

        def readout(moments: list[torch.Tensor]) -> torch.Tensor:
            """Contract the moments of one block into its calibrated invariants."""
            # === Align, project, and contract the invariant readout ===
            width_one, width_two = profile.degree_channels[1:3]
            rank_one, rank_two = profile.ranks[:2]
            aligned = list(moments)
            aligned[1] = moments[1] @ tables.readout_matrices[0, :width_one, :width_one]
            aligned[2] = moments[2] @ tables.readout_matrices[2, :width_two, :width_two]
            probes = list(aligned[1:])
            probes[0] = aligned[1] @ tables.readout_matrices[4, :width_one, :rank_one]
            probes[1] = aligned[2] @ tables.readout_matrices[6, :width_two, :rank_two]

            vectors = probes[0].transpose(1, 2)
            tensors = packed_l2_to_stf(probes[1].transpose(1, 2))
            tensor_vector = (
                tensors[:, :, None] @ vectors[:, None, :, :, None]
            ).squeeze(-1)
            parts: dict[int, torch.Tensor] = {}
            for record, coupling, selection, scale in couplings:
                degree_1, degree_2, degree_3 = record.degrees
                full = contract_bispectrum(
                    coupling,
                    probes[degree_1 - 1],
                    probes[degree_2 - 1],
                    probes[degree_3 - 1],
                    xp,
                )
                parts[record.coordinate] = full[:, selection] * scale

            parts[profile.bispectrum_base] = _closed_form_112(
                vectors,
                tensor_vector,
                rank_one,
                rank_two,
            )
            parts[layout.coordinate_222] = _closed_form_222(tensors)

            spin_blocks = list(spin_grams)
            if orbit_quadrupole is not None:
                # The spin quadrupole couples to unaligned geometric moments.
                spin_blocks.append((orbit_quadrupole @ moments[2]).flatten(start_dim=1))

            # === Assemble and calibrate the invariant output ===
            quartic = (tensor_vector * tensor_vector).sum(dim=-1).flatten(start_dim=1)
            descriptor = torch.cat(
                [
                    moments[0][:, 0, :],
                    *[gram(block) for block in aligned[1:]],
                    *[parts[key] for key in sorted(parts)],
                    quartic,
                    *spin_blocks,
                    *spin_scalars,
                    scalar_divisor,
                    angular_divisor,
                    center_type_embedding,
                ],
                dim=-1,
            )
            centered = descriptor - tables.output_mean[None, :]
            return centered * tables.output_inv_std[None, :]

        # === Step 6. Run subsequent message-passing blocks ===
        moments = blocks
        if self.blocks_record is not None and self.blocks_record.numel() > 0:
            attention = block_layout(profile)
            for record in self.blocks_record:
                invariants = readout(moments)
                moments = further_block_moments(
                    record,
                    attention,
                    blocks,
                    moments,
                    invariants,
                    amplitude,
                    basis,
                    envelope,
                    seen,
                    source,
                    destination,
                    scalar_divisor,
                    angular_divisor,
                    self.exchange,
                )
        return readout(moments)


def _reference_spin_moments(
    spin: torch.Tensor,
    edge_spin: torch.Tensor,
    spin_pair: torch.Tensor,
    spin_type: torch.Tensor,
    atype: torch.Tensor,
    source: torch.Tensor,
    destination: torch.Tensor,
    pair_index: torch.Tensor,
    direction: torch.Tensor,
    radial: torch.Tensor,
    envelope: torch.Tensor,
    angular_norm: torch.Tensor,
    node_count: int,
    layout: SpinLayout,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Reduce the native spin families into their four moment blocks.

    The moment enters through the conditioned node quantity
    :math:`\hat{\mathbf s}_i=w_{a_i}\mathbf s_i`, where :math:`w` is the
    per-type gate divided by the per-type reference magnitude. Every
    neighbor family then shares one edge weight, the spin counterpart of the
    geometric amplitude,

    .. math::

       \phi^{s}_{ij,c}=\chi_{ij}^2\bigl(
         \gamma^{s}_{ab,c}g_c(\rho_{ij})+\beta^{s}_{ab,c}\bigr),

    whose squared envelope matches the weight of every non-scalar geometric
    moment. The reduced families therefore share the angular normalizer and
    need no neighborhood mass of their own. In orbit mode the bond-projected
    family reads the edge direction, and through it the spin branch
    contributes to the coordinate gradient angularly as well as radially.

    The on-site channel leads each non-scalar block and is node local: it is
    written outside the division, so an invariant pairing it with a neighbor
    channel carries exactly one neighborhood normalizer.

    Parameters
    ----------
    spin
        Raw per-node magnetic moments with shape ``(N, 3)``.
    edge_spin
        Raw moment of the source node of every edge with shape ``(E, 3)``.
    spin_pair
        Ordered spin scale and shift with shape ``((T + 1) ** 2, C_s, 2)``.
    spin_type
        Per-type gate over reference, bare gate, on-site vector weight and
        on-site quadrupole weight with shape ``(T + 1, 4)``.
    atype
        Flat node types with shape ``(N,)``.
    source
        Source node index of each edge with shape ``(E,)``.
    destination
        Destination node index of each edge with shape ``(E,)``.
    pair_index
        Ordered type-pair index of each edge with shape ``(E,)``.
    direction
        Regularized unit edge directions with shape ``(E, 3)``.
    radial
        Tabulated distance maps with shape ``(E, channels + radial_modes)``;
        the leading ``C_s`` columns are read.
    envelope
        Masked C³ envelope with shape ``(E,)``.
    angular_norm
        Reciprocal angular divisor with shape ``(N, 1, 1)``.
    node_count
        Number of nodes ``N``.
    layout
        Spin channel widths, symmetry and neighbor payload order.

    Returns
    -------
    magnitude
        Neighbor moment magnitudes with shape ``(N, C_s)``.
    coordination
        Magnetic effective coordination with shape ``(N, C_s)``.
    vector
        Joint degree-one spin block, with width ``1 + 2 C_s`` in orbit mode
        and ``1 + C_s`` in exchange mode, holding
        the on-site moment, the isotropic neighbor channels and the
        bond-projected neighbor channels in that order.
    tensor
        Degree-two spin block with shape ``(N, 5, 2)``.
    """
    spin_channels = layout.spin_channels
    orbit = layout.spin_mode == "orbit"
    weights = spin_type[atype]
    conditioned = spin.to(envelope.dtype) * weights[:, 0:1]
    neighbor = edge_spin.to(envelope.dtype) * weights[source, 0:1]
    film = spin_pair[pair_index]
    weight = (radial[:, :spin_channels] * film[..., 0] + film[..., 1]) * (
        envelope * envelope
    )[:, None]
    # Component of the neighbor moment along the bond, carried back as a
    # vector so that the block Gram turns it into the bond-resolved
    # invariants. The masked envelope already zeroes excluded edges, so the
    # unmasked direction cannot leak through the amplitude.
    bond = (
        direction * (neighbor * direction).sum(dim=-1, keepdim=True) if orbit else None
    )

    # Payload layout: [M0, Mw, V_neighbor, P_neighbor, Q_neighbor] with the
    # harmonic component as the outer axis of each non-scalar family, matching
    # the geometric moment convention. The magnetic coordination reads the bare
    # neighbor gate because it counts neighbors that carry a moment rather
    # than the moments themselves, and is therefore nonzero at vanishing spin.
    families = [
        weight * (neighbor * neighbor).sum(dim=-1, keepdim=True),
        weight * weights[source, 1:2],
        (neighbor[:, :, None] * weight[:, None, :]).flatten(start_dim=1),
    ]
    if orbit:
        families.append((bond[:, :, None] * weight[:, None, :]).flatten(start_dim=1))
    families.append(harmonic_blocks(neighbor, lmin=2, lmax=2)[0] * weight[:, :1])
    payload = torch.cat(families, dim=-1)
    reduced = (
        torch.zeros(
            node_count,
            payload.shape[1],
            dtype=payload.dtype,
            device=payload.device,
        ).index_add_(0, destination, payload)
        * angular_norm[:, :, 0]
    )

    onsite_vector = conditioned * weights[:, 2:3]
    onsite_tensor = harmonic_blocks(conditioned, lmin=2, lmax=2)[0] * weights[:, 3:4]
    return layout.split_neighbors(
        reduced, onsite_vector, onsite_tensor, array_api_compat.array_namespace(reduced)
    )


def _closed_form_112(
    vectors: torch.Tensor,
    tensor_vector: torch.Tensor,
    rank_one: int,
    rank_two: int,
) -> torch.Tensor:
    """Contract the ``112`` triple from the shared ``Q_b v_a`` intermediate."""
    values = []
    for first in range(rank_one):
        for second in range(first, rank_one):
            scale = 1.0 if first == second else math.sqrt(2.0)
            for index in range(rank_two):
                values.append(
                    -scale
                    * _INV_SQRT_FIVE
                    * (vectors[:, first] * tensor_vector[:, index, second]).sum(dim=-1)
                )
    return torch.stack(values, dim=-1)


def _closed_form_222(tensors: torch.Tensor) -> torch.Tensor:
    """Contract the symmetric ``222`` triple over the two degree-two probes.

    One operator ordering suffices because the factors are symmetric, so
    ``tr(ABC) = tr((ABC)^T) = tr(CBA) = tr(ACB)``.
    """
    values = []
    for first, second, third, scale in (
        (0, 0, 0, 1.0),
        (0, 0, 1, math.sqrt(3.0)),
        (0, 1, 1, math.sqrt(3.0)),
        (1, 1, 1, 1.0),
    ):
        product = tensors[:, first] @ tensors[:, second] @ tensors[:, third]
        values.append(
            -_BIS222_SCALE
            * scale
            * torch.linalg.diagonal(product, dim1=-2, dim2=-1).sum(-1)
        )
    return torch.stack(values, dim=-1)


def compressed_features(
    descriptor: Any,
    graph: Any,
    atype: torch.Tensor,
    spin: torch.Tensor | None = None,
    *,
    exchange: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Evaluate the same radial and ordered-pair tables as a native descriptor."""
    inputs = ReferenceInputs.from_tables(
        graph.edge_vec,
        graph.edge_index,
        graph.edge_mask,
        atype,
        *compressed_operator_arguments(descriptor, spin),
        int(descriptor.lmax),
        *descriptor._compression_scalars,
        blocks_record=descriptor.compress_blocks,
        exchange=exchange,
    )
    return inputs.descriptor().to(graph.edge_vec.dtype)
