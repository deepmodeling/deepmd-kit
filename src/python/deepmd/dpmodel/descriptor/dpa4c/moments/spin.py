# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Native per-atom spin channels for DPA4C.

The magnetic moment :math:`\mathbf s` is an *axial* vector: under spatial
inversion the edge direction flips while the spin does not, and under time
reversal the spin flips while the geometry does not. Labelling every channel
by its angular degree :math:`\ell` and by its spin order :math:`\sigma`
(modulo two), and restricting every angular coupling to the genuine Gaunt
couplings the descriptor already uses (:math:`\ell_1+\ell_2+\ell_3` even),
gives

.. math::

   p=(-1)^{\ell}(-1)^{\sigma},\qquad t=(-1)^{\sigma},

so the two Z2 conditions decouple into the even-degree rule DPA4C already
enforces and one new rule: **only contractions of even total spin order may be
emitted**. The channel families below are laid out so that this rule is
realized by the block structure itself rather than by a per-entry filter.

The default ``orbit`` mode accumulates five families. ``exchange`` omits
``P`` and the spin/geometric quadrupole cross Gram; its contractions are
invariant under independent rotations of the moments and the geometry.

============  ============  ==============  ====================================
Family        :math:`\ell`  :math:`\sigma`  Content
============  ============  ==============  ====================================
``V``         1             1               centre and neighbour spin vectors
``P``         1             1               bond-projected neighbour spins
``Q``         2             0               centre and neighbour spin quadrupoles
``M0``        0             0               weighted squared spin norm
``Mw``        0             0               magnetic effective coordination
============  ============  ==============  ====================================

``P`` is the one family that reads the edge direction. Each of its channels
accumulates :math:`(\hat{\mathbf s}_j\cdot\hat{\mathbf u}_{ij})
\hat{\mathbf u}_{ij}`, a Cartesian vector carrying one moment and two factors
of the unit bond direction. Spatial inversion flips both direction factors and
leaves the moment alone, so the product is even; time reversal flips the
moment alone, so it is odd. That is exactly the grading of ``V``, which is why
the two occupy one block on the channel axis and the Gram of that block emits
every resulting invariant with no filtering rule of its own. Because ``P``
depends on where a neighbour lies, the spin branch carries an angular
cotangent and its coordinate gradient flows through the direction as well as
through the distance.

Their admissible contractions are the Gram of the joint ``V``/``P`` block
(Heisenberg exchange, symmetric anisotropic two-ion exchange, and the
collective anisotropies), the Gram of ``Q`` (biquadratic exchange), the cross
Gram of ``Q`` against the geometric degree-two moments (single-ion
anisotropy), and ``M0``/``Mw`` emitted directly. The cross Gram of the vector
block against the geometric degree-one moments has odd spin order and is
deliberately absent.

The ``P`` Gram contains collective antisymmetric exchange as well. Its
neighbour-pair term is proportional to
:math:`(\mathbf s_j\cdot\mathbf u_j)(\mathbf s_k\cdot\mathbf u_k)
(\mathbf u_j\cdot\mathbf u_k)`. The antisymmetric part of its spin
bilinear matrix is
:math:`\tfrac12(\mathbf u_j\cdot\mathbf u_k)
(\mathbf u_j\times\mathbf u_k)\cdot(\mathbf s_j\times\mathbf s_k)`,
a geometry-dependent Dzyaloshinskii-Moriya form. Its coefficient is constrained
by the shared projected-spin channels; there is no independent general
antisymmetric exchange tensor. ``exchange`` omits this family and is invariant
under independent spin-space rotations.

``Mw`` measures the weighted coordination of spin-enabled neighbors even
when their moments vanish. It is independent of the spin values and does
not contribute to the magnetic force.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.composition.models.spin_types import (
    validate_spin_mode,
)
from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    get_xp_precision,
    is_half_precision,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.dpa4c.moments.gram import (
    half_gram,
    half_gram_layout,
)
from deepmd.dpmodel.math.cartesian_harmonics import (
    harmonic_blocks,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.nn.state.parameters import (
    restore_parameters,
    serialize_parameters,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

    import torch

    from deepmd.dpmodel.descriptor.embedding.type_tables import (
        TypeSelection,
    )
    from deepmd.tensors.array_api import (
        Array,
    )

#: Number of quadrupole channels reduced over neighbours. One channel is
#: enough for the biquadratic exchange it enables, and each further channel
#: costs five moment accumulators against the three of a vector channel.
NEIGHBOR_QUADRUPOLE_CHANNELS = 1


def derive_spin_channels(degree_channels: Sequence[int]) -> int:
    """Derive the neighbour spin channel width.

    The spin channels index independent radial shapes of the effective
    exchange function, and they read the leading channels of the same shared
    radial map as the geometric degrees. The width is tied to the degree-two
    width, which is the narrowest multi-channel degree of every supported
    profile: that keeps the spin Gram, which grows quadratically, in
    proportion to the rest of the profile, and it guarantees that every spin
    channel addresses an already-evaluated radial channel.

    Parameters
    ----------
    degree_channels
        Channel widths for degrees zero through ``lmax``. The profile must
        reach degree two, which every supported ``lmax`` does.

    Returns
    -------
    int
        Neighbour spin channel width :math:`C_s`.

    Raises
    ------
    ValueError
        If the degree profile does not reach degree two.
    """
    if len(degree_channels) < 3:
        raise ValueError(
            "DPA4C native spin requires a degree profile reaching degree two, "
            f"got {list(degree_channels)}"
        )
    return int(degree_channels[2])


class SpinLayout:
    """Dimensions and packing of magnetic features for a degree profile."""

    def __init__(self, degree_channels: Sequence[int], spin_mode: str) -> None:
        self.spin_mode = validate_spin_mode(spin_mode)
        self.degree_channels = [int(width) for width in degree_channels]
        self.spin_channels = derive_spin_channels(self.degree_channels)

    @property
    def vector_width(self) -> int:
        r"""Return the channel width of the joint degree-one spin block.

        The block holds the on-site moment, the :math:`C_s` isotropic
        neighbour channels ``V`` and the :math:`C_s` bond-projected neighbour
        channels ``P`` in ``orbit`` mode. ``exchange`` omits ``P``.
        ``P`` is given the full spin width rather than a
        narrower one because the readout is linear in the emitted Gram
        entries: the effective radial profile of an interaction is the span of
        the channel amplitudes the fitting network mixes, so a narrower ``P``
        would confine the symmetric anisotropic exchange to a smaller function
        space than the isotropic exchange beside it and than the single-ion
        anisotropy, which already reaches :math:`C_2=C_s` geometric channels
        through its cross Gram. Reusing the leading :math:`C_s` amplitudes
        costs no extra radial evaluation.
        """
        return 1 + self.spin_channels * (2 if self.spin_mode == "orbit" else 1)

    @property
    def quadrupole_width(self) -> int:
        """Return the channel width of the degree-two spin block."""
        return 1 + NEIGHBOR_QUADRUPOLE_CHANNELS

    @property
    def edge_width(self) -> int:
        """Return the width of the per-edge payload reduced over neighbours.

        The layout is ``[M0, Mw, V_neighbor, P_neighbor, Q_neighbor]`` with
        the harmonic component as the outer axis of each non-scalar family,
        matching the geometric moment convention. ``exchange`` omits ``P_neighbor``.
        """
        return (
            2 * self.spin_channels
            + 3 * self.spin_channels * (2 if self.spin_mode == "orbit" else 1)
            + 5 * NEIGHBOR_QUADRUPOLE_CHANNELS
        )

    @property
    def node_width(self) -> int:
        """Return the width of the node-local on-site payload ``[V_o, Q_o]``."""
        return 3 + 5

    @property
    def moment_width(self) -> int:
        """Return the total spin moment width appended to the flat state."""
        return self.edge_width + self.node_width

    def get_dim_out(self) -> int:
        """Return the invariant width contributed by the spin channels.

        Returns
        -------
        int
            Upper triangles of the two spin Grams, the full cross Gram against
            the geometric degree-two moments in ``orbit`` mode, and the two
            scalar families.
        """
        # The quadrupole Gram omits the on-site self-term.
        return (
            self.vector_width * (self.vector_width + 1) // 2
            + self.quadrupole_width * (self.quadrupole_width + 1) // 2
            - 1
            + (
                self.quadrupole_width * self.degree_channels[2]
                if self.spin_mode == "orbit"
                else 0
            )
            + 2 * self.spin_channels
        )

    def split_neighbors(
        self, reduced: Array, onsite_vector: Array, onsite_tensor: Array, xp: Any
    ) -> tuple[Array, Array, Array, Array]:
        """Unpack normalized neighbor moments and join the on-site channels.

        The reduced rows have shape ``(N, edge_width)``. The on-site vector
        and quadrupole have shapes ``(N, 3)`` and ``(N, 5)``, respectively.
        The two scalar blocks precede the joint vector and quadrupole blocks.
        """
        nodes = reduced.shape[0]
        channels = self.spin_channels
        neighbor_quadrupole = NEIGHBOR_QUADRUPOLE_CHANNELS
        offset = 0
        magnitude = reduced[:, offset : offset + channels]
        offset += channels
        coordination = reduced[:, offset : offset + channels]
        offset += channels
        neighbor_vector = xp.reshape(
            reduced[:, offset : offset + 3 * channels],
            (nodes, 3, channels),
        )
        offset += 3 * channels
        bond_channels = channels if self.spin_mode == "orbit" else 0
        neighbor_bond = xp.reshape(
            reduced[:, offset : offset + 3 * bond_channels],
            (nodes, 3, bond_channels),
        )
        offset += 3 * bond_channels
        neighbor_tensor = xp.reshape(
            reduced[:, offset : offset + 5 * neighbor_quadrupole],
            (nodes, 5, neighbor_quadrupole),
        )
        # The on-site channel leads each block so that its Gram entries
        # against the neighbour channels, which carry the two-body physics,
        # occupy the first row of the upper triangle.
        return (
            magnitude,
            coordination,
            xp.concat(
                [onsite_vector[:, :, None], neighbor_vector, neighbor_bond],
                axis=-1,
            ),
            xp.concat([onsite_tensor[:, :, None], neighbor_tensor], axis=-1),
        )


class SpinChannels(Module, SpinLayout):
    r"""Accumulate and contract the native spin channels of DPA4C.

    The per-atom spin enters through one conditioned node quantity

    .. math::

       \hat{\mathbf s}_i=\frac{m_{a_i}}{s^{\mathrm{ref}}_{a_i}}\,\mathbf s_i,

    where :math:`m` is the per-type spin mask and :math:`s^{\mathrm{ref}}` the
    per-type reference magnitude. The mask is multiplicative and is applied
    once, so :math:`\partial E/\partial\mathbf s_i` vanishes identically -- at
    every derivative order -- for a type that carries no magnetic degree of
    freedom. Relying on the dataset convention :math:`\mathbf s=0` would not
    achieve this, because the force loss differentiates the magnetic force
    again and therefore probes the spin direction even where the value is
    zero.

    Neighbour contributions share the radial map of the geometric branch and
    add one ordered type-pair cache of their own:

    .. math::

       \phi^{s}_{ij,c}=\chi_{ij}^2\bigl(
         \gamma^{s}_{ab,c}g_c(\rho_{ij})+\beta^{s}_{ab,c}\bigr).

    The squared envelope matches the weight of every non-scalar geometric
    moment, so the neighbour spin families share the existing normalizer
    :math:`n^{(+)}` and need no neighbourhood mass of their own. Unlike the
    geometric scale, :math:`\gamma^{s}` is signed: the exchange interaction of
    an ordered pair may have either sign, and the shared radial map cannot
    supply that sign per pair.

    Parameters
    ----------
    ntypes
        Number of real atom types.
    degree_channels
        Channel widths for degrees zero through ``lmax``.
    use_spin
        Per-type flags marking which atom types carry a magnetic moment. Every
        weight is sized by the type count rather than by the magnetic subset,
        and the flags only build the per-type gate, which is derived from the
        configuration rather than serialized. An all-false mask is therefore a
        supported configuration: it contributes an identical zero and keeps the
        full set of spin parameters, which is what a spin-free pretrain needs in
        order to declare its magnetic types at fine-tune time.
    spin_mode
        ``exchange`` keeps independent spin-space rotations; ``orbit`` also
        couples the moments to the bond directions and geometric quadrupoles.
    precision
        Parameter precision.
    trainable
        Whether the on-site weights receive optimizer updates.
    seed
        Random seed.

    Raises
    ------
    ValueError
        If ``use_spin`` does not have one entry per real atom type.
    """

    _type_parameters = ("adam_spin_vector_weight", "adam_spin_quadrupole_weight")
    parameter_names = (*_type_parameters, "spin_gate")

    def __init__(
        self,
        ntypes: int,
        degree_channels: Sequence[int],
        use_spin: Sequence[bool],
        *,
        spin_mode: str = "orbit",
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        seed: int | list[int] | None = None,
    ) -> None:
        if len(use_spin) != int(ntypes):
            raise ValueError(
                f"`use_spin` must contain {int(ntypes)} entries, got {len(use_spin)}"
            )
        super().__init__(degree_channels, spin_mode)
        self.ntypes = int(ntypes)
        self.use_spin = [bool(flag) for flag in use_spin]
        self.precision = str(precision)
        self.trainable = bool(trainable)
        precision_dtype = PRECISION_DICT[self.precision.lower()]

        # === Per-type spin gate ===
        # The configuration determines the mask, including the padding row.
        set_buffer(
            self,
            "spin_mask",
            np.asarray(
                [1.0 if flag else 0.0 for flag in self.use_spin] + [0.0],
                dtype=precision_dtype,
            ),
            persistent=False,
        )
        # Per-type reference magnitude in the units of the dataset. Measured
        # by the descriptor calibration and therefore persistent; a unit
        # reference leaves the raw spin untouched.
        set_buffer(
            self,
            "spin_reference",
            np.ones(self.ntypes + 1, dtype=precision_dtype),
        )

        # === On-site weights ===
        # Each on-site weight enters cross terms linearly. The vector
        # self-contraction also contributes its square.
        rng = np.random.default_rng(child_seed(seed, 0))
        set_parameter(
            self,
            "adam_spin_vector_weight",
            rng.normal(0.0, 1.0, size=(self.ntypes + 1,)).astype(precision_dtype),
            trainable=self.trainable,
        )
        set_parameter(
            self,
            "adam_spin_quadrupole_weight",
            rng.normal(0.0, 1.0, size=(self.ntypes + 1,)).astype(precision_dtype),
            trainable=self.trainable,
        )

        # === Branch gate ===
        # One scalar on the whole branch, the only place all of it passes
        # through: the families reach the fitting network by several routes
        # and at two spin orders, so no weight inside the branch gates all of
        # them, and a factor applied to the conditioned moment instead would
        # enter the invariants quadratically and leave zero a stationary
        # point. DescrptDPA4C.build_invariant_descriptor applies the gate
        # after calibration so a closed gate zeros every spin feature.
        set_parameter(
            self,
            "spin_gate",
            np.zeros((1,), dtype=precision_dtype),
            trainable=self.trainable,
        )

        # Isometric half-vectorization of the two spin Grams. The quadrupole
        # block drops entry zero, its on-site self-term: the harmonic blocks
        # are homogeneous, so |B_2(s)|^2 = |s|^4 exactly and that entry is a
        # per-type constant times the square of the on-site self-term the
        # vector block already emits.
        vector_index, vector_scale = half_gram_layout(
            self.vector_width,
            precision_dtype,
        )
        set_buffer(self, "vector_gram_index", vector_index)
        set_buffer(self, "vector_gram_scale", vector_scale)
        quadrupole_index, quadrupole_scale = half_gram_layout(
            self.quadrupole_width,
            precision_dtype,
        )
        set_buffer(self, "quadrupole_gram_index", quadrupole_index[1:])
        set_buffer(self, "quadrupole_gram_scale", quadrupole_scale[1:])

    def remap_types(self, selection: TypeSelection) -> None:
        """Select the magnetic rows and retain each table's final padding row."""
        self.ntypes = len(selection.indices)
        self.use_spin = [self.use_spin[i] for i in selection.indices]
        set_buffer(self, "spin_mask", selection.rows(self.spin_mask), persistent=False)
        set_buffer(self, "spin_reference", selection.rows(self.spin_reference))
        for name in self._type_parameters:
            weight = selection.rows(getattr(self, name))
            set_parameter(self, name, weight, trainable=self.trainable)

    def call(self, spin_moments: Array, degree_two: Array) -> Array:
        r"""Contract the spin moments into invariants of even spin order.

        Parameters
        ----------
        spin_moments
            Flat spin moments with shape ``(N, moment_width)``, normalized and
            concatenated by the descriptor.
        degree_two
            Geometric degree-two moments with shape ``(N, 5, C_2)``.

        Returns
        -------
        Array
            Invariant spin features with shape ``(N, get_dim_out())``.
        """
        xp = array_api_compat.array_namespace(spin_moments)
        magnitude, coordination, vector, quadrupole = self.split(spin_moments, xp)
        parts = [
            half_gram(vector, self.vector_gram_index, self.vector_gram_scale, xp),
            half_gram(
                quadrupole, self.quadrupole_gram_index, self.quadrupole_gram_scale, xp
            ),
        ]
        if self.spin_mode == "orbit":
            # Both quadrupoles have even spin order. Their cross Gram carries
            # the single-ion anisotropy relative to the geometric environment.
            parts.append(
                xp.reshape(
                    xp.matmul(xp.permute_dims(quadrupole, (0, 2, 1)), degree_two),
                    (
                        spin_moments.shape[0],
                        self.quadrupole_width * self.degree_channels[2],
                    ),
                )
            )
        return xp.concat([*parts, magnitude, coordination], axis=-1)

    def split(self, spin_moments: Array, xp: Any) -> tuple[Array, Array, Array, Array]:
        """Unpack two scalar blocks, the joint vector block and the quadrupole block.

        Parameters
        ----------
        spin_moments
            Flat spin moments with shape ``(N, moment_width)``.
        xp
            Array namespace associated with ``spin_moments``.

        Returns
        -------
        magnitude
            Weighted sums of squared conditioned neighbour spin norms with
            shape ``(N, spin_channels)``.
        coordination
            Magnetic effective coordination with shape ``(N, spin_channels)``.
        vector
            Joint degree-one spin block with shape ``(N, 3, vector_width)``,
            holding the on-site moment and the ``V`` channels, followed by
            the ``P`` channels in ``orbit`` mode.
        quadrupole
            Degree-two spin block with shape ``(N, 5, quadrupole_width)``.
        """
        end = self.edge_width
        return self.split_neighbors(
            spin_moments[:, :end],
            spin_moments[:, end : end + 3],
            spin_moments[:, end + 3 :],
            xp,
        )

    def conditioned_spin(self, spin: Array, atype: Array) -> Array:
        r"""Apply the per-type spin mask and reference magnitude.

        Parameters
        ----------
        spin
            Per-node spin vectors with shape ``(N, 3)``.
        atype
            Flat node types with shape ``(N,)``. Padding nodes use type index
            ``ntypes`` and select the zero row.

        Returns
        -------
        Array
            Conditioned spin :math:`\hat{\mathbf s}` with shape
            ``(N, 3)``, exactly zero for non-magnetic and padding types.
            Half-precision models retain float32 through the spin contractions
            and the branch gate.
        """
        xp = array_api_compat.array_namespace(spin)
        device = array_api_compat.device(spin)
        dtype = get_xp_precision(xp, self.precision)
        # The reciprocal can overflow float16 for small references. A rare
        # nonzero moment can also push the quartic Gram beyond float16 range
        # before normalization and the learned gate reduce it.
        compute_dtype = xp.float32 if is_half_precision(dtype) else dtype
        gate = xp_asarray_nodetach(
            xp, self.spin_mask, dtype=compute_dtype, device=device
        )
        reference = xp_asarray_nodetach(
            xp, self.spin_reference, dtype=compute_dtype, device=device
        )
        index = xp.astype(atype, xp.int64, copy=False)
        weight = xp.take(gate / reference, index, axis=0)
        return xp.astype(spin, compute_dtype, copy=False) * weight[:, None]

    def onsite_payload(self, conditioned_spin: Array, atype: Array) -> Array:
        r"""Build the node-local on-site spin moments.

        The centre spin enters as the degree-one vector
        :math:`\lambda_{a}\hat{\mathbf s}_i` and the degree-two quadrupole
        :math:`\mu_{a}B_2(\hat{\mathbf s}_i)`. Both are polynomial in the
        spin, hence smooth at :math:`\hat{\mathbf s}=0`, and both are node
        local: they are written after the destination reduction and carry no
        neighbourhood normalizer. A cross term includes the normalizer of
        its neighbour factor. The vector self-contraction is unnormalized,
        and the quadrupole self-contraction is omitted.

        Parameters
        ----------
        conditioned_spin
            Conditioned spin with shape ``(N, 3)``.
        atype
            Flat node types with shape ``(N,)``.

        Returns
        -------
        Array
            On-site payload with shape ``(N, node_width)``.
        """
        xp = array_api_compat.array_namespace(conditioned_spin)
        device = array_api_compat.device(conditioned_spin)
        index = xp.astype(atype, xp.int64)
        vector_weight = xp.take(
            xp_asarray_nodetach(xp, self.adam_spin_vector_weight, device=device),
            index,
            axis=0,
        )
        quadrupole_weight = xp.take(
            xp_asarray_nodetach(xp, self.adam_spin_quadrupole_weight, device=device),
            index,
            axis=0,
        )
        quadrupole = harmonic_blocks(conditioned_spin, lmin=2, lmax=2)[0]
        return xp.concat(
            [
                conditioned_spin * vector_weight[:, None],
                quadrupole * quadrupole_weight[:, None],
            ],
            axis=-1,
        )

    def edge_payload(
        self,
        conditioned_spin: Array,
        atype: Array,
        source: Array,
        direction: Array,
        radial: Array,
        envelope: Array,
        pair_scale: Array,
        pair_shift: Array,
    ) -> Array:
        r"""Build the per-edge spin payload reduced over neighbours.

        Every family shares one edge amplitude, the spin counterpart of the
        geometric :math:`\phi_{ij}`

        .. math::

           \phi^{s}_{ij,c}=\chi_{ij}^2\bigl(
             \gamma^{s}_{ab,c}g_c(\rho_{ij})+\beta^{s}_{ab,c}\bigr),

        so the radial table is read once for the whole spin branch. The
        bond-projected family additionally contracts the unit edge direction,

        .. math::

           \mathbf P_{ij,c}=\phi^{s}_{ij,c}
           (\hat{\mathbf s}_j\cdot\hat{\mathbf u}_{ij})\hat{\mathbf u}_{ij},

        which is what makes the symmetric anisotropic exchange representable.

        Parameters
        ----------
        conditioned_spin
            Conditioned spin with shape ``(N, 3)``.
        atype
            Flat node types with shape ``(N,)``, read for the neighbour spin
            gate of the magnetic-coordination family.
        source
            Source node index of each edge with shape ``(E,)``.
        direction
            Regularized unit edge directions with shape ``(E, 3)``.
        radial
            Shared radial map with shape ``(E, channels)``; the leading
            ``spin_channels`` columns are read.
        envelope
            Masked C3 envelope with shape ``(E,)``.
        pair_scale
            Per-edge ordered spin scales with shape ``(E, spin_channels)``.
        pair_shift
            Per-edge ordered spin shifts with the same shape.

        Returns
        -------
        Array
            Edge payload with shape ``(E, edge_width)``.
        """
        xp = array_api_compat.array_namespace(conditioned_spin)
        device = array_api_compat.device(conditioned_spin)
        channels = self.spin_channels
        neighbor_spin = xp.take(conditioned_spin, source, axis=0)  # (E, 3)
        spin_amplitude = (radial[:, :channels] * pair_scale + pair_shift) * (
            envelope * envelope
        )[:, None]
        neighbor_gate = xp.take(
            xp.take(
                xp_asarray_nodetach(xp, self.spin_mask, device=device),
                xp.astype(atype, xp.int64),
                axis=0,
            ),
            source,
            axis=0,
        )[:, None]  # (E, 1)

        magnitude = xp.sum(neighbor_spin * neighbor_spin, axis=-1, keepdims=True)
        parts = [
            spin_amplitude * magnitude,
            spin_amplitude * neighbor_gate,
            xp.reshape(
                neighbor_spin[:, :, None] * spin_amplitude[:, None, :],
                (-1, 3 * channels),
            ),
        ]
        if self.spin_mode == "orbit":
            # The projected moment has axial parity because both direction
            # factors change sign under inversion. The envelope zeroes
            # excluded edges before their payload reaches the reduction.
            bond_spin = direction * xp.sum(
                neighbor_spin * direction, axis=-1, keepdims=True
            )
            parts.append(
                xp.reshape(
                    bond_spin[:, :, None] * spin_amplitude[:, None, :],
                    (-1, 3 * channels),
                )
            )
        quadrupole = harmonic_blocks(neighbor_spin, lmin=2, lmax=2)[0]
        parts.append(
            xp.reshape(
                quadrupole[:, :, None]
                * spin_amplitude[:, None, :NEIGHBOR_QUADRUPOLE_CHANNELS],
                (-1, 5 * NEIGHBOR_QUADRUPOLE_CHANNELS),
            )
        )
        return xp.concat(parts, axis=-1)

    def serialize(self) -> dict[str, Any]:
        """Serialize the spin channels.

        Returns
        -------
        dict[str, Any]
            Versioned configuration and persistent arrays. The per-type mask
            is deterministic from ``use_spin`` and is therefore rebuilt.
        """
        return {
            "@class": "SpinChannels",
            "@version": 1,
            "ntypes": self.ntypes,
            "degree_channels": list(self.degree_channels),
            "use_spin": list(self.use_spin),
            "spin_mode": self.spin_mode,
            "precision": self.precision,
            "trainable": self.trainable,
            "@variables": {
                "spin_reference": to_numpy_array(self.spin_reference),
                **serialize_parameters(self),
            },
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> SpinChannels:
        """Deserialize a :class:`SpinChannels`.

        Parameters
        ----------
        data
            Versioned dictionary produced by :meth:`serialize`.

        Returns
        -------
        SpinChannels
            Reconstructed spin channels.

        Raises
        ------
        ValueError
            If the payload does not describe a :class:`SpinChannels`.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        if data.pop("@class") != "SpinChannels":
            raise ValueError("Invalid serialized class for SpinChannels")
        variables = data.pop("@variables")
        obj = cls(**data)
        obj.set_variables(variables)
        return obj

    def set_variables(self, variables: dict[str, Any]) -> None:
        """Restore the persistent arrays.

        Parameters
        ----------
        variables
            Mapping produced by the ``@variables`` block of :meth:`serialize`.
        """
        values = variables.copy()
        self.set_spin_reference(values.pop("spin_reference"))
        restore_parameters(self, values)

    def set_spin_reference(self, reference: np.ndarray) -> None:
        """Store the per-type reference magnitudes.

        Parameters
        ----------
        reference
            Reference magnitudes with shape ``(ntypes + 1,)`` in the units of
            the dataset spin. Every entry must be strictly positive, including
            the non-magnetic and padding rows, whose reference is unused but
            still divides the zero gate.

        Raises
        ------
        ValueError
            If the shape is wrong or any entry is not strictly positive.
        """
        with np.errstate(over="ignore", under="ignore"):
            reference = np.asarray(
                to_numpy_array(reference), dtype=PRECISION_DICT[self.precision]
            )
        if reference.shape != (self.ntypes + 1,):
            raise ValueError(
                "DPA4C spin reference must have shape "
                f"{(self.ntypes + 1,)}, got {reference.shape}"
            )
        if not np.all(np.isfinite(reference)) or np.any(reference <= 0.0):
            raise ValueError(
                "DPA4C spin reference must be finite and strictly positive, "
                f"got {reference.tolist()}"
            )
        # All tasks in a magnetic calibration group read the same buffer.
        xp = array_api_compat.array_namespace(self.spin_reference)
        self.spin_reference[...] = xp_asarray_nodetach(
            xp,
            reference,
            dtype=self.spin_reference.dtype,
            device=array_api_compat.device(self.spin_reference),
        )

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_spin_vector_weight, "adam"
        yield self.adam_spin_quadrupole_weight, "adam"
