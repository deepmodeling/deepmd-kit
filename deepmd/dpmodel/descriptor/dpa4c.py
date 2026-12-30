# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Compact and Compressible degree-wise DPA4 descriptor.

DPA4C is the compact and compressible degree-wise member of the DPA4 family, a
graph-native local descriptor for lightweight training and for distillation
from DPA4. It reuses the DPA4 radial basis, bias-free radial network, type
embedding, and C³ cutoff envelope, and replaces equivariant message passing
with center-local moment reductions.

Degree :math:`\ell` retains :math:`C_\ell` channels from a profile derived
entirely from the scalar width, for :math:`2\le L\le 4`. Exact degree Grams
preserve the quadratic channel information, and low-rank Cartesian bispectrum
probes couple every non-scalar degree triple allowed by the O(3) triangle and
parity rules.

With one message-passing block, evaluation is a single destination-local
scan: one payload carries both envelope masses and every degree-wise moment.
The descriptor then constructs no neighbor pairs, Wigner rotations, or
source-node features, and reduces the edge axis exactly once. Every further
block reads per-node features of the edge sources through an attention and
reduces the same edges once more.
"""

from __future__ import (
    annotations,
)

import dataclasses
import itertools
import math
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.config.bridging import (
    DEFAULT_SUPPORT,
    drop_retired_descriptor_options,
)
from deepmd.config.charge_state import (
    validate_charge_state,
)
from deepmd.dpmodel import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
)
from deepmd.dpmodel.array_api import (
    xp_asarray_nodetach,
)
from deepmd.dpmodel.binding import (
    layers,
    module_list,
    set_buffer,
)
from deepmd.dpmodel.common import (
    cast_precision,
    get_xp_precision,
    to_numpy_array,
)
from deepmd.dpmodel.neighbor.contact_clamp import (
    ContactClamp,
)
from deepmd.dpmodel.neighbor.cutoff import (
    resolve_block_cutoffs,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.update_sel import (
    UpdateSel,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

from . import (
    dpa4c_nn,
)
from .base_descriptor import (
    BaseDescriptor,
)
from .dpa4_nn import (
    embedding,
    radial,
)
from .dpa4_nn.mlp import (
    SwiGLUMLP,
    resolve_swiglu_hidden_width,
)
from .dpa4c_nn import (
    build_angular_basis,
    canonicalize_charge_spin,
    degree_offsets,
    derive_bispectrum_ranks,
    derive_degree_channels,
    derive_spin_channels,
    validate_degree_channels,
)
from .features import (
    GraphFeatures,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Sequence,
    )

    from deepmd.data.system import (
        DeepmdDataSystem,
    )
    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.utils.path import (
        DPPath,
    )


@BaseDescriptor.register("dpa4c")
class DescrptDPA4C(BaseDescriptor):
    r"""Construct the Compact and Compressible degree-wise DPA4 descriptor.

    Let :math:`\chi(r)` denote the fixed DPA4 C³ envelope and
    :math:`\phi_{ijc}` the ordered type-conditioned radial amplitude, which
    already carries one envelope factor. Degree zero is an additive reduction
    under one envelope, while every non-scalar degree carries a second
    envelope factor and its own matched normalizer:

    .. math::

       d^{(0)}_i=\sum_j\chi_{ij}^2,\qquad
       d^{(+)}_i=\sum_j\chi_{ij}^4,\qquad
       n^{(\bullet)}_i=\bigl(d^{(\bullet)}_i+\tfrac14\bigr)^{-1/2},\\
       X^{(0)}_{ic}=n^{(0)}_i\sum_j\phi_{ijc},\qquad
       X^{(\ell)}_{ic}
       =n^{(+)}_i\sum_j\chi_{ij}\phi^{(\ell)}_{ijc}
        B^{(\ell)}(\hat{\mathbf r}_{ij}).

    Degree :math:`\ell` reads the leading :math:`C_\ell` channels of the one
    shared radial map, so the tabulated edge width equals :math:`C_0`. The
    invariant readout then contracts these moments into exact channel Grams, a
    fixed O(3)-even Cartesian bispectrum over low-rank probes, and the
    projected quartic.

    Every block after the first passes one message from the edge sources.
    Block :math:`k` rescales every amplitude of the first block by the attention
    factor :math:`m^k_{ijc}\in(0,2)` of the edge source in block :math:`k-1`,
    which relaxes to one at the cutoff of block :math:`k`, reduces every
    degree again under the neighborhood normalizers of the first block, and
    adds the keys of the neighbors that the attention transports
    (:class:`~deepmd.dpmodel.descriptor.dpa4c_nn.BlockAttention`):

    .. math::

       X^{(\ell),k}_{ic}=n^{(+)}_i\sum_j\chi_{ij}m^{k}_{ijc}\phi_{ijc}
       B^{(\ell)}(\hat{\mathbf r}_{ij})+\Delta X^{(\ell),k}_{ic}.

    The readout acts on the moments of the last block.

    Two further output blocks close the descriptor. The divisors
    :math:`1/n^{(0)}` and :math:`1/n^{(+)}` are emitted alongside the
    invariants, because normalization is otherwise irreversible and the
    effective coordination they encode would reach neither the readout nor the
    fitting network. The center type embedding is concatenated last as an
    independent block.

    Parameters
    ----------
    rcut
        Cutoff radius in Å shared by every block, or one non-increasing cutoff
        per block. The first cutoff bounds the neighbor graph and the radial
        representation; the cutoff of every further block is where its factor
        relaxes to one.
    ntypes
        Number of atom types.
    channels
        Scalar degree-zero and edge-amplitude width. The standard profiles
        support 8, 16, 32, 64, and 128.
    lmax
        Maximum angular degree. Supported values are 2, 3, and 4.
    basis_type
        DPA4 radial basis type: ``"bessel"``, ``"gaussian"`` or their ``/fix``
        forms, which keep the basis parameters fixed during training.
    n_radial
        Number of DPA4 radial basis functions forming the fixed analytic
        radial input.
    radial_modes
        Number :math:`R` of shared radial mode profiles that every ordered
        atom-type pair mixes with its own coefficients. Zero leaves each pair
        with a rescaled copy of one shared radial function.
    n_blocks
        Number of message-passing blocks. The first block is the one-hop
        reduction; every further block passes one message from the edge
        sources.
    use_amp
        Whether the per-edge stage runs under bfloat16 automatic mixed
        precision on CUDA during training. This is an execution policy rather
        than model state: it is never serialized, the backend-neutral
        equations only record it, and the autocast region itself is a backend
        concern. Evaluation and inference follow ``DP_AMP_INFER`` instead.
    exclude_types
        Ordered atom-type pairs excluded from the descriptor.
    precision
        Floating-point precision of descriptor parameters.
    trainable
        Whether descriptor parameters are trainable.
    type_map
        Atom-type names.
    seed
        Random seed.
    use_spin
        Per-type flags marking which atom types carry a magnetic moment. When
        given, the descriptor conditions on a per-node spin vector and
        declares :meth:`supports_native_spin`. ``None`` reproduces the
        spin-free descriptor exactly.
    spin_mode
        ``orbit`` includes spin-orbit couplings. ``exchange`` preserves
        independent rotations of the moments and the lattice.
    add_chg_spin_ebd
        Whether to condition on the frame-level total charge and spin
        multiplicity. This is unrelated to ``use_spin``, which carries a
        per-atom magnetic moment.
    default_chg_spin
        Fallback ``[charge, multiplicity]`` used when a caller supplies no
        explicit condition. Compression bakes this value, so a deployed
        artifact requires it.
    spin
        Reserved for descriptor API compatibility; only ``None`` is supported.
        Native spin is configured through ``use_spin``.
    contact_clamp
        Fraction of each pair's data edge at and below which the separation the
        descriptor reads is frozen; ``None`` reads every separation unchanged.
        The bridging composition sets it beside its analytical potential (see
        :class:`~deepmd.dpmodel.neighbor.contact_clamp.ContactClamp`), and it needs
        a ``type_map`` of element symbols.
    contact_support
        Rank, counted from the smallest, of the distinct per-frame shortest
        separation of a pair that becomes its data edge (see
        :class:`~deepmd.dpmodel.neighbor.contact_clamp.ContactClamp`).
    density_floor
        Floor of the two neighborhood normalizers in units of the mean
        envelope mass of the training neighborhoods, or zero for the absolute
        default ``1/4``. :meth:`compute_input_stats` measures the mass and
        stores it with the model, so the normalizers read
        ``(d + density_floor * m_bar)``.
    degree_channels
        Optional widths for degrees zero through ``lmax``. An explicit profile
        determines both the scalar width and maximum degree.
    swiglu_width_multiple
        Alignment of the hidden widths of the radial and pair encoders.

    Raises
    ------
    TypeError
        If ``channels`` or ``lmax`` is not an integer.
    ValueError
        If a cutoff, ``n_blocks``, ``ntypes``, or ``n_radial`` is not
        positive, if ``rcut`` lists a cutoff count other than ``n_blocks``,
        if the cutoffs increase, if ``radial_modes`` is negative, if
        ``channels`` or ``lmax`` is outside its supported set, or if a contact
        clamp is asked for without a ``type_map``.
    NotImplementedError
        If ``spin`` is given.
    """

    _components = dpa4c_nn
    _embedding = embedding
    _radial = radial
    _mlp_cls = SwiGLUMLP
    _contact_clamp_cls = ContactClamp
    _pair_exclude_mask_cls = PairExcludeMask
    _update_sel_cls = UpdateSel
    _ENVELOPE_EXPONENT = 5
    # Absolute floor of the neighborhood normalizers, read by the default and
    # by a record written before ``density_floor`` existed.
    _DEGREE_NORM_FLOOR = 0.25
    _EPS = 1.0e-7
    _STAT_EPS = 1.0e-12
    # Frames drawn per sampled system for the calibration. The count trades
    # start-up time, linear in it, against the spread of a sample mean. On a
    # variable-size store the available frames follow the training batch-size
    # specification and ``data_stat_nbatch``, which for OMat24 leave the pool
    # far larger than this count.
    _STAT_FRAMES_PER_SAMPLE = 64
    _MODULES = (
        "charge_spin_embedding",
        "type_embedding",
        "radial_basis",
        "radial_embedding",
        "radial_mode_head",
        "pair_film",
        "readout",
    )
    _COMPRESSION_BUFFER_NAMES = (
        "data",
        "basis_table",
        "basis_matrix",
        "info",
        "pair_film",
        "pair_mixing",
        "spin_pair",
        "spin_type",
        "type_embedding",
        "readout_matrices",
        "coupling_meta",
        "coupling_entry",
        "coupling_value",
        "output_mean",
        "output_inv_std",
        "blocks",
    )
    # The low-rank radial table and its expansion, which a payload compressed
    # without that table does not carry; empty artifacts select the radial
    # table itself, so such a payload loads as the snapshot it was. A payload
    # of a single-block descriptor compressed before further blocks existed
    # carries no block records either, and an empty array denotes one block.
    _OPTIONAL_COMPRESSION_BUFFER_NAMES = ("basis_table", "basis_matrix", "blocks")

    def __init__(
        self,
        rcut: float | list[float],
        ntypes: int,
        channels: int = 32,
        lmax: int = 2,
        basis_type: str = "bessel",
        n_radial: int = 16,
        radial_modes: int = 0,
        use_amp: bool = False,
        exclude_types: list[tuple[int, int]] = [],
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        type_map: list[str] | None = None,
        seed: int | list[int] | None = None,
        use_spin: list[bool] | None = None,
        spin_mode: str = "orbit",
        add_chg_spin_ebd: bool = False,
        default_chg_spin: list[float] | None = None,
        spin: None = None,
        n_blocks: int = 1,
        contact_clamp: float | None = None,
        contact_support: int = DEFAULT_SUPPORT,
        density_floor: float = 0.0,
        degree_channels: list[int] | None = None,
        swiglu_width_multiple: int = 8,
    ) -> None:
        # === Step 1. Validate the public architecture contract ===
        if spin is not None:
            raise NotImplementedError(
                "DPA4C configures native spin through `use_spin`; the `spin` "
                "argument of the common descriptor ABI is not supported."
            )
        block_rcut = resolve_block_cutoffs(rcut, n_blocks)
        if any(inner > outer for outer, inner in itertools.pairwise(block_rcut)):
            raise ValueError(
                f"The block cutoffs in `rcut` must not increase, got {rcut}"
            )
        if ntypes <= 0:
            raise ValueError(f"`ntypes` must be positive, got {ntypes}")
        if n_radial <= 0:
            raise ValueError(f"`n_radial` must be positive, got {n_radial}")
        if (
            not isinstance(radial_modes, int)
            or isinstance(radial_modes, bool)
            or radial_modes < 0
        ):
            raise ValueError("`radial_modes` must be a non-negative integer.")
        if contact_clamp is not None and type_map is None:
            raise ValueError(
                "A contact clamp starts every pair at its covalent bond length, "
                "so it needs a `type_map` of element symbols."
            )
        if not 0.0 <= density_floor < math.inf:
            raise ValueError(
                f"`density_floor` must be non-negative and finite, got {density_floor}"
            )
        default_chg_spin = (
            None
            if default_chg_spin is None
            else validate_charge_state(default_chg_spin)
        )
        if type_map is not None and len(type_map) != ntypes:
            raise ValueError("`type_map` must contain one symbol per atom type.")
        # Validate explicit degree profile or derive the standard profile.
        self._custom_degree_channels = degree_channels is not None
        if degree_channels is not None:
            resolved_degree_channels = validate_degree_channels(degree_channels)
            channels = resolved_degree_channels[0]
            lmax = len(resolved_degree_channels) - 1
        else:
            resolved_degree_channels = derive_degree_channels(channels, lmax)
        bispectrum_ranks = derive_bispectrum_ranks(resolved_degree_channels)

        # === Step 2. Resolve the scalar configuration ===
        # The first cutoff bounds the neighbor graph and the radial
        # representation; every further block acts on a subset of its edges.
        self.block_rcut = block_rcut
        self.n_blocks = len(block_rcut)
        self.rcut = block_rcut[0]
        self.ntypes = int(ntypes)
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.degree_channels = resolved_degree_channels
        self.bispectrum_ranks = bispectrum_ranks
        self.basis_type = str(basis_type).lower()
        self.n_radial = int(n_radial)
        self.radial_modes = int(radial_modes)
        self.use_amp = bool(use_amp)
        self.precision = np.dtype(PRECISION_DICT[str(precision).lower()]).name
        self.trainable = bool(trainable)
        self.type_map = type_map
        self.seed = seed
        self.use_spin = None if use_spin is None else [bool(flag) for flag in use_spin]
        self.spin_mode = spin_mode
        if (
            not isinstance(swiglu_width_multiple, int)
            or isinstance(swiglu_width_multiple, bool)
            or swiglu_width_multiple <= 0
        ):
            raise ValueError(
                f"`swiglu_width_multiple` must be a positive integer, got {swiglu_width_multiple}"
            )
        if self.use_spin is not None and self._custom_degree_channels:
            raise NotImplementedError(
                "Native spin requires the standard DPA4C degree profile."
            )
        self.swiglu_width_multiple = int(swiglu_width_multiple)
        self.add_chg_spin_ebd = bool(add_chg_spin_ebd)
        self.default_chg_spin = default_chg_spin
        # The spin branch reads the leading channels of the shared radial map,
        # so its width is derived rather than exposed.
        self.spin_channels = (
            0 if self.use_spin is None else derive_spin_channels(self.degree_channels)
        )
        radial_hidden = resolve_swiglu_hidden_width(
            self.channels, multiple=self.swiglu_width_multiple
        )

        # === Step 3. Build the shared DPA4 edge representation ===
        # The radial basis is raw. One p=5 DPA4 envelope gates the complete
        # role-conditioned amplitude, preserving a single C³ cutoff factor.
        #
        # Child seeds are numbered contiguously in construction order, so each
        # trainable component owns one slot and no two components can collide.
        self.type_embedding = self._embedding.SeZMTypeEmbedding(
            ntypes=self.ntypes,
            embed_dim=self.channels,
            precision=self.precision,
            seed=child_seed(seed, 0),
            trainable=self.trainable,
            padding=True,
        )
        self.radial_basis = self._radial.RadialBasis(
            rcut=self.rcut,
            basis_type=self.basis_type,
            n_radial=self.n_radial,
            precision=self.precision,
            exponent=0,
            trainable=self.trainable,
        )
        self.radial_embedding = self._mlp_cls(
            [self.n_radial, radial_hidden, self.channels],
            precision=self.precision,
            trainable=self.trainable,
            seed=child_seed(seed, 1),
        )
        # The mode profiles branch off the shared radial hidden state, so the
        # residual costs one linear head rather than a second trunk.
        self.radial_mode_head = (
            layers(self).NativeLayer(
                radial_hidden,
                self.radial_modes,
                bias=False,
                precision=self.precision,
                trainable=self.trainable,
                seed=child_seed(seed, 2),
            )
            if self.radial_modes > 0
            else None
        )
        self.edge_envelope = self._radial.C3CutoffEnvelope(
            rcut=self.rcut,
            exponent=self._ENVELOPE_EXPONENT,
            precision=self.precision,
        )
        self.contact_clamp = (
            None
            if contact_clamp is None
            else self._contact_clamp_cls(
                self.type_map, inner=contact_clamp, support=contact_support
            )
        )
        if self.contact_clamp is not None:
            self.contact_clamp.check_cutoff(min(self.block_rcut))
        self.pair_film = self._components.OrderedPairFiLM(
            self.channels,
            radial_modes=self.radial_modes,
            spin_channels=self.spin_channels,
            swiglu_width_multiple=self.swiglu_width_multiple,
            precision=self.precision,
            trainable=self.trainable,
            seed=child_seed(seed, 3),
        )
        self.readout = self._components.InvariantReadout(
            self.channels,
            self.lmax,
            degree_channels=(
                self.degree_channels if self._custom_degree_channels else None
            ),
            precision=self.precision,
            trainable=self.trainable,
            seed=child_seed(seed, 4),
        )
        self.spin = (
            None
            if self.use_spin is None
            else self._components.SpinChannels(
                self.ntypes,
                self.degree_channels,
                self.use_spin,
                spin_mode=self.spin_mode,
                precision=self.precision,
                trainable=self.trainable,
                seed=child_seed(seed, 5),
            )
        )
        self.charge_spin_embedding = (
            self._components.ChargeStateEmbedding(
                self.channels,
                self.pair_film.pair_hidden_width,
                swiglu_width_multiple=self.swiglu_width_multiple,
                precision=self.precision,
                trainable=self.trainable,
                seed=child_seed(seed, 6),
            )
            if self.add_chg_spin_ebd
            else None
        )
        # Every further block owns its attention and the C³ envelope of its
        # cutoff. The encoders read the complete calibrated descriptor of the
        # previous block, spin invariants included.
        descriptor_dim = self.get_dim_out()
        attention_seed = child_seed(seed, 7)
        self.attentions = module_list(
            self,
            [
                self._components.BlockAttention(
                    self.degree_channels,
                    descriptor_dim,
                    precision=self.precision,
                    trainable=self.trainable,
                    seed=child_seed(attention_seed, block),
                )
                for block in range(1, self.n_blocks)
            ],
        )
        self.block_envelopes = module_list(
            self,
            [
                self._radial.C3CutoffEnvelope(
                    rcut=block_cutoff,
                    exponent=self._ENVELOPE_EXPONENT,
                    precision=self.precision,
                )
                for block_cutoff in self.block_rcut[1:]
            ],
        )

        # === Step 4. Lay out the flat moment payload ===
        # Degree zero owns the leading `channels` entries of the flat layout,
        # and every higher degree follows in its own harmonic-major block. The
        # spin families, when present, are appended after the geometric
        # degrees, leaving every geometric offset intact.
        self.degree_offsets = degree_offsets(self.degree_channels)

        # === Step 5. Initialize the output calibration state ===
        mean = np.zeros(
            self.get_dim_out(),
            dtype=PRECISION_DICT[self.precision],
        )
        set_buffer(self, "mean", mean)
        set_buffer(self, "stddev", np.ones_like(mean))
        self.compress = False
        # Mean envelope mass of the training neighborhoods, set by
        # ``compute_input_stats``; one neighbor until then. Only a descriptor
        # whose floor reads the mass carries the buffer, so a record of the
        # absolute default keeps the state it had before the floor existed.
        self.density_floor = float(density_floor)
        if self.density_floor > 0.0:
            set_buffer(
                self,
                "envelope_mass",
                np.ones(1, dtype=PRECISION_DICT[self.precision]),
            )
            # Number of atoms the measured mass averages; it weights the
            # masses of replicas merged by ``share_params``.
            self.envelope_count = 0.0
        self.exclude_types = [] if exclude_types is None else list(exclude_types)
        self.emask = self._pair_exclude_mask_cls(self.ntypes, self.exclude_types)

    def _degree_floor(self) -> Any:
        """Floor of the two neighborhood normalizers.

        With ``density_floor`` set, the floor is that multiple of the measured
        mean envelope mass; zero keeps the absolute default of the record. The
        mass stays a backend array so that a forward pass reads it without a
        host synchronization.
        """
        if self.density_floor == 0.0:
            return self._DEGREE_NORM_FLOOR
        return self.density_floor * self.envelope_mass[0]

    # === Descriptor evaluation ===

    def get_l1_channels(self) -> int:
        """Number of Cartesian vector channels on each output node."""
        return self.degree_channels[1] if self.lmax else 0

    def call_graph(
        self,
        graph: Any,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: dict | None = None,
        spin: Array | None = None,
        charge_spin: Array | None = None,
        return_l1: bool = False,
    ) -> GraphFeatures:
        """Evaluate DPA4C on a flat neighbor graph.

        Parameters
        ----------
        graph
            Neighbor graph containing ``edge_index`` with shape ``(2, E)``,
            ``edge_vec`` with shape ``(E, 3)`` in Å, and ``edge_mask`` with
            shape ``(E,)``.
        atype
            Flat node types with shape ``(N,)``. Padding nodes use type index
            ``ntypes`` and therefore gather the zero type-embedding row.
        type_embedding
            Optional precomputed DPA4 type table with shape
            ``(ntypes + 1, channels)``. If omitted, the descriptor
            evaluates its type-embedding module.
        comm_dict
            Border-exchange tensors of a domain-decomposed graph whose nodes
            are the owned atoms followed by ghost images. A single-block
            descriptor reads no source-node feature and ignores it; every
            further block refreshes the ghost rows of the source features
            from their owners through it.
        spin
            Per-node spin vectors with shape ``(N, 3)`` on the same flat node
            axis as ``atype``, including ghost and padding rows. Mandatory
            when the descriptor is configured with ``use_spin`` and ignored
            otherwise.
        charge_spin
            Frame-level total charge and spin multiplicity with shape
            ``(nf, 2)``, or a single pair broadcast over the frames. Read
            only when the descriptor is configured with ``add_chg_spin_ebd``,
            which then falls back to ``default_chg_spin`` if this is absent.
        return_l1
            Include the degree-one moments before the invariant readout.

        Returns
        -------
        GraphFeatures
            Invariant node features, optional site energies and requested
            Cartesian vectors. The fitting rotation matrix is absent.

        Raises
        ------
        ValueError
            If the descriptor is spin conditioned and ``spin`` is absent, or
            charge conditioned with neither ``charge_spin`` nor a default.
        """
        if type_embedding is None:
            type_embedding = self.type_embedding()
        xp = array_api_compat.array_namespace(graph.edge_vec)
        in_dtype = graph.edge_vec.dtype
        compute_dtype = get_xp_precision(xp, self.precision)
        if in_dtype != compute_dtype:
            graph = dataclasses.replace(
                graph,
                edge_vec=xp.astype(graph.edge_vec, compute_dtype),
            )
        descriptor, _, site_energy, moments = self._evaluate_graph(
            graph,
            atype,
            type_embedding,
            spin,
            self.require_charge_spin(
                charge_spin, graph.n_node.shape[0], graph.edge_vec
            ),
            comm_dict=comm_dict,
        )
        vectors = None
        if return_l1:
            if not self.get_l1_channels():
                raise ValueError("The final moments have no degree-one channels")
            block = moments[:, self.degree_offsets[1] : self.degree_offsets[2]]
            vectors = xp.reshape(block, (moments.shape[0], 3, self.get_l1_channels()))
        if descriptor.dtype != in_dtype:
            descriptor = xp.astype(descriptor, in_dtype)
        if site_energy is not None and site_energy.dtype != in_dtype:
            site_energy = xp.astype(site_energy, in_dtype)
        return GraphFeatures(descriptor, site_energy=site_energy, l1=vectors)

    def require_spin(self, spin: Array | None) -> Array:
        """Return the per-node moment a spin-conditioned descriptor must receive.

        A missing moment is an error rather than a vanishing one. Substituting
        zeros would report an identically zero magnetic force, which in
        molecular dynamics is indistinguishable from frozen moments under a
        plausible energy. A corpus that is only partially labelled is admitted
        through ``model.spin.allow_missing_label``, which relaxes the ``spin``
        data requirement to optional with a zero default, so the data pipeline
        supplies an explicit zero moment and this contract still holds.

        Parameters
        ----------
        spin
            Per-node spin vectors with shape ``(N, 3)``, or ``None``.

        Returns
        -------
        Array
            The same moments, unchanged.

        Raises
        ------
        ValueError
            If ``spin`` is ``None``.
        """
        if spin is None:
            raise ValueError(
                "A spin-conditioned DPA4C requires a per-node magnetic "
                "moment. Set `model.spin.allow_missing_label` to admit "
                "systems that carry no spin label; the data pipeline then "
                "supplies an explicit zero moment."
            )
        return spin

    def require_charge_spin(
        self,
        charge_spin: Array | None,
        nf: int,
        ref: Array,
    ) -> Array | None:
        """Resolve the frame condition a charge-conditioned descriptor needs.

        Parameters
        ----------
        charge_spin
            Frame conditions supplied by the caller, or ``None``. A compressed
            snapshot always uses the state folded into its type and pair tables.
        nf
            Number of frames on the flat node axis.
        ref
            Reference array supplying the compute namespace, dtype and device.

        Returns
        -------
        Array or None
            Frame conditions with shape ``(nf, 2)``, or ``None`` for a
            descriptor without charge conditioning.
        """
        if not self.add_chg_spin_ebd:
            return None
        return canonicalize_charge_spin(
            None if self.compress else charge_spin,
            self.default_chg_spin,
            nf=nf,
            ref=ref,
        )

    @cast_precision
    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[Array, None, None, None, Array]:
        """Evaluate a complete neighborhood padded to a common width.

        Model evaluation passes a graph directly to :meth:`call_graph`.

        Parameters
        ----------
        coord_ext
            Extended coordinates with shape ``(F, N_all, 3)`` or
            ``(F, 3 * N_all)`` in Å.
        atype_ext
            Extended atom types with shape ``(F, N_all)``.
        nlist
            Neighbor list with shape ``(F, N_local, N_slot)``. Negative
            indices denote padding.
        mapping
            Extended-to-local owner mapping with shape ``(F, N_all)``. ``None``
            denotes the identity mapping.
        fparam
            Frame parameters accepted by the common descriptor ABI; unused.
        comm_dict
            Communication metadata; unsupported by this dense adapter.
            Cross-rank exchange requires the graph lower.
        charge_spin
            Frame-level total charge and spin multiplicity with shape
            ``(F, 2)``. Read only when the descriptor is configured with
            ``add_chg_spin_ebd``.

        Returns
        -------
        descriptor
            Invariant features with shape
            ``(F, N_local, get_dim_out())``.
        rot_mat
            ``None``.
        g2
            ``None``.
        h2
            ``None``.
        envelope
            Per-slot C³ envelope with shape
            ``(F, N_local, N_slot, 1)``.
        """
        from deepmd.dpmodel.neighbor.graph import (
            graph_from_dense_quartet,
        )

        del fparam
        if comm_dict is not None:
            raise NotImplementedError(
                "DPA4C cross-rank communication requires the graph lower; "
                "the dense adapter does not support comm_dict."
            )
        xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
        nf, nloc, nnei = nlist.shape

        # === Step 1. Convert the dense quartet without compacting its edge axis ===
        graph, atype_local = graph_from_dense_quartet(
            coord_ext,
            atype_ext,
            nlist,
            mapping,
        )

        # === Step 2. Evaluate the same graph-native equations ===
        descriptor, envelope, _, _ = self._evaluate_graph(
            graph,
            atype_local,
            self.type_embedding(),
            None,
            self.require_charge_spin(charge_spin, nf, graph.edge_vec),
        )

        # === Step 3. Restore the common dense descriptor ABI ===
        descriptor = xp.reshape(
            descriptor,
            (nf, nloc, descriptor.shape[-1]),
        )
        envelope = xp.reshape(envelope, (nf, nloc, nnei, 1))
        return descriptor, None, None, None, envelope

    def _evaluate_graph(
        self,
        graph: Any,
        atype: Array,
        type_embedding: Array,
        spin: Array | None = None,
        charge_spin: Array | None = None,
        comm_dict: dict | None = None,
    ) -> tuple[Array, Array, Array | None, Array]:
        """Evaluate the graph-native descriptor equations.

        The pipeline is edge amplitudes, one destination reduction into
        degree-wise moments, one further reduction per further
        message-passing block, and the fixed invariant readout.

        Parameters
        ----------
        graph
            Neighbor graph in descriptor compute precision.
        atype
            Flat node types with shape ``(N,)``.
        type_embedding
            Complete type table with shape ``(ntypes + 1, channels)``.
        spin
            Per-node spin vectors with shape ``(N, 3)``, mandatory for a
            spin-conditioned descriptor and ignored otherwise.
        charge_spin
            Canonical frame conditions with shape ``(nf, 2)``, mandatory for
            a charge-conditioned descriptor and ignored otherwise.
        comm_dict
            Border-exchange tensors of a domain-decomposed graph, or ``None``.
            Without communication, every source node must carry its complete
            neighborhood. ``n_local`` specifies energy ownership, not whether
            a node has a complete neighborhood.

        Returns
        -------
        descriptor
            Invariant node features with shape ``(N, get_dim_out())``.
        envelope
            Masked per-edge C³ envelope with shape ``(E, 1)``.
        site_energy
            Optional additive energy per node.
        moments
            Final degree-wise moments before the invariant readout.

        Raises
        ------
        ValueError
            If the descriptor is spin conditioned and ``spin`` is absent.
        """
        from deepmd.dpmodel.neighbor.graph import (
            frame_id_from_n_node,
        )

        xp = array_api_compat.array_namespace(graph.edge_vec)

        # === Step 1. Place the precomputed type table in the graph namespace ===
        # A NumPy-defined descriptor can receive a graph in another namespace.
        # A table already in the graph namespace requires no conversion.
        type_namespace = array_api_compat.array_namespace(type_embedding)
        if type_namespace is not xp:
            type_embedding = xp.asarray(
                type_embedding,
                dtype=graph.edge_vec.dtype,
                device=array_api_compat.device(graph.edge_vec),
            )
        dst = graph.edge_index[1]
        n_total = atype.shape[0]

        # === Step 2. Embed the frame condition ===
        # The two emitted vectors reach the two places the type embedding
        # enters: the centre type tail and the ordered pair encoder. Both
        # frames and edges address them through the node-to-frame map, an
        # edge inheriting the frame of the centre it reduces onto.
        type_shift, pair_hidden_bias, edge_hidden_bias = None, None, None
        if self.charge_spin_embedding is not None:
            type_shift, pair_hidden_bias = self.charge_spin_embedding(charge_spin)
            frame_index = frame_id_from_n_node(graph.n_node, n_total)
            edge_hidden_bias = self.gather_rows(
                pair_hidden_bias,
                self.gather_rows(frame_index, dst, xp),
                xp,
            )
            type_shift = self.gather_rows(type_shift, frame_index, xp)

        center_type_embedding = self.build_center_type_features(
            type_embedding,
            atype,
            type_shift,
        )
        pair_latent = self.pair_film.pair_latent(type_embedding)

        # === Step 3. Condition the per-node spin ===
        # The mask and the reference magnitude are applied once, so every
        # downstream spin route inherits them and the magnetic force of a
        # non-magnetic type vanishes identically rather than numerically.
        conditioned_spin = (
            None
            if self.spin is None
            else self.spin.conditioned_spin(self.require_spin(spin), atype)
        )

        # === Step 4. Build the masked edge amplitudes and harmonics ===
        amplitude, basis, envelope, spin_payload = self.build_edge_features(
            graph,
            atype,
            pair_latent,
            edge_hidden_bias,
            conditioned_spin,
        )

        # === Step 5. Reduce the degree-wise moments ===
        moments, divisors = self.aggregate_moments(
            amplitude,
            basis,
            envelope,
            spin_payload,
            None
            if conditioned_spin is None
            else self.spin.onsite_payload(conditioned_spin, atype),
            dst,
            n_total,
        )

        # === Step 6. Run the further message-passing blocks ===
        if self.attentions:
            moments = self.run_further_blocks(
                graph,
                atype,
                moments,
                center_type_embedding,
                divisors,
                amplitude,
                basis,
                envelope,
                comm_dict,
                charge_spin=charge_spin,
            )

        # === Step 7. Build calibrated invariant features & optional site energy ===
        descriptor, elec_energy = self.build_invariant_descriptor(
            moments,
            center_type_embedding,
            divisors,
            graph=graph,
            atype=atype,
            edge_envelope=envelope,
            charge_spin=charge_spin,
            return_elec_energy=True,
        )
        return descriptor, envelope[:, None], elec_energy, moments

    def run_further_blocks(
        self,
        graph: Any,
        atype: Array,
        moments: Array,
        center_type_embedding: Array,
        divisors: Array,
        amplitude: Array,
        basis: Array,
        envelope: Array,
        comm_dict: dict | None,
        *,
        charge_spin: Array | None = None,
    ) -> Array:
        """Run every block after the first and return the final moments.

        Each block rescales the amplitudes of the first one by the attention
        of the edge source in the previous block, reduces every degree again
        under the envelope masses and normalizers of the first one, and adds
        the transported keys of the neighbors. The envelope of every block
        reads the separation of the first one, through the contact clamp of a
        bridged descriptor. The ghost rows of a domain-decomposed graph
        receive no edges, so their source features are refreshed from the
        owners.

        Parameters
        ----------
        graph
            Neighbor graph in descriptor compute precision.
        atype
            Flat node types with shape ``(N,)``.
        moments
            Moments of the first block with shape ``(N, S')``.
        center_type_embedding
            Center type features with shape ``(N, channels)``.
        divisors
            Neighborhood divisors of the first block with shape ``(N, 2)``.
        amplitude
            Enveloped first-block edge amplitudes with shape ``(E, channels)``.
        basis
            Masked Cartesian harmonics with shape ``(E, (lmax + 1) ** 2)``.
        envelope
            Masked C³ envelope of the first block with shape ``(E,)``.
        comm_dict
            Border-exchange tensors of a domain-decomposed graph, or ``None``.
        charge_spin
            Optional charge and spin multiplicity for each frame.

        Returns
        -------
        Array
            Moments of the last block with the shape of ``moments``.
        """
        xp = array_api_compat.array_namespace(graph.edge_vec)
        src, dst = graph.edge_index[0], graph.edge_index[1]
        distance = xp.sqrt(
            xp.sum(graph.edge_vec * graph.edge_vec, axis=-1) + self._EPS * self._EPS
        )
        if self.contact_clamp is not None:
            distance = self.contact_clamp(
                distance,
                self.gather_rows(atype, dst, xp),
                self.gather_rows(atype, src, xp),
            )
        for attention, block_envelope in zip(
            self.attentions, self.block_envelopes, strict=True
        ):
            invariants = self.build_invariant_descriptor(
                moments,
                center_type_embedding,
                divisors,
                graph=graph,
                atype=atype,
                edge_envelope=envelope,
                charge_spin=charge_spin,
                return_elec_energy=False,
            )
            sources = attention.source_features(moments, invariants)
            if comm_dict is not None:
                sources = self.exchange_ghost_rows(sources, comm_dict)
            block_env_val = block_envelope(distance)
            block_amplitude, transport = attention(
                sources,
                attention.center_features(invariants),
                amplitude,
                basis,
                envelope,
                block_env_val,
                src,
                dst,
            )
            moments = self.reduce_moments(
                block_amplitude,
                basis,
                envelope,
                dst,
                divisors,
                moments,
                transport,
            )
        return moments

    def build_center_type_features(
        self,
        type_embedding: Array,
        atype: Array,
        type_shift: Array | None,
    ) -> Array:
        """Gather the centre type embedding and add the frame condition.

        The padding type keeps its zero row. Its output row is discarded, but
        compressed inference conditions the real rows of a frozen type table
        and leaves the padding row untouched, so shifting it here would break
        the parity between the two paths.

        Parameters
        ----------
        type_embedding
            Complete type table with shape ``(ntypes + 1, channels)``.
        atype
            Flat node types with shape ``(N,)``.
        type_shift
            Per-node condition shift with shape ``(N, channels)``, or one
            shared row when folding a condition into the type table.
            A descriptor without charge conditioning uses ``None``.

        Returns
        -------
        Array
            Centre type features with shape ``(N, channels)``.
        """
        xp = array_api_compat.array_namespace(type_embedding)
        features = self.gather_rows(type_embedding, atype, xp)
        if type_shift is None:
            return features
        real_type = xp.astype(atype < self.ntypes, features.dtype)
        return features + type_shift * real_type[:, None]

    def build_pair_conditioning(
        self,
        pair_latent: tuple[Array, Array],
        pair_index: Array,
        edge_hidden_bias: Array | None,
    ) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
        """Evaluate the ordered pair conditioning of every edge.

        The heads are applied on the coarsest axis over which their argument
        is constant. Without a frame condition that axis is the ordered type
        pair, so the finite cache of :math:`(T+1)^2` rows is built once and
        gathered. With one, the argument additionally depends on the frame,
        and the product axis is larger than the edge count for the molecular
        systems a charge state describes, so the heads move to the edge axis.
        Both routes evaluate the same function.

        Parameters
        ----------
        pair_latent
            Condition-independent ordered-pair state from
            :meth:`~deepmd.dpmodel.descriptor.dpa4c_nn.pair_film.OrderedPairFiLM.pair_latent`.
        pair_index
            Ordered type-pair index of each edge with shape ``(E,)``.
        edge_hidden_bias
            Per-edge condition bias with shape ``(E, pair_hidden_width)``, or
            ``None`` for a descriptor without charge conditioning.

        Returns
        -------
        tuple
            Radial scale and shift with shape ``(E, channels)``, the
            mode-mixing matrices with shape ``(E, channels, radial_modes)``,
            and the ordered spin scale and shift with shape
            ``(E, spin_channels)``. The trailing three are ``None`` when
            their mechanism is disabled.
        """
        pre_activation, base_shift = pair_latent
        if edge_hidden_bias is None:
            return tuple(
                None if table is None else self.gather_rows(table, pair_index)
                for table in self.pair_film.heads(pre_activation, base_shift)
            )
        return self.pair_film.heads(
            self.gather_rows(pre_activation, pair_index) + edge_hidden_bias,
            self.gather_rows(base_shift, pair_index),
        )

    def build_edge_features(
        self,
        graph: Any,
        atype: Array,
        pair_latent: tuple[Array, Array],
        edge_hidden_bias: Array | None = None,
        conditioned_spin: Array | None = None,
    ) -> tuple[Array, Array, Array, Array | None]:
        r"""Build the enveloped edge amplitudes, harmonics, and spin payload.

        The ordered type pair :math:`(a,b)` rescales the one shared radial
        function :math:`g` and mixes the :math:`R` shared mode profiles
        :math:`q_\mu` with its own coefficients:

        .. math::

           \phi_{ijc}
           =\chi_{ij}\Bigl(
             \gamma_{ab,c}g_c(\rho_{ij})+\beta_{ab,c}
             +\sum_\mu U_{ab,c\mu}q_\mu(\rho_{ij})
            \Bigr).

        The spin payload reuses the radial map and the ordered pair index of
        this same stage, so the whole per-edge computation reads the radial
        table exactly once.

        Parameters
        ----------
        graph
            Neighbor graph in descriptor compute precision.
        atype
            Flat node types with shape ``(N,)``.
        pair_latent
            Condition-independent ordered-pair state from
            :meth:`~deepmd.dpmodel.descriptor.dpa4c_nn.pair_film.OrderedPairFiLM.pair_latent`.
        edge_hidden_bias
            Per-edge frame-condition bias with shape
            ``(E, pair_hidden_width)``, or ``None`` for a descriptor without
            charge conditioning.
        conditioned_spin
            Conditioned per-node spin with shape ``(N, 3)``, or
            ``None`` for a spin-free descriptor.

        Returns
        -------
        amplitude
            Masked edge amplitudes with shape ``(E, channels)``.
        basis
            Masked Cartesian harmonics with shape ``(E, (lmax + 1) ** 2)``.
        envelope
            Masked C³ envelope with shape ``(E,)``.
        spin_payload
            Masked per-edge spin payload with shape
            ``(E, spin.edge_width)``, or ``None`` for a spin-free descriptor.
        """
        from deepmd.dpmodel.neighbor.graph import (
            apply_pair_exclusion,
        )

        # === Step 1. Merge graph and descriptor-level exclusion masks ===
        graph = apply_pair_exclusion(graph, atype, self.emask)
        xp = array_api_compat.array_namespace(graph.edge_vec)
        src, dst = graph.edge_index[0], graph.edge_index[1]
        center_type = self.gather_rows(atype, dst, xp)
        neighbor_type = self.gather_rows(atype, src, xp)

        # === Step 2. Build regularized distances and directions ===
        # sqrt(r^2 + eps^2) keeps the direction finite for coincident or guard
        # edges. Valid physical edges are unaffected above the 1e-7 Å scale.
        distance_squared = xp.sum(
            graph.edge_vec * graph.edge_vec,
            axis=-1,
            keepdims=True,
        )
        distance = xp.sqrt(distance_squared + self._EPS * self._EPS)
        direction = graph.edge_vec / distance
        real_type = (center_type < self.ntypes) & (neighbor_type < self.ntypes)
        edge_mask = graph.edge_mask & real_type
        mask = xp.astype(edge_mask[:, None], graph.edge_vec.dtype)

        # === Step 3. Evaluate the shared DPA4 radial representation ===
        # DPA4C requests the raw radial basis. One explicit C³ envelope gates
        # the combined radial and type feature, so the scalar edge amplitude
        # contains exactly one cutoff factor and vanishes smoothly at rcut.
        # A bridged model reads every separation through the contact clamp,
        # which freezes it below the data edge of the pair (set by the contact
        # record of the training frames, see `ContactClamp`) and
        # is the identity at and above it; the direction keeps the true
        # geometry. The envelope of every further
        # block reads the same separation (see `run_further_blocks`), so every
        # read of a closing pair's separation is frozen alike: below the clamp
        # the learned energy no longer depends on that separation, and the
        # analytical potential alone carries the repulsion.
        if self.contact_clamp is not None:
            distance = self.contact_clamp(distance, center_type, neighbor_type)
        envelope = self.evaluate_cutoff_envelope(distance)
        envelope = envelope * mask
        radial_basis = self.radial_basis(distance)
        radial_hidden = self.radial_embedding.call_hidden(radial_basis)
        radial = self.radial_embedding.call_output(radial_hidden)
        pair_index = center_type * (self.ntypes + 1) + neighbor_type
        scale, shift, mixing, spin_scale, spin_shift = self.build_pair_conditioning(
            pair_latent,
            pair_index,
            edge_hidden_bias,
        )
        amplitude = radial * scale + shift

        # === Step 4. Add the pair-conditioned radial mode residual ===
        # Each ordered pair selects its own combination of the R shared mode
        # profiles. The contraction is written as a broadcast product reduced
        # over the mode axis rather than as a batched matrix-vector product:
        # one GEMV per edge leaves the tiny C-by-R operands far short of
        # memory bandwidth, whereas the reduction is a plain streaming pass.
        # Expanding the ordered table per edge dominates the cost either way.
        if mixing is not None:
            modes = self.radial_mode_head(radial_hidden)  # (E, R)
            amplitude = amplitude + xp.sum(mixing * modes[:, None, :], axis=-1)

        # === Step 5. Build the spin payload on the same radial evaluation ===
        # The bond-projected family reads the same regularized direction as the
        # harmonics, so the spin branch contributes an angular term to the
        # coordinate gradient alongside the radial one.
        spin_payload = (
            None
            if conditioned_spin is None
            else self.spin.edge_payload(
                conditioned_spin,
                atype,
                src,
                direction,
                radial,
                envelope[:, 0],
                spin_scale,
                spin_shift,
            )
        )

        # === Step 6. Gate the amplitude and build the masked harmonics ===
        return (
            amplitude * envelope,
            self.build_angular_basis(direction) * mask,
            envelope[:, 0],
            spin_payload,
        )

    def aggregate_moments(
        self,
        amplitude: Array,
        basis: Array,
        envelope: Array,
        spin_payload: Array | None,
        spin_onsite: Array | None,
        dst: Array,
        n_total: int,
    ) -> tuple[Array, Array]:
        r"""Aggregate every degree-wise moment in one segment reduction.

        Degree zero is additive under the single envelope already carried by
        the amplitude, whereas every non-scalar degree carries a second
        envelope factor and its own matched normalizer:

        .. math::

           d^{(0)}_i=\sum_j\chi_{ij}^2,\qquad
           d^{(+)}_i=\sum_j\chi_{ij}^4,\qquad
           n^{(\bullet)}_i=\bigl(d^{(\bullet)}_i+\tfrac14\bigr)^{-1/2},\\
           X^{(0)}_{ic}=n^{(0)}_i\sum_j\phi_{ijc},\qquad
           X^{(\ell)}_{icm}
           =n^{(+)}_i\sum_j\chi_{ij}\phi_{ijc}B^{(\ell)}_m(\hat u_{ij}).

        Both envelope masses and both moment blocks share one payload, so the
        descriptor reduces the edge axis exactly once.

        Parameters
        ----------
        amplitude
            Masked edge amplitudes with shape ``(E, channels)``.
        basis
            Masked Cartesian harmonics with shape ``(E, (lmax + 1) ** 2)``.
        envelope
            Masked C³ envelope with shape ``(E,)``.
        spin_payload
            Masked per-edge spin payload with shape ``(E, spin.edge_width)``,
            or ``None``. It carries the same squared envelope as every
            non-scalar geometric moment and therefore shares the normalizer
            :math:`n^{(+)}`.
        spin_onsite
            Node-local on-site spin payload with shape
            ``(N, spin.node_width)``, or ``None``. It is appended after the
            division so that the invariants it enters carry exactly one
            neighborhood normalizer, contributed by its neighbour partner.
        dst
            Destination node indices with shape ``(E,)``.
        n_total
            Number of output nodes ``N``.

        Returns
        -------
        moments
            Flat normalized moments with shape ``(N, S)``, where
            ``S = sum((2 * l + 1) * degree_channels[l])`` plus the spin
            moment width when the descriptor is spin conditioned.
        divisors
            The two divisors :math:`1/n^{(0)}` and :math:`1/n^{(+)}` with shape
            ``(N, 2)``. They are retained because normalization is otherwise
            irreversible: the readout sees only scaled moments and can neither
            recover the unnormalized ones nor read the effective coordination
            they encode.
        """
        from deepmd.dpmodel.neighbor.graph import (
            segment_sum,
        )

        xp = array_api_compat.array_namespace(amplitude)

        # Payload layout: [chi^2, chi^4, degree zero (C_0), degrees one and
        # above (S - C_0)]. Degree zero is the whole edge amplitude under its
        # single envelope; every higher degree carries a second envelope.
        envelope_squared = envelope * envelope
        parts = [
            envelope_squared[:, None],
            (envelope_squared * envelope_squared)[:, None],
            amplitude,
            self.build_angular_payload(amplitude, basis, envelope),
        ]
        if spin_payload is not None:
            parts.append(spin_payload)
        reduced = segment_sum(xp.concat(parts, axis=1), dst, n_total)

        scalar_end = 2 + self.channels
        floor = xp.asarray(self._degree_floor(), dtype=amplitude.dtype)
        divisors = xp.sqrt(reduced[:, :2] + floor)
        normalized = [
            reduced[:, 2:scalar_end] / divisors[:, :1],
            reduced[:, scalar_end:] / divisors[:, 1:],
        ]
        if spin_onsite is not None:
            normalized.append(spin_onsite)
        return xp.concat(normalized, axis=1), divisors

    def reduce_moments(
        self,
        amplitude: Array,
        basis: Array,
        envelope: Array,
        dst: Array,
        divisors: Array,
        moments: Array,
        transport: Array,
    ) -> Array:
        """Reduce the geometric moments of a further block.

        The block rescales the amplitudes but keeps the envelope masses of the
        first reduction, so it reuses their divisors, and the moments equal
        those of :meth:`aggregate_moments` when every factor is one and the
        transport vanishes. The spin moments, when present, are not rescaled
        and keep the values of the previous block.

        Parameters
        ----------
        amplitude
            Rescaled edge amplitudes with shape ``(E, channels)``.
        basis
            Masked Cartesian harmonics with shape ``(E, (lmax + 1) ** 2)``.
        envelope
            Masked C³ envelope with shape ``(E,)``.
        dst
            Destination node indices with shape ``(E,)``.
        divisors
            Neighborhood divisors of :meth:`aggregate_moments` with shape
            ``(N, 2)``.
        moments
            Moments of the previous block with shape ``(N, S')``, whose
            columns past the geometric degrees are carried over.
        transport
            Transported non-scalar moments added after normalization, with
            shape ``(N, S - channels)``.

        Returns
        -------
        Array
            Moments with the shape of ``moments``.
        """
        from deepmd.dpmodel.neighbor.graph import (
            segment_sum,
        )

        xp = array_api_compat.array_namespace(amplitude)
        payload = xp.concat(
            [amplitude, self.build_angular_payload(amplitude, basis, envelope)],
            axis=1,
        )
        reduced = segment_sum(payload, dst, divisors.shape[0])
        directional = reduced[:, self.channels :] / divisors[:, 1:] + transport
        return xp.concat(
            [
                reduced[:, : self.channels] / divisors[:, :1],
                directional,
                moments[:, self.degree_offsets[-1] :],
            ],
            axis=1,
        )

    def build_angular_payload(
        self,
        amplitude: Array,
        basis: Array,
        envelope: Array,
    ) -> Array:
        """Build the enveloped edge payload of every non-scalar degree.

        Degree l is the outer product of its 2l + 1 harmonics with the leading
        C_l channels of the amplitude, laid out harmonic-major and carrying a
        second envelope factor. The products are formed by broadcasting, so
        their backward reduces over the broadcast axes.

        Parameters
        ----------
        amplitude
            Masked edge amplitudes with shape ``(E, channels)``.
        basis
            Masked Cartesian harmonics with shape ``(E, (lmax + 1) ** 2)``.
        envelope
            Masked C³ envelope with shape ``(E,)``.

        Returns
        -------
        Array
            Payload with shape ``(E, S - channels)``.
        """
        xp = array_api_compat.array_namespace(amplitude)
        n_edge = amplitude.shape[0]
        angular = [
            xp.reshape(
                basis[:, degree * degree : (degree + 1) * (degree + 1), None]
                * amplitude[:, None, :width],
                (n_edge, (2 * degree + 1) * width),
            )
            for degree, width in enumerate(self.degree_channels)
            if degree > 0
        ]
        return xp.concat(angular, axis=1) * envelope[:, None]

    def build_invariant_descriptor(
        self,
        moments: Array,
        center_type_embedding: Array,
        divisors: Array,
        *,
        graph: Any = None,
        atype: Array | None = None,
        edge_envelope: Array | None = None,
        charge_spin: Array | None = None,
        return_elec_energy: bool = False,
    ) -> Array | tuple[Array, Array | None]:
        """Build and calibrate the geometric and center-type output blocks.

        The calibration is the fixed diagonal preconditioner established by
        :meth:`compute_input_stats`, not a running normalization.

        Parameters
        ----------
        moments
            Flat degree-wise moments with shape ``(N, S)``.
        center_type_embedding
            Center type embeddings with shape ``(N, channels)``.
        divisors
            The two moment divisors with shape ``(N, 2)``. They close the
            geometric block, so the calibration treats them like any other
            invariant and the center-type tail keeps its trailing position.
        graph, atype, edge_envelope, charge_spin
            Optional graph and frame inputs for a conditioned readout.
        return_elec_energy
            Also return the optional site energy. The invariant readout
            supplies no additive energy.

        Returns
        -------
        Array or tuple
            Descriptor with shape ``(N, get_dim_out())``, optionally paired
            with the site energy or ``None``.
        """
        xp = array_api_compat.array_namespace(moments)
        device = array_api_compat.device(moments)
        blocks = [self.readout(moments)]
        if self.spin is not None:
            geometric_width = self.degree_offsets[-1]
            blocks.append(
                self.spin(
                    moments[:, geometric_width:],
                    xp.reshape(
                        moments[:, self.degree_offsets[2] : self.degree_offsets[3]],
                        (moments.shape[0], 5, self.degree_channels[2]),
                    ),
                )
            )
        # The two divisors close the geometric block, so the spin invariants
        # precede them and the center-type tail keeps its trailing position.
        blocks.extend([divisors, center_type_embedding])
        descriptor = xp.concat(blocks, axis=-1)
        mean = xp_asarray_nodetach(xp, self.mean, device=device)
        stddev = xp_asarray_nodetach(xp, self.stddev, device=device)
        calibrated = (descriptor - mean[None, :]) / stddev[None, :]
        if self.spin is None:
            return (calibrated, None) if return_elec_energy else calibrated
        # === Spin branch gate ===
        # Applied to the CALIBRATED block, so a closed gate feeds the fitting
        # network exactly zero whatever calibration was measured, and the
        # compressed path reproduces it by scaling the inverse deviation of
        # these columns alone -- an affine map that stays exact at zero.
        gate = xp.astype(
            xp_asarray_nodetach(xp, self.spin.spin_gate[...], device=device),
            calibrated.dtype,
        )
        start = self._geo_total_dim
        stop = start + self.spin.get_dim_out()
        out_desc = xp.concat(
            [
                calibrated[:, :start],
                calibrated[:, start:stop] * gate,
                calibrated[:, stop:],
            ],
            axis=-1,
        )
        return (out_desc, None) if return_elec_energy else out_desc

    # === Backend primitives ===
    # A backend wrapper overrides these to reach native kernels; the equations
    # above stay array-API neutral.

    def exchange_ghost_rows(self, values: Array, comm_dict: dict) -> Array:
        """Refresh the ghost rows of a node feature from their owner ranks.

        Parameters
        ----------
        values
            Node features with shape ``(N, W)``, the owned rows leading.
        comm_dict
            Border-exchange tensors of the domain decomposition.

        Returns
        -------
        Array
            ``values`` with every ghost row replaced by its owner's row.

        Raises
        ------
        NotImplementedError
            Always in the backend-neutral reference, which runs on one
            process.
        """
        raise NotImplementedError(
            "Multi-rank DPA4C message passing (comm_dict) is not supported in "
            "the dpmodel backend."
        )

    def gather_rows(
        self,
        values: Array,
        index: Array,
        xp: Any | None = None,
    ) -> Array:
        """Gather rows along the leading axis.

        Parameters
        ----------
        values
            Source array with shape ``(N, ...)``.
        index
            Row indices with arbitrary shape.
        xp
            Optional array namespace for ``values``.

        Returns
        -------
        Array
            Gathered values with shape ``index.shape + values.shape[1:]``.
        """
        if xp is None:
            xp = array_api_compat.array_namespace(values)
        return xp.take(values, index, axis=0)

    def evaluate_cutoff_envelope(self, distance: Array) -> Array:
        """Evaluate the fixed C³ cutoff envelope.

        Parameters
        ----------
        distance
            Regularized edge distances with shape ``(E, 1)`` in Å.

        Returns
        -------
        Array
            Envelope values with shape ``(E, 1)``.
        """
        return self.edge_envelope(distance)

    def build_angular_basis(self, direction: Array) -> Array:
        """Build real Cartesian harmonics through ``lmax``.

        Parameters
        ----------
        direction
            Regularized edge directions with shape ``(E, 3)``.

        Returns
        -------
        Array
            Packed harmonics with shape ``(E, (lmax + 1) ** 2)``.
        """
        return build_angular_basis(direction, self.lmax)

    # === Parameter sharing and statistics ===

    def share_params(
        self,
        base_class: Any,
        shared_level: int,
        model_prob: float = 1.0,
        resume: bool = False,
    ) -> None:
        """Share all descriptor parameters for multitask training.

        Parameters
        ----------
        base_class
            DPA4C descriptor that owns the shared parameters.
        shared_level
            Sharing level. DPA4C supports only level ``0``, which shares the
            complete descriptor.
        model_prob
            Model sampling probability accepted by the common multitask ABI.
            It weights the envelope mass this replica measured when the masses
            of the replicas are merged.
        resume
            Whether sharing occurs during checkpoint restoration, in which
            case the masses are already merged and are not merged again.
        """
        if self.__class__ != base_class.__class__:
            raise TypeError("Only DPA4C descriptors can share parameters.")
        signature = self.structure_signature()
        base_signature = base_class.structure_signature()
        if signature != base_signature:
            raise ValueError(
                "DPA4C parameter sharing requires identical structural "
                f"parameters, got {signature} and {base_signature}"
            )
        if shared_level != 0:
            raise NotImplementedError("DPA4C supports only shared_level=0.")
        if self.density_floor > 0.0:
            from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
                merge_envelope_mass,
            )

            if not resume:
                merge_envelope_mass(base_class, self, model_prob)
        for name in (*self._MODULES, "attentions", "spin"):
            setattr(self, name, getattr(base_class, name))
        if self.density_floor > 0.0:
            # After the merge the mass is a shared statistic, like the
            # calibration of the output.
            set_buffer(self, "envelope_mass", base_class.envelope_mass)
            self.envelope_count = base_class.envelope_count
        set_buffer(self, "mean", base_class.mean)
        set_buffer(self, "stddev", base_class.stddev)

    def structure_signature(self) -> tuple:
        """Return the configuration that must agree between sharing replicas.

        The signature compares two live descriptors and is never persisted,
        so it may reference execution policy as well as persisted structure.

        It covers every field that fixes the shape or the meaning of a shared
        module. The block cutoffs, ``basis_type``, and ``n_radial`` define the
        radial basis and the message-passing blocks; ``ntypes`` defines the type
        table and the ordered pair index space; ``channels``, ``lmax``, and
        ``radial_modes`` define every remaining width. Replicas agree on
        ``use_amp``, their default training precision when no training override
        is active. The backend selects autocast for each forward call.
        ``trainable`` decides whether the shared layers
        carry gradients at all; ``type_map`` fixes what the rows of the shared
        type table mean; ``use_spin`` fixes both the presence and the row
        meaning of the shared spin tables; ``add_chg_spin_ebd`` fixes the
        presence of the condition module and the width of the pair encoder head
        it drives. Precision itself enters through its resolved dtype so that
        equivalent spellings agree.

        ``default_chg_spin`` is deliberately absent: it is a fallback for a
        missing input rather than a property of the shared parameters, so two
        branches may legitimately default to different charge states.

        ``density_floor`` is present, because it sets the scale of the
        normalizers every shared module reads; only its measured mass is
        merged across replicas.

        Branch-local state is deliberately absent: ``exclude_types`` configures
        the parameter-free pair-exclusion mask, and the contact clamp records
        the data edges of the branch's own training data, which each replica
        keeps for itself.

        Returns
        -------
        tuple
            Structural configuration of the shareable modules.
        """
        return (
            tuple(self.block_rcut),
            self.ntypes,
            self.channels,
            self.lmax,
            self.basis_type,
            self.n_radial,
            self.radial_modes,
            self.use_amp,
            self.trainable,
            None if self.type_map is None else tuple(self.type_map),
            None if self.use_spin is None else tuple(self.use_spin),
            self.spin_mode,
            self.swiglu_width_multiple,
            self.add_chg_spin_ebd,
            self.density_floor,
            tuple(self.degree_channels),
            np.dtype(PRECISION_DICT[self.precision]).name,
        )

    def change_type_map(
        self,
        type_map: list[str],
        model_with_new_type_stat: Any | None = None,
    ) -> None:
        """Select a permutation or subset of the pretrained elements.

        Parameters
        ----------
        type_map
            Target element symbols.
        model_with_new_type_stat
            Unused. Every requested element must have pretrained weights.
        """
        if self.type_map == type_map:
            return
        if self.compress:
            raise ValueError("Change the DPA4C type map before compression.")
        selection = self._embedding.TypeSelection(self.type_map, type_map)
        selection.apply(self)
        spin = self.spin
        if spin is not None:
            spin.ntypes = self.ntypes
            spin.use_spin = self.use_spin
            spin.spin_mask = selection.rows(spin.spin_mask)
            spin.spin_reference = selection.rows(spin.spin_reference)
            spin.adam_spin_vector_weight = selection.rows(spin.adam_spin_vector_weight)
            spin.adam_spin_quadrupole_weight = selection.rows(
                spin.adam_spin_quadrupole_weight
            )

    def set_stat_mean_and_stddev(self, mean: Array, stddev: Array) -> None:
        """Store fixed output calibration arrays.

        Parameters
        ----------
        mean
            Output shift with shape ``(get_dim_out(),)``.
        stddev
            Positive output scale with shape ``(get_dim_out(),)``.
        """
        expected = (self.get_dim_out(),)
        if mean.shape != expected or stddev.shape != expected:
            raise ValueError(
                "DPA4C output statistics must both have shape "
                f"{expected}, got {mean.shape} and {stddev.shape}"
            )
        xp = array_api_compat.array_namespace(self.stddev)
        device = array_api_compat.device(self.stddev)
        stddev = xp.asarray(stddev, dtype=self.stddev.dtype, device=device)
        if np.any(to_numpy_array(stddev) <= 0.0):
            raise ValueError("DPA4C output scales must be positive.")
        # Level-zero replicas share the calibration buffers by identity.
        self.mean[...] = xp.asarray(mean, dtype=self.mean.dtype, device=device)
        self.stddev[...] = stddev

    def get_stat_mean_and_stddev(self) -> tuple[Array, Array]:
        """Return interface-compatible descriptor statistics.

        Returns
        -------
        mean
            Stored mean array.
        stddev
            Stored standard-deviation array.
        """
        return self.mean, self.stddev

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: DPPath | None = None,
    ) -> None:
        """Calibrate polynomial output families against the type-embedding RMS.

        The calibration is a fixed initialization preconditioner. Every
        geometric coordinate is measured independently, while the center type
        tail is left unchanged. No sample-dependent normalization is evaluated
        during training or inference.

        The measurement runs with the identity calibration, and the attention
        of every further block reads the calibrated invariants of the previous
        block. It is therefore exact for blocks at their initialization, whose
        output maps are zero, so that every block reproduces the moments of
        the first; the trainer calibrates a freshly built model, before any
        pretrained weights are loaded.

        A descriptor with a ``density_floor`` additionally measures the mean
        envelope mass of the sampled neighborhoods, which sets the floor of
        its two normalizers.

        Parameters
        ----------
        merged
            Sampled training systems or a callable returning them. A
            spin-conditioned descriptor additionally requires the per-atom
            moment on every system, under either ``model_spin`` or ``spin``.
        path
            Optional statistics path. Model-dependent calibration is always
            recomputed and therefore does not consume this path; the envelope
            mass of a ``density_floor`` is recorded there so that a later run
            on the same data reads it back.

        Raises
        ------
        ValueError
            If a geometric coordinate is degenerate over the sample, or if a
            spin-conditioned descriptor is calibrated on a system that carries
            no moment.
        """
        from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
            load_or_measure_envelope_mass,
            store_envelope_mass,
        )

        sampled = merged() if callable(merged) else merged
        if not sampled:
            return

        # The reference magnitudes rescale the spin before it reaches the
        # descriptor, so they have to be fixed before the output coordinates
        # are measured.
        if self.spin is not None:
            self.calibrate_spin_stats([(self, sampled, 1.0)])

        # The floor of the normalizers is a property of the architecture, not
        # of the calibration, so it is measured before the identity
        # calibration that the output measurement below requires.
        if self.density_floor > 0.0:
            mass, count = load_or_measure_envelope_mass(
                sampled,
                path,
                radii=[self.rcut],
                exponent=self._ENVELOPE_EXPONENT,
                ntypes=self.ntypes,
                exclude_types=self.exclude_types,
            )
            store_envelope_mass(self, mass, count)

        xp = array_api_compat.array_namespace(self.stddev)
        device = array_api_compat.device(self.stddev)
        dtype = self.stddev.dtype
        total_dim = self.get_dim_out()
        readout_dim = self._geo_total_dim
        spin_dim = 0 if self.spin is None else self.spin.get_dim_out()
        spin_block = slice(readout_dim, readout_dim + spin_dim)
        mass_slice = slice(readout_dim + spin_dim, readout_dim + spin_dim + 2)
        type_slice = slice(readout_dim + spin_dim + 2, total_dim)

        square_sum = np.zeros(total_dim, dtype=np.float64)
        value_sum = np.zeros(total_dim, dtype=np.float64)
        # A spin coordinate is exactly zero on every node that carries no
        # magnetic information, so pooling it over all nodes would scale the
        # preconditioner with the magnetic fraction of the sample, that is
        # with the stoichiometry rather than with the physics. The spin block
        # is therefore averaged over the nodes on which it is active.
        #
        # Activity is a property of the coordinate block, not of the value. A
        # geometric coordinate is legitimately zero on an atom with no
        # neighbour inside the cutoff, and counting only nonzero values would
        # scale the geometric preconditioner with the vacuum fraction of the
        # sample -- the same bias, transposed. The geometric block therefore
        # keeps the plain node count.
        active_count = np.zeros(total_dim, dtype=np.float64)

        mean_backup = xp.asarray(self.mean, copy=True)
        stddev_backup = xp.asarray(self.stddev, copy=True)
        try:
            self.mean[...] = 0.0
            self.stddev[...] = 1.0
            for system in sampled:
                for frame in self._calibration_frames(system):
                    output_np = self._evaluate_calibration_frame(
                        frame, xp, dtype, device, total_dim
                    )
                    if output_np.shape[0] == 0:
                        continue
                    square_sum += np.sum(np.square(output_np, dtype=np.float64), axis=0)
                    value_sum += np.sum(output_np, axis=0, dtype=np.float64)
                    active_count += output_np.shape[0]
                    if spin_dim > 0:
                        active_count[spin_block] += (
                            np.count_nonzero(output_np[:, spin_block], axis=0)
                            - output_np.shape[0]
                        )
        finally:
            self.mean[...] = mean_backup
            self.stddev[...] = stddev_backup

        if not np.any(active_count > 0.0):
            return
        # A coordinate that never activates carries no information to
        # precondition. That is the normal state of every spin coordinate on a
        # demagnetized calibration corpus, which is exactly the corpus used to
        # pretrain a model that is later fine-tuned on magnetic data, so it
        # takes the identity preconditioner rather than an error.
        measured = active_count > 0.0
        feature_rms = np.ones(total_dim, dtype=np.float64)
        feature_rms[measured] = np.sqrt(
            square_sum[measured] / active_count[measured],
        )
        geometric = np.zeros(total_dim, dtype=bool)
        geometric[:readout_dim] = True
        geometric[mass_slice] = True
        is_type = np.zeros(total_dim, dtype=bool)
        is_type[type_slice] = True
        finite_positive = np.isfinite(feature_rms) & (feature_rms > 0.0)
        invalid = (
            measured
            & ~is_type
            & (~np.isfinite(feature_rms) | (geometric & ~finite_positive))
        )
        if np.any(invalid):
            raise ValueError(
                "DPA4C output calibration requires finite measured feature "
                "RMS values and strictly positive geometric RMS values, got "
                "invalid output indices "
                f"{np.array2string(np.flatnonzero(invalid), threshold=16)}"
            )
        type_table = to_numpy_array(self.type_embedding())[: self.ntypes]
        target_rms = float(np.sqrt(np.mean(np.square(type_table, dtype=np.float64))))
        if not math.isfinite(target_rms) or target_rms <= 0.0:
            raise ValueError(
                f"DPA4C type embedding has a degenerate calibration RMS {target_rms}"
            )
        # Geometric polynomial families span different degrees and therefore
        # have no common absolute RMS threshold. Every positive finite
        # geometric coordinate is calibrated. Weak spin coordinates retain
        # the identity scale because their sampled magnitude can reflect the
        # magnetic population rather than geometric degeneracy. The complete
        # preconditioner is validated in storage precision below.
        conditioned = measured & finite_positive & ~is_type
        conditioned &= geometric | (feature_rms > self._STAT_EPS)
        output_stddev = np.ones(total_dim, dtype=np.float64)
        output_stddev[conditioned] = feature_rms[conditioned] / target_rms
        output_mean = np.zeros(total_dim, dtype=np.float64)

        # The two moment divisors are the only outputs carrying their
        # information on a large offset rather than around zero: their RMS
        # exceeds a typical invariant by two orders of magnitude, so scaling
        # alone would leave them at one plus a small fluctuation. They are
        # standardized; every other coordinate keeps the shared RMS
        # preconditioner, whose zero mean the readout construction justifies.
        mass_count = active_count[mass_slice]
        mass_mean = value_sum[mass_slice] / mass_count
        mass_stddev = np.sqrt(
            np.maximum(square_sum[mass_slice] / mass_count - np.square(mass_mean), 0.0)
        )
        if np.any(mass_stddev <= self._STAT_EPS):
            raise ValueError(
                "DPA4C neighborhood masses are constant over the calibration "
                f"sample, got standard deviations {mass_stddev.tolist()}"
            )
        output_mean[mass_slice] = mass_mean
        output_stddev[mass_slice] = mass_stddev / target_rms

        storage_dtype = np.dtype(PRECISION_DICT[self.precision])
        with np.errstate(
            divide="ignore",
            invalid="ignore",
            over="ignore",
            under="ignore",
        ):
            stored_mean = output_mean.astype(storage_dtype)
            stored_stddev = output_stddev.astype(storage_dtype)
            inverse_stddev = np.reciprocal(stored_stddev)
        invalid_mean = ~np.isfinite(stored_mean)
        invalid_scale = (
            ~np.isfinite(stored_stddev)
            | (stored_stddev <= 0.0)
            | ~np.isfinite(inverse_stddev)
            | (inverse_stddev <= 0.0)
        )
        if np.any(invalid_mean):
            raise ValueError(
                "DPA4C output calibration produced non-representable means "
                f"in {storage_dtype.name} at output indices "
                f"{np.array2string(np.flatnonzero(invalid_mean), threshold=16)}"
            )
        if np.any(invalid_scale):
            raise ValueError(
                "DPA4C output calibration produced scales that are not "
                f"positive, finite, and invertible in {storage_dtype.name} "
                "at output indices "
                f"{np.array2string(np.flatnonzero(invalid_scale), threshold=16)}"
            )
        self.set_stat_mean_and_stddev(stored_mean, stored_stddev)

    def _evaluate_calibration_frame(
        self,
        frame: dict,
        xp: Any,
        dtype: Any,
        device: Any,
        total_dim: int,
    ) -> np.ndarray:
        """Evaluate one calibration frame and return a ``(N, total_dim)`` NumPy array."""
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
        )

        coord = xp.asarray(frame["coord"], dtype=dtype, device=device)
        atype = xp.asarray(frame["atype"], device=device)
        box = (
            None
            if frame["box"] is None
            else xp.asarray(frame["box"], dtype=dtype, device=device)
        )
        spin = (
            None
            if frame["spin"] is None
            else xp.asarray(frame["spin"], dtype=dtype, device=device)
        )
        charge_spin = (
            None
            if frame["charge_spin"] is None
            else xp.asarray(frame["charge_spin"], dtype=dtype, device=device)
        )
        graph = build_neighbor_graph(
            coord, atype, box, self.get_rcut(), pair_excl=frame["pair_excl"]
        )
        features = self.call_graph(
            graph,
            xp.reshape(atype, (-1,)),
            spin=None if spin is None else xp.reshape(spin, (-1, 3)),
            charge_spin=charge_spin,
        )
        return to_numpy_array(features.invariant).reshape(-1, total_dim)

    def _calibration_frames(self, system: dict) -> list[dict]:
        """Draw the calibration frames of one sampled system.

        The frames are taken on a linear index grid, so the draw is
        deterministic and spreads over the whole system rather than over its
        leading frames.

        Parameters
        ----------
        system
            Sampled system carrying ``coord``, ``atype``, an optional ``box``,
            for a spin-conditioned descriptor the per-atom moment under either
            ``model_spin`` or ``spin``, and for a charge-conditioned
            descriptor the frame condition under ``charge_spin``.

        Returns
        -------
        list[dict]
            One entry per drawn frame, each with a leading frame axis of
            length one and ``spin`` and ``charge_spin`` entries that are
            ``None`` when their mechanism is disabled or, for the frame
            condition, when the descriptor falls back to its default.

        Raises
        ------
        ValueError
            If a spin-conditioned descriptor is calibrated on a system that
            carries no moment under either key.
        """
        coord = to_numpy_array(system["coord"])
        nframes = coord.shape[0]
        coord = np.reshape(coord, (nframes, -1, 3))
        atype = np.reshape(to_numpy_array(system["atype"]), (nframes, -1))
        box = system.get("box")
        box = None if box is None else np.reshape(to_numpy_array(box), (nframes, -1))
        # The two keys are the two packings the training pipelines use: the
        # native-spin route hands the moment through as ``spin``, while the
        # virtual-atom route packs the model-facing arrays under a ``model_``
        # prefix so they survive next to the physical ones.
        spin = (
            None
            if self.spin is None
            else self.require_spin(system.get("model_spin", system.get("spin")))
        )
        spin = (
            None if spin is None else np.reshape(to_numpy_array(spin), (nframes, -1, 3))
        )
        # The calibration must see the sampled distribution of charge states,
        # because the fixed diagonal preconditioner it freezes has to hold for
        # every one of them. A system without the key falls back to the
        # configured default at the descriptor boundary. A system that states
        # one condition for all of its frames is broadcast here, so that the
        # calibration accepts exactly the shapes evaluation accepts.
        charge_spin = None if not self.add_chg_spin_ebd else system.get("charge_spin")
        charge_spin = (
            None
            if charge_spin is None
            else np.broadcast_to(
                np.reshape(to_numpy_array(charge_spin), (-1, 2)),
                (nframes, 2),
            )
        )
        # Model exclusions apply when building the graph. The descriptor
        # applies its own exclusions to that graph in call_graph.
        pairs = system.get("pair_exclude_types")
        pair_excl = (
            self._pair_exclude_mask_cls(self.ntypes, pairs, like=self.stddev)
            if pairs
            else None
        )
        indices = np.linspace(
            0,
            nframes - 1,
            num=min(nframes, self._STAT_FRAMES_PER_SAMPLE),
            dtype=np.int64,
        )
        return [
            {
                "coord": coord[index : index + 1],
                "atype": atype[index : index + 1],
                "pair_excl": pair_excl,
                "box": None if box is None else box[index : index + 1],
                "spin": None if spin is None else spin[index : index + 1],
                "charge_spin": (
                    None if charge_spin is None else charge_spin[index : index + 1]
                ),
            }
            for index in indices
        ]

    @staticmethod
    def calibrate_spin_stats(
        tasks: Sequence[tuple[DescrptDPA4C, list[dict], float]],
    ) -> None:
        """Calibrate shared elemental moments without changing output statistics.

        Parameters
        ----------
        tasks
            Descriptors sharing the spin reference, their sampled training
            systems and task probabilities. If all probabilities are zero,
            each task receives equal weight.
        """
        weighted = any(probability > 0.0 for _, _, probability in tasks)
        active = [
            (descriptor, data, probability if weighted else 1.0)
            for descriptor, data, probability in tasks
            if data and (probability > 0.0 or not weighted)
        ]
        if not active:
            return
        shared = active[0][0]
        if shared.spin is None:
            return
        frames = (
            (frame, weight)
            for descriptor, data, weight in active
            for system in data
            for frame in descriptor._calibration_frames(system)
        )
        shared.spin.set_spin_reference(shared._measure_spin_reference(frames))

    def _measure_spin_reference(
        self, frames: Iterable[tuple[dict, float]]
    ) -> np.ndarray:
        """Measure the per-type root-mean-square magnetic moment.

        The spin invariants are quadratic and quartic in the spin, so a
        chemistry whose moments differ by a factor of three spreads the
        quartic coordinates by two orders of magnitude. Rescaling the spin by
        a per-type reference collapses that spread before the fixed diagonal
        preconditioner sees it. The reference is a constant of the type, so
        the rescaled spin stays linear in the input and every smoothness
        property is preserved.

        Parameters
        ----------
        frames
            Weighted training frames carrying per-atom magnetic moments.

        Returns
        -------
        numpy.ndarray
            Strictly positive reference magnitudes with shape
            ``(ntypes + 1,)``. A type that the sample never observes with a
            finite moment keeps a unit reference, which leaves its spin
            untouched; the estimator therefore never emits a zero.
        """
        square_sum = np.zeros(self.ntypes + 1, dtype=np.float64)
        count = np.zeros(self.ntypes + 1, dtype=np.float64)
        for frame, weight in frames:
            atype = np.reshape(frame["atype"], (-1,))
            spin = np.reshape(frame["spin"], (-1, 3))
            magnitude = np.sum(np.square(spin, dtype=np.float64), axis=-1)
            np.add.at(square_sum, atype, weight * magnitude)
            np.add.at(count, atype, weight)
        reference = np.ones(self.ntypes + 1, dtype=np.float64)
        observed = (count > 0.0) & (square_sum > count * self._STAT_EPS)
        reference[observed] = np.sqrt(square_sum[observed] / count[observed])
        return reference

    # === Serialization and neighbor statistics ===

    @property
    def _has_extended_options(self) -> bool:
        """Return whether any version-6 option differs from its default."""
        return self.swiglu_width_multiple != 8

    def serialize(self) -> dict:
        """Serialize the descriptor.

        ``use_amp`` is deliberately absent. It selects an execution policy
        rather than any part of the learned function, so it is supplied by the
        training configuration and by ``DP_AMP_INFER``, never restored from a
        checkpoint.

        Returns
        -------
        dict
            Versioned descriptor configuration, nested DPA4 components, and
            interface statistics.
        """
        extra_options: dict[str, Any] = {}
        if self._custom_degree_channels:
            extra_options["degree_channels"] = list(self.degree_channels)
        if self.swiglu_width_multiple != 8:
            extra_options["swiglu_width_multiple"] = self.swiglu_width_multiple
        version = 5
        if self._has_extended_options:
            version = 6
        if self._custom_degree_channels:
            version = 7
        data = {
            "@class": "Descriptor",
            "type": "dpa4c",
            "@version": version,
            "rcut": (
                self.rcut if len(set(self.block_rcut)) == 1 else list(self.block_rcut)
            ),
            "n_blocks": self.n_blocks,
            "ntypes": self.ntypes,
            "channels": self.channels,
            "lmax": self.lmax,
            "basis_type": self.basis_type,
            "n_radial": self.n_radial,
            "radial_modes": self.radial_modes,
            "exclude_types": self.exclude_types,
            "precision": np.dtype(PRECISION_DICT[self.precision]).name,
            "trainable": self.trainable,
            "type_map": self.type_map,
            "seed": self.seed,
            "use_spin": self.use_spin,
            "spin_mode": self.spin_mode,
            **extra_options,
            "add_chg_spin_ebd": self.add_chg_spin_ebd,
            "default_chg_spin": self.default_chg_spin,
            "spin": None,
            "contact_clamp": (
                None if self.contact_clamp is None else self.contact_clamp.serialize()
            ),
            "density_floor": self.density_floor,
            "spin_channels": (None if self.spin is None else self.spin.serialize()),
            **{
                name: (
                    None
                    if (module := getattr(self, name)) is None
                    else module.serialize()
                )
                for name in self._MODULES
            },
            "attentions": [attention.serialize() for attention in self.attentions],
            "@variables": {
                "mean": to_numpy_array(self.mean),
                "stddev": to_numpy_array(self.stddev),
                **(
                    {"envelope_mass": to_numpy_array(self.envelope_mass)}
                    if self.density_floor > 0.0
                    else {}
                ),
            },
        }
        if self.compress:
            data["compress"] = {
                "@variables": {
                    name: to_numpy_array(getattr(self, f"compress_{name}"))
                    for name in self._COMPRESSION_BUFFER_NAMES
                }
            }
        return data

    @classmethod
    def deserialize(cls, data: dict) -> DescrptDPA4C:
        """Deserialize a DPA4C descriptor.

        Parameters
        ----------
        data
            Versioned descriptor dictionary produced by :meth:`serialize`.

        Returns
        -------
        DescrptDPA4C
            Reconstructed descriptor with restored trainable components.
        """
        data = data.copy()
        version = data.pop("@version")
        check_version_compatibility(version, 7, 1)
        data.pop("@class")
        data.pop("type")
        # Records of format 2 and earlier hold one block.
        data.setdefault("n_blocks", 1)
        drop_retired_descriptor_options(data)
        contact_clamp = data.pop("contact_clamp", None)
        compression = data.pop("compress", None)
        variables = data.pop("@variables")
        modules = {name: data.pop(name, None) for name in cls._MODULES}
        modules["spin"] = data.pop("spin_channels", None)
        attentions = data.pop("attentions", [])

        obj = cls(
            **data,
            contact_clamp=None if contact_clamp is None else contact_clamp["inner"],
            contact_support=(
                DEFAULT_SUPPORT if contact_clamp is None else contact_clamp["support"]
            ),
        )
        if contact_clamp is not None:
            obj.contact_clamp = cls._contact_clamp_cls.deserialize(contact_clamp)
        for name, record in modules.items():
            module = getattr(obj, name)
            if (module is None) != (record is None):
                reason = "missing" if record is None else "unexpected"
                raise ValueError(
                    f"Serialized DPA4C descriptor has {reason} module `{name}`."
                )
            if name == "radial_basis":
                # The radial record stores fixed basis families. Freezing the
                # entire descriptor is a separate choice made by its owner.
                obj.radial_basis = cls._radial.RadialBasis.deserialize(
                    record, trainable=obj.trainable
                )
            elif module is not None:
                setattr(obj, name, type(module).deserialize(record))
        if len(attentions) != len(obj.attentions):
            raise ValueError(
                f"Serialized descriptor holds {len(attentions)} further "
                f"blocks, but `n_blocks` = {len(obj.attentions) + 1} needs "
                f"{len(obj.attentions)}."
            )
        obj.attentions = module_list(
            obj, [cls._components.BlockAttention.deserialize(r) for r in attentions]
        )
        obj.set_stat_mean_and_stddev(
            variables["mean"],
            variables["stddev"],
        )
        if obj.density_floor > 0.0:
            set_buffer(
                obj,
                "envelope_mass",
                np.asarray(
                    variables["envelope_mass"], dtype=PRECISION_DICT[obj.precision]
                ),
            )
        if compression is not None:
            obj._load_compression(compression)
        return obj

    @classmethod
    def _compression_variables(cls, compression: dict) -> dict:
        """Return every compressed-inference artifact of a payload.

        Parameters
        ----------
        compression
            The ``compress`` entry of a serialized descriptor.

        Returns
        -------
        dict
            The artifact of every name in ``_COMPRESSION_BUFFER_NAMES``, an
            empty float32 array for an optional one the payload omits.
        """
        variables = compression["@variables"]
        return {
            name: (
                np.empty(0, dtype=np.float32)
                if name in cls._OPTIONAL_COMPRESSION_BUFFER_NAMES
                and name not in variables
                else variables[name]
            )
            for name in cls._COMPRESSION_BUFFER_NAMES
        }

    def _load_compression(self, compression: dict) -> None:
        """Restore the compressed-inference artifact payload."""
        for name, value in self._compression_variables(compression).items():
            setattr(self, f"compress_{name}", value)
        self.compress = True

    @classmethod
    def update_sel(
        cls,
        train_data: DeepmdDataSystem,
        type_map: list[str] | None,
        local_jdata: dict,
    ) -> tuple[dict, float]:
        """Report the minimum neighbor distance without introducing a ``sel``.

        The descriptor is graph-native, so no neighbor capacity has to be
        derived from the data and the returned configuration is unchanged.
        Only the minimum neighbor distance is measured, which downstream
        consumers use to bound tabulated radial ranges.

        Parameters
        ----------
        train_data
            Training dataset used for neighbor statistics.
        type_map
            Ordered atom-type names.
        local_jdata
            DPA4C descriptor configuration.

        Returns
        -------
        local_jdata
            Unmodified descriptor configuration.
        min_nbor_dist
            Minimum observed neighbor distance in Å.
        """
        del type_map
        return local_jdata.copy(), cls._update_sel_cls().get_min_nbor_dist(train_data)

    # === Common descriptor ABI ===

    @property
    def dim_out(self) -> int:
        """Return the invariant descriptor width."""
        return self.get_dim_out()

    def get_rcut(self) -> float:
        """Return the outer cutoff radius in Å."""
        return self.rcut

    def get_rcut_smth(self) -> float:
        """Return the outer cutoff used as the common smoothing radius."""
        return self.rcut

    def get_sel(self) -> list[int]:
        """Return an effectively unbounded neighbor capacity.

        The descriptor is graph-native and carries every neighbor within the
        cutoff, so it imposes no capacity. The common ``sel`` ABI still
        requires a number; a value no environment can reach reports that
        absence of a bound.
        """
        return [999999]

    def get_ntypes(self) -> int:
        """Return the number of real atom types."""
        return self.ntypes

    def get_type_map(self) -> list[str] | None:
        """Return the ordered atom-type names."""
        return self.type_map

    @property
    def _geo_total_dim(self) -> int:
        """Return the width of the geometric invariants."""
        return self.readout.get_dim_out()

    @property
    def base_dim(self) -> int:
        """Return the spin-free base descriptor width."""
        return self._geo_total_dim + 2 + self.channels

    def spin_output_slice(self) -> slice:
        """Return the contiguous slice of the descriptor occupied by spin features."""
        if self.spin is None:
            return slice(0, 0)
        start = self._geo_total_dim
        return slice(start, start + self.spin.get_dim_out())

    def get_dim_out(self) -> int:
        r"""Return the complete invariant descriptor width ``D``.

        The flat equivariant moment state has width

        .. math::

           S=\sum_{\ell=0}^{L}(2\ell+1)C_\ell,

        where ``C_l = degree_channels[l]`` is derived from the scalar
        ``channels`` parameter. ``S`` controls edge-reduction work and
        moment-state memory, but these equivariant coefficients are not
        exposed directly to the fitting network.

        The invariant output width is

        .. math::

           D=2C_0
             +\sum_{\ell=1}^{L}\frac{C_\ell(C_\ell+1)}{2}
             +D_{\mathrm{bispectrum}}
             +K_1K_2
             +2.

        The two ``C_0`` blocks are the scalar moments and the center-type
        embedding. The summation contains the exact upper-triangular Gram for
        each non-scalar degree, ``K_l`` denotes the derived bispectrum rank,
        the quartic term is the projected ``|Q_b v_a|^2``, and the trailing
        pair is the two neighborhood masses. The mixing rank does not enter
        ``D``.

        ``D_bispectrum`` is the sum over allowed O(3)-even degree triples:

        - distinct degrees contribute ``K_l1 * K_l2 * K_l3``;
        - two equal degrees contribute one symmetric pair count
          ``K * (K + 1) // 2`` times the remaining rank;
        - three equal degrees contribute ``K * (K + 1) * (K + 2) // 6``.

        A spin-conditioned descriptor places the spin invariants ahead of the
        two divisors.

        Returns
        -------
        int
            Width of the invariant descriptor consumed by the fitting network.
        """
        spin_dim = 0 if self.spin is None else self.spin.get_dim_out()
        return self.base_dim + spin_dim

    def get_dim_emb(self) -> int:
        """Return zero because fitting receives no equivariant channels."""
        return 0

    def mixed_types(self) -> bool:
        """Return whether the descriptor consumes a mixed-type neighbor list."""
        return True

    def has_message_passing(self) -> bool:
        """Return whether source-node features are exchanged.

        The spin branch reads the raw source spin, which is a node input
        rather than a derived feature, so a single-block descriptor remains
        message-passing free. Every further block reads derived features of
        the edge source.
        """
        return bool(self.attentions)

    def supports_native_spin(self) -> bool:
        """Return whether ``call_graph`` conditions on a per-node spin."""
        return self.spin is not None

    def supports_charge_spin(self) -> bool:
        """Return whether ``call_graph`` conditions on a frame charge state."""
        return self.add_chg_spin_ebd

    def has_chg_spin_ebd(self) -> bool:
        """Return whether a frame charge/spin condition is configured.

        Unlike :meth:`get_dim_chg_spin`, this stays true once the condition is
        folded into the compressed tables, which is what lets a deployment
        rebuild them for another state.
        """
        return self.add_chg_spin_ebd

    def get_dim_chg_spin(self) -> int:
        """Return the runtime width of the frame condition.

        Compression folds one charge state into the frozen type and ordered
        pair tables, so the resulting snapshot evaluates that state and
        consumes no runtime condition. Reporting zero is what routes such a
        model onto the compact canonical lower, whose argument list carries
        no conditioning slot.
        """
        return 0 if self.compress or not self.add_chg_spin_ebd else 2

    def has_default_chg_spin(self) -> bool:
        """Return whether a fallback frame condition is configured."""
        return self.default_chg_spin is not None

    def get_default_chg_spin(self) -> list[float] | None:
        """Return the fallback ``[charge, multiplicity]``, if configured."""
        return self.default_chg_spin

    def has_message_passing_across_ranks(self) -> bool:
        """Return whether intermediate halo communication is required."""
        return bool(self.attentions)

    def need_sorted_nlist_for_lower(self) -> bool:
        """Return whether graph-lower edges must be destination sorted."""
        return False

    def get_env_protection(self) -> float:
        """Return the direction regularization scale in Å."""
        return self._EPS

    def requires_full_neighbor_list(self) -> bool:
        """The graph retains every neighbor inside the cutoff."""
        return True

    def supports_graph_vacuum(self) -> bool:
        """Isolated references use the graph core without a dense sel capacity."""
        return True

    def uses_graph_lower(self) -> bool:
        """Return whether graph-native lowering is supported."""
        return True

    def graph_edge_dtype(self) -> str:
        """Return the edge-geometry dtype accepted by graph deployment.

        Returns
        -------
        str
            ``"float32"`` for compressed float32 inference, otherwise
            ``"float64"``.
        """
        precision = np.dtype(PRECISION_DICT[self.precision]).name
        return "float32" if self.compress and precision == "float32" else "float64"

    def reinit_exclude(
        self,
        exclude_types: list[tuple[int, int]] | None = None,
    ) -> None:
        """Rebuild the ordered pair-exclusion mask."""
        self.exclude_types = [] if exclude_types is None else list(exclude_types)
        self.emask.reinit(self.ntypes, self.exclude_types)
