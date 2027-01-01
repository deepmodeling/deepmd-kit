# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Compact and Compressible degree-wise DPA4 descriptor.

DPA4C is the compact and compressible degree-wise member of the DPA4 family, a
graph-native local descriptor for lightweight training and for distillation
from DPA4. It reuses the DPA4 radial basis, bias-free radial network, type
embedding, and C³ cutoff envelope. Each block builds degree-wise moments
from the neighborhood of each center.

For :math:`2\le L\le 4`, the default profile derives the channel widths
from the scalar width. Set ``degree_channels`` to specify each width
explicitly. Exact channel Grams preserve quadratic information within each
degree. Low-rank Cartesian bispectrum probes couple every non-scalar degree
triple allowed by the O(3) triangle and parity rules.

The first block sums edge moments and both envelope masses in one pass.
Each subsequent block sums attention masses and weighted keys separately,
then reduces the reweighted geometric moments.
"""

from __future__ import (
    annotations,
)

import dataclasses
import itertools
import math
import warnings
from collections.abc import (
    Callable,
    Iterator,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

import array_api_compat
import numpy as np
import torch
from torch.nn import (
    ModuleList,
)

from deepmd.atomistic.charge_state import (
    CHARGE_STATE_WIDTH,
    validate_charge_state,
)
from deepmd.dpmodel.conditions.charge_state import (
    bind_model_charge_spin,
    canonicalize_charge_spin,
)
from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    get_promoted_dtype,
    get_xp_precision,
    precision_name,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.dpa4c.embedding.charge_state import (
    ChargeStateEmbedding,
)
from deepmd.dpmodel.descriptor.dpa4c.embedding.mlp import (
    SwiGLUMLP,
    deserialize_projection,
)
from deepmd.dpmodel.descriptor.dpa4c.embedding.pair_film import (
    OrderedPairFiLM,
    PairHeads,
)
from deepmd.dpmodel.descriptor.dpa4c.moments.readout import (
    InvariantReadout,
)
from deepmd.dpmodel.descriptor.dpa4c.moments.spin import (
    SpinChannels,
    derive_spin_channels,
)
from deepmd.dpmodel.descriptor.dpa4c.network.attention import (
    BlockAttention,
)
from deepmd.dpmodel.descriptor.dpa4c.network.calibration import (
    output_calibration,
    precision_eps,
    sampled_rows,
    spin_moments,
)
from deepmd.dpmodel.descriptor.embedding import (
    radial,
    type_tables,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
    CompressionSettings,
    CompressionUnavailable,
)
from deepmd.dpmodel.descriptor.representation.features import (
    GraphFeatures,
    TypeEmbedding,
)
from deepmd.dpmodel.math.cartesian_harmonics import (
    build_angular_basis,
)
from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    ContactClamp,
)
from deepmd.dpmodel.neighbor.environment.cutoff import (
    C3CutoffEnvelope,
    resolve_block_cutoffs,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
    resolve_swiglu_hidden_width,
)
from deepmd.dpmodel.nn.state.module import (
    set_buffer,
    share_parameters,
    unshare_parameters,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.options.model.short_range import (
    DEFAULT_SUPPORT,
    drop_retired_descriptor_options,
)
from deepmd.dpmodel.stats.envelope import (
    checked_envelope_mass,
)
from deepmd.dpmodel.stats.moments import (
    merge_statistic,
)
from deepmd.dpmodel.stats.samples import (
    StatSampler,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
    xp_take_rows,
    xp_type_indices,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
        Sequence,
    )

    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.neighbor.local.ownership import (
        RowExchange,
    )
    from deepmd.dpmodel.stats.samples import (
        StatCache,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


@BaseDescriptor._register_builtin("dpa4c")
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
       n^{(\bullet)}_i=\bigl(d^{(\bullet)}_i+\delta\bigr)^{-1/2},\\
       X^{(0)}_{ic}=n^{(0)}_i\sum_j\phi_{ijc},\qquad
       X^{(\ell)}_{ic}
       =n^{(+)}_i\sum_j\chi_{ij}\phi^{(\ell)}_{ijc}
        B^{(\ell)}(\hat{\mathbf r}_{ij}).

    The floor :math:`\delta` is :math:`1/4` when ``density_floor`` is zero.
    Otherwise it is ``density_floor`` times the measured mean of
    :math:`d^{(0)}_i` over the sampled atoms. The reference mass uses
    unclamped pair distances at initialization.

    Degree :math:`\ell` reads the leading :math:`C_\ell` channels of the one
    shared radial map, so the tabulated edge width equals :math:`C_0`. The
    invariant readout then contracts these moments into exact channel Grams, a
    fixed O(3)-even Cartesian bispectrum over low-rank probes, and the
    projected quartic.

    Every block after the first passes one message from the edge sources.
    Block :math:`k` rescales the first-block amplitudes by the attention
    factors :math:`m^k_{ijc}` of the sources in block :math:`k-1`. These
    factors relax to one at the cutoff of block :math:`k`. Each degree
    reuses its first-block normalizer. Only degrees one through :math:`L`
    receive the projected keys transported by
    :class:`~deepmd.dpmodel.descriptor.dpa4c.network.attention.BlockAttention`.

    .. math::

       X^{(0),k}_{ic}&=n^{(0)}_i\sum_j m^k_{ijc}\phi_{ijc},\\
       X^{(\ell),k}_{ic}&=n^{(+)}_i\sum_j\chi_{ij}m^{k}_{ijc}\phi_{ijc}
       B^{(\ell)}(\hat{\mathbf r}_{ij})+\Delta X^{(\ell),k}_{ic},
       \qquad 1\le\ell\le L.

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
        Number of DPA4 radial basis functions.
    radial_modes
        Number :math:`R` of shared radial mode profiles that every ordered
        atom-type pair mixes with its own coefficients. Zero leaves each pair
        with a rescaled copy of one shared radial function.
    n_blocks
        Number of message-passing blocks. The first block is the one-hop
        reduction; every further block passes one message from the edge
        sources.
    sel
        An automatic selection specification. DPA4C uses all neighbors
        inside the cutoff without measuring a capacity.
    exclude_types
        Unordered pairs of atom-type indices excluded from the descriptor.
    precision
        Floating-point precision of descriptor parameters. Half-precision
        magnetic models share a float32 reduction for geometric and spin
        moments to keep quartic spin contractions finite before gating.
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
        :class:`~deepmd.dpmodel.neighbor.environment.contact_clamp.ContactClamp`), and it needs
        a ``type_map`` of element symbols.
    contact_support
        Rank, counted from the smallest, of the distinct per-frame shortest
        separation of a pair that becomes its data edge (see
        :class:`~deepmd.dpmodel.neighbor.environment.contact_clamp.ContactClamp`).
    density_floor
        Relative floor of both neighborhood normalizers, in units of the
        mean envelope mass measured by :meth:`compute_input_stats`.
        Zero selects the absolute floor of 1/4.
    degree_channels
        Optional widths for degrees zero through ``lmax``. An explicit profile
        determines both the scalar width and maximum degree.
    swiglu_width_multiple
        Alignment of the hidden widths of the radial and pair encoders.
    periodic_prior
        Optional checkpoint table with shape ``(ntypes + 1, P)``. Its
        columns fix the input width of the recorded pair encoder.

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

    manages_amp: ClassVar[bool] = True
    _COMPRESSION_BUFFER_DTYPES: ClassVar[dict[str, torch.dtype]] = {
        "info": torch.float64,
        "coupling_meta": torch.int32,
        "coupling_entry": torch.int32,
    }
    accepts_native_spin = True
    _ENVELOPE_EXPONENT = 5
    # Only relative floors need a stored envelope mass.
    _DEGREE_NORM_FLOOR = 0.25
    _EPS = 1.0e-7
    _STAT_EPS = 1.0e-12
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
    # Empty basis tables select the full radial table. An empty blocks
    # array denotes a single message-passing block.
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
        *,
        sel: str | None = None,
        periodic_prior: np.ndarray | None = None,
    ) -> None:
        # === Step 1. Validate the public architecture contract ===
        super().__init__()
        if spin is not None:
            raise NotImplementedError(
                "Set `use_spin` to select magnetic atom types in DPA4C. "
                "Omit the `spin` constructor argument."
            )
        if sel is not None:
            from deepmd.dpmodel.neighbor.local.capacity import (
                parse_auto_sel_ratio,
            )

            parse_auto_sel_ratio(sel)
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
        self.precision = precision_name(precision)
        self.geometry_precision = np.dtype(
            get_promoted_dtype(PRECISION_DICT[self.precision])
        ).name
        self.trainable = bool(trainable)
        # Resolve the profile in the readout. Register it after the pair
        # encoder to retain the checkpoint's optimizer parameter order.
        readout = InvariantReadout(
            channels,
            lmax,
            degree_channels=degree_channels,
            precision=self.precision,
            trainable=self.trainable,
            seed=child_seed(seed, 4),
        )
        self._custom_degree_channels = readout.custom_degree_channels
        self.channels = readout.channels
        self.lmax = readout.lmax
        self.degree_channels = readout.degree_channels
        self.bispectrum_ranks = readout.bispectrum_ranks
        self.degree_offsets = readout.degree_offsets

        # === Step 2. Resolve the scalar configuration ===
        # The first cutoff bounds the neighbor graph and the radial
        # representation; every further block acts on a subset of its edges.
        self.block_rcut = block_rcut
        self.n_blocks = len(block_rcut)
        self.rcut = block_rcut[0]
        self.ntypes = int(ntypes)
        self.basis_type = str(basis_type).lower()
        self.n_radial = int(n_radial)
        self.radial_modes = int(radial_modes)
        self.type_map = None if type_map is None else list(type_map)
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
        # Each trainable component has a distinct, fixed child seed index.
        self.type_embedding = type_tables.SeZMTypeEmbedding(
            ntypes=self.ntypes,
            embed_dim=self.channels,
            precision=self.precision,
            seed=child_seed(seed, 0),
            trainable=self.trainable,
            padding=True,
        )
        self.radial_basis = radial.RadialBasis(
            rcut=self.rcut,
            basis_type=self.basis_type,
            n_radial=self.n_radial,
            precision=self.precision,
            exponent=0,
            trainable=self.trainable,
        )
        self.radial_embedding = SwiGLUMLP(
            [self.n_radial, radial_hidden, self.channels],
            precision=self.precision,
            trainable=self.trainable,
            seed=child_seed(seed, 1),
        )
        # The mode profiles branch off the shared radial hidden state, so the
        # residual costs one linear head rather than a second trunk.
        self.radial_mode_head = (
            NativeLayer(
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
        self.edge_envelope = C3CutoffEnvelope(
            rcut=self.rcut,
            exponent=self._ENVELOPE_EXPONENT,
        )
        self.contact_clamp = (
            None
            if contact_clamp is None
            else ContactClamp(
                self.type_map, inner=contact_clamp, support=contact_support
            )
        )
        if self.contact_clamp is not None:
            self.contact_clamp.check_cutoff(min(self.block_rcut))
        self.pair_film = OrderedPairFiLM(
            self.channels,
            radial_modes=self.radial_modes,
            spin_channels=self.spin_channels,
            periodic_prior=periodic_prior,
            swiglu_width_multiple=self.swiglu_width_multiple,
            precision=self.precision,
            trainable=self.trainable,
            seed=child_seed(seed, 3),
        )
        self.pair_film.check_type_count(self.ntypes)
        self.readout = readout
        self.spin = (
            None
            if self.use_spin is None
            else SpinChannels(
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
            ChargeStateEmbedding(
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
        self.attentions = ModuleList(
            [
                BlockAttention(
                    self.degree_channels,
                    descriptor_dim,
                    precision=self.precision,
                    trainable=self.trainable,
                    seed=child_seed(attention_seed, block),
                )
                for block in range(1, self.n_blocks)
            ],
        )
        self.block_envelopes = ModuleList(
            [
                C3CutoffEnvelope(
                    rcut=block_cutoff,
                    exponent=self._ENVELOPE_EXPONENT,
                )
                for block_cutoff in self.block_rcut[1:]
            ],
        )

        # === Step 4. Initialize the output calibration state ===
        mean = np.zeros(
            self.get_dim_out(),
            dtype=PRECISION_DICT[self.precision],
        )
        set_buffer(self, "mean", mean)
        set_buffer(self, "stddev", np.ones_like(mean))
        self.compress = False
        # Counts and squared moments are only needed for pooling fresh tasks.
        # The checkpoint records the resulting reference, including unseen types.
        self._spin_moments: np.ndarray | None = None
        # The initial mean mass represents one full-weight neighbor.
        self.density_floor = float(density_floor)
        if self.density_floor > 0.0:
            set_buffer(
                self,
                "envelope_mass",
                checked_envelope_mass(
                    np.ones(1, dtype=np.float64),
                    self.density_floor,
                    dtype=PRECISION_DICT[self.precision],
                    size=1,
                ),
            )
            # Number of atoms the measured mass averages; it weights the
            # masses of replicas merged by ``share_params``.
            self.envelope_count = 0.0
        self.emask = PairExclusions(
            self.ntypes, () if exclude_types is None else exclude_types
        )

        self._apply_autocast_policy()
        self.register_load_state_dict_post_hook(self._refresh_compression_tables)

    def _degree_floor(self) -> Any:
        """Floor of the two neighborhood normalizers.

        With ``density_floor`` set, the floor is that multiple of the measured
        mean envelope mass; zero keeps the absolute default of the record. The
        mass stays on the device so that a forward pass reads it without a
        host synchronization.
        """
        if self.density_floor == 0.0:
            return self._DEGREE_NORM_FLOOR
        return self.density_floor * self.envelope_mass[0]

    # === Descriptor evaluation ===

    def get_l1_channels(self) -> int:
        """Number of Cartesian vector channels on each output node."""
        return self.degree_channels[1]

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: RowExchange | None = None,
        spin: Array | None = None,
        charge_spin: Array | None = None,
        return_l1: bool = False,
        *,
        compressed_graph: Callable | None = None,
        edge_dtype: torch.dtype | None = None,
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
            Row exchange for a domain with owned atoms followed by ghost
            images. Each block after the first refreshes the ghost rows of
            its source features from their owners.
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
        compressed_graph
            Selected implementation of the compressed invariant features.
        edge_dtype
            Autocast precision of the spin-free edge network on CUDA.

        Returns
        -------
        GraphFeatures
            Invariant node features in the precision of the input edge
            vectors. The optional Cartesian vectors retain the precision
            of the moments. The fitting rotation matrix and additive site
            energy are absent.

        Raises
        ------
        ValueError
            If the descriptor is spin conditioned and ``spin`` is absent, or
            charge conditioned with neither ``charge_spin`` nor a default.
        """
        if self.compress and not return_l1 and type_embedding is None:
            from deepmd.execution.kernels.dpa4c.reference import (
                compressed_features,
            )

            bind_model_charge_spin(self, graph.n_node.shape[0], charge_spin)
            raw_spin = None if self.spin is None else self.require_spin(spin)
            exchange = None if comm_dict is None else comm_dict.exchange
            compute = compressed_graph or compressed_features
            return GraphFeatures(
                compute(self, graph, atype, raw_spin, exchange=exchange)
            )
        if type_embedding is None:
            type_embedding = self.type_embedding()
        xp = array_api_compat.array_namespace(graph.edge_vec)
        in_dtype = graph.edge_vec.dtype
        compute_dtype = get_xp_precision(xp, self.geometry_precision)
        if in_dtype != compute_dtype:
            graph = dataclasses.replace(
                graph,
                edge_vec=xp.astype(graph.edge_vec, compute_dtype),
            )
        descriptor, _, moments = self._evaluate_graph(
            graph,
            atype,
            type_embedding,
            spin,
            self.require_charge_spin(
                charge_spin, graph.n_node.shape[0], graph.edge_vec
            ),
            comm_dict=comm_dict,
            edge_dtype=edge_dtype,
        )
        vectors = None
        if return_l1:
            block = moments[:, self.degree_offsets[1] : self.degree_offsets[2]]
            vectors = xp.reshape(block, (moments.shape[0], 3, self.get_l1_channels()))
        if descriptor.dtype != in_dtype:
            descriptor = xp.astype(descriptor, in_dtype)
        return GraphFeatures(descriptor, l1=vectors)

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
                "Spin-conditioned DPA4C requires a per-node magnetic moment. "
                "For graph evaluation, pass `spin` with shape (N, 3) to "
                "`call_graph`. For training data with missing labels, "
                "`model.spin.allow_missing_label` supplies zero moments."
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
            snapshot accepts only the state folded into its type and pair tables.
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
        if self.compress:
            charge_spin = bind_model_charge_spin(self, nf, charge_spin)
        return canonicalize_charge_spin(
            charge_spin,
            self.default_chg_spin,
            nf=nf,
            ref=ref,
        )

    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        comm_dict: RowExchange | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[Array, None, None, None, Array]:
        """Evaluate a complete neighborhood padded to a common width.

        Native spin requires ``call_graph(..., spin=...)``. For cross-rank
        feature exchange, pass a row exchange to ``call_graph``.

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
            Owner indices with shape ``(F, N_all)``. Omit the mapping only when
            all atoms are local (``N_all == N_local``).
        fparam
            Frame parameters accepted by the common descriptor ABI; unused.
        comm_dict
            Communication metadata. The dense interface requires ``None``.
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
        from deepmd.dpmodel.neighbor.local.dense import (
            graph_from_dense_quartet,
        )

        del fparam
        if comm_dict is not None:
            raise NotImplementedError(
                "For cross-rank feature exchange, pass `comm_dict` to `call_graph`."
            )
        xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
        nf, nloc, nnei = nlist.shape

        # === Step 1. Convert the dense quartet without compacting its edge axis ===
        graph, atype_local = graph_from_dense_quartet(
            xp.astype(
                coord_ext, get_xp_precision(xp, self.geometry_precision), copy=False
            ),
            atype_ext,
            nlist,
            mapping,
        )

        # === Step 2. Evaluate the same graph-native equations ===
        descriptor, envelope, _ = self._evaluate_graph(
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
        return (
            xp.astype(descriptor, get_xp_precision(xp, "global"), copy=False),
            None,
            None,
            None,
            xp.astype(envelope, get_xp_precision(xp, "global"), copy=False),
        )

    def _evaluate_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array,
        spin: Array | None = None,
        charge_spin: Array | None = None,
        comm_dict: RowExchange | None = None,
        *,
        edge_dtype: torch.dtype | None = None,
        normalize: bool = True,
        pair_tables: PairHeads | tuple[Array, Array] | None = None,
        calibration_observer: Any = None,
    ) -> tuple[Array, Array, Array]:
        """Reduce edge moments, apply message passing and read out invariants.

        Degrees zero through ``lmax`` share the first reduction. The
        center's own spin terms enter after neighborhood normalization.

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
        normalize
            Apply the stored output statistics to each block. Calibration
            disables this transform while retaining the spin gate.
        pair_tables
            Ordered-pair tables shared by calibration frames. For charge
            conditioning only the first projection and shift are shared.
        calibration_observer
            Optional streaming accumulator collecting per-degree moment norms
            and incoherent edge scales during output calibration.

        Returns
        -------
        descriptor
            Invariant node features with shape ``(N, get_dim_out())``.
        envelope
            Masked per-edge C³ envelope with shape ``(E, 1)``.
        moments
            Final degree-wise moments before the invariant readout.

        Raises
        ------
        ValueError
            If the descriptor is spin conditioned and ``spin`` is absent.
        """
        from deepmd.dpmodel.neighbor.local.graph import (
            frame_id_from_n_node,
        )

        xp = array_api_compat.array_namespace(graph.edge_vec)

        # === Step 1. Prepare type indices and the table in the graph namespace ===
        atype = xp_type_indices(atype)
        # An externally supplied table can use a different array namespace.
        type_namespace = array_api_compat.array_namespace(type_embedding)
        if type_namespace is not xp:
            type_embedding = xp.asarray(
                type_embedding,
                dtype=graph.edge_vec.dtype,
                device=graph.edge_vec.device,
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
            edge_hidden_bias = xp_take_rows(
                pair_hidden_bias,
                xp_take_rows(frame_index, dst),
            )
            type_shift = xp_take_rows(type_shift, frame_index)

        center_type_embedding = self.build_center_type_features(
            type_embedding,
            atype,
            type_shift,
        )
        if pair_tables is None:
            pair_tables = self.pair_film.pair_latent(type_embedding)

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
        amplitude, basis, envelope, spin_payload, distance = self.build_edge_features(
            graph,
            atype,
            pair_tables,
            edge_hidden_bias,
            conditioned_spin,
            dtype=edge_dtype,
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
                distance,
                moments,
                center_type_embedding,
                divisors,
                amplitude,
                basis,
                envelope,
                comm_dict,
                normalize=normalize,
            )

        if calibration_observer is not None:
            calibration_observer.observe(
                moments[:, : self.degree_offsets[-1]],
                dst,
                amplitude,
                envelope,
                divisors,
            )

        # === Step 7. Read out the final invariant features ===
        descriptor = self.build_invariant_descriptor(
            moments, center_type_embedding, divisors, normalize=normalize
        )
        return descriptor, envelope[:, None], moments

    def run_further_blocks(
        self,
        graph: NeighborGraph,
        distance: Array,
        moments: Array,
        center_type_embedding: Array,
        divisors: Array,
        amplitude: Array,
        basis: Array,
        envelope: Array,
        comm_dict: RowExchange | None,
        *,
        normalize: bool,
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
        distance
            Radial distances after contact clamping with shape ``(E,)``.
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
        normalize
            Apply the stored output statistics before each attention block.

        Returns
        -------
        Array
            Moments of the last block with the shape of ``moments``.
        """
        xp = array_api_compat.array_namespace(distance)
        src, dst = graph.edge_index[0], graph.edge_index[1]
        for attention, block_envelope in zip(
            self.attentions, self.block_envelopes, strict=True
        ):
            invariants = self.build_invariant_descriptor(
                moments,
                center_type_embedding,
                divisors,
                normalize=normalize,
            )
            sources, centers = attention.node_features(moments, invariants)
            if comm_dict is not None:
                sources = comm_dict.exchange(sources.contiguous())
            block_env_val = xp.astype(
                block_envelope(distance), envelope.dtype, copy=False
            )
            block_amplitude, transport = attention(
                sources,
                centers,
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
        features = xp_take_rows(type_embedding, atype)
        if type_shift is None:
            return features
        real_type = xp.astype(atype < self.ntypes, features.dtype)
        return features + type_shift * real_type[:, None]

    def build_pair_conditioning(
        self,
        pair_latent: PairHeads | tuple[Array, Array],
        pair_index: Array,
        edge_hidden_bias: Array | None,
    ) -> PairHeads:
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
            Complete unconditioned head tables or the ordered-pair state from
            :meth:`~deepmd.dpmodel.descriptor.dpa4c.embedding.pair_film.OrderedPairFiLM.pair_latent`.
        pair_index
            Ordered type-pair index of each edge with shape ``(E,)``.
        edge_hidden_bias
            Per-edge condition bias with shape ``(E, pair_hidden_width)``, or
            ``None`` for a descriptor without charge conditioning.

        Returns
        -------
        PairHeads
            Radial scale and shift with shape ``(E, channels)``, the
            mode-mixing matrices with shape ``(E, channels, radial_modes)``,
            and the ordered spin scale and shift with shape
            ``(E, spin_channels)``. The trailing three are ``None`` when
            their mechanism is disabled.
        """
        if not isinstance(pair_latent, PairHeads):
            pre_activation, base_shift = pair_latent
            if edge_hidden_bias is not None:
                return self.pair_film.heads(
                    xp_take_rows(pre_activation, pair_index) + edge_hidden_bias,
                    xp_take_rows(base_shift, pair_index),
                )
            pair_latent = self.pair_film.heads(pre_activation, base_shift)
        return PairHeads(
            *(
                None if table is None else xp_take_rows(table, pair_index)
                for table in pair_latent
            )
        )

    def supports_autocast(self) -> bool:
        """Spin-conditioned edge features require full precision."""
        return self.spin is None

    def build_edge_features(
        self,
        graph: NeighborGraph,
        atype: Array,
        pair_latent: PairHeads | tuple[Array, Array],
        edge_hidden_bias: Array | None = None,
        conditioned_spin: Array | None = None,
        *,
        dtype: torch.dtype | None = None,
    ) -> tuple[Array, Array, Array, Array | None, Array]:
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
            Complete unconditioned head tables or the ordered-pair state from
            :meth:`~deepmd.dpmodel.descriptor.dpa4c.embedding.pair_film.OrderedPairFiLM.pair_latent`.
        edge_hidden_bias
            Per-edge frame-condition bias with shape
            ``(E, pair_hidden_width)``, or ``None`` for a descriptor without
            charge conditioning.
        conditioned_spin
            Conditioned per-node spin with shape ``(N, 3)``, or
            ``None`` for a spin-free descriptor.
        dtype
            Autocast precision for the spin-free edge network on CUDA.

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
        distance
            Regularized radial distances with shape ``(E,)`` shared by all
            block envelopes. Clamping leaves the edge directions unchanged.
        """
        if dtype is not None and graph.edge_vec.is_cuda:
            if self.supports_autocast():
                with torch.autocast("cuda", dtype=dtype):
                    features = self._edge_features(
                        graph, atype, pair_latent, edge_hidden_bias, conditioned_spin
                    )
                return tuple(
                    None if feature is None else feature.to(graph.edge_vec.dtype)
                    for feature in features
                )
            if self.training:
                warnings.warn(
                    "Spin-conditioned DPA4C uses full precision for training.",
                    stacklevel=2,
                )
        return self._edge_features(
            graph, atype, pair_latent, edge_hidden_bias, conditioned_spin
        )

    def _edge_features(
        self,
        graph: NeighborGraph,
        atype: Array,
        pair_latent: PairHeads | tuple[Array, Array],
        edge_hidden_bias: Array | None,
        conditioned_spin: Array | None,
    ) -> tuple[Array, Array, Array, Array | None, Array]:
        """Evaluate the per-edge terms at the selected working precision."""
        from deepmd.dpmodel.neighbor.local.graph import (
            apply_pair_exclusion,
        )

        # === Step 1. Merge graph and descriptor-level exclusion masks ===
        graph = apply_pair_exclusion(graph, atype, self.emask)
        xp = array_api_compat.array_namespace(graph.edge_vec)
        src, dst = graph.edge_index[0], graph.edge_index[1]
        center_type = xp_take_rows(atype, dst)
        neighbor_type = xp_take_rows(atype, src)

        # === Step 2. Build regularized distances and directions ===
        # The squared regularizer is smaller than the least positive float16
        # value. Normalize in geometry precision even on guard and coincident edges.
        dtype = get_xp_precision(xp, self.precision)
        edge_vec = xp.astype(
            graph.edge_vec, get_xp_precision(xp, self.geometry_precision), copy=False
        )
        distance_squared = xp.sum(edge_vec * edge_vec, axis=-1, keepdims=True)
        distance = xp.sqrt(distance_squared + self._EPS * self._EPS)
        direction = xp.astype(edge_vec / distance, dtype, copy=False)
        real_type = (center_type < self.ntypes) & (neighbor_type < self.ntypes)
        edge_mask = graph.edge_mask & real_type
        mask = xp.astype(edge_mask[:, None], dtype)

        # === Step 3. Evaluate the shared DPA4 radial representation ===
        # The radial basis and all envelopes read the clamped distance.
        # Angular features and spin projections retain the bond direction.
        if self.contact_clamp is not None:
            distance = self.contact_clamp(distance, center_type, neighbor_type)
        envelope = xp.astype(self.edge_envelope(distance), dtype, copy=False) * mask
        radial_basis = xp.astype(self.radial_basis(distance), dtype, copy=False)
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
            build_angular_basis(direction, self.lmax) * mask,
            envelope[:, 0],
            spin_payload,
            distance[:, 0],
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

        The payload contains the squared and fourth-power envelope masses,
        scalar amplitudes, angular moments and optional neighbor spin terms.
        The two divisors follow :class:`DescrptDPA4C`. On-site spin terms
        are appended after division.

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
            division. Only neighbor factors in a contraction are normalized.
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
        from deepmd.tensors.segments import (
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
        from deepmd.tensors.segments import (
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
        normalize: bool,
    ) -> Array:
        """Assemble node features, apply the fixed calibration and gate the spin.

        Parameters
        ----------
        moments
            Flat degree-wise moments with shape ``(N, S)``.
        center_type_embedding
            Center type embeddings with shape ``(N, channels)``.
        divisors
            The two moment divisors with shape ``(N, 2)``.
        normalize
            Use the stored shift and scale. During calibration every block
            uses the identity transform and the same learned spin gate.

        Returns
        -------
        Array
            Descriptor with shape ``(N, get_dim_out())``.
        """
        xp = array_api_compat.array_namespace(moments)
        device = moments.device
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
        blocks.extend([divisors, center_type_embedding])
        descriptor = xp.concat(blocks, axis=-1)
        if normalize:
            mean = xp_asarray_nodetach(xp, self.mean, device=device)
            stddev = xp_asarray_nodetach(xp, self.stddev, device=device)
            descriptor = (descriptor - mean[None, :]) / stddev[None, :]
        if self.spin is None:
            return descriptor

        # A closed gate must zero the spin features even for nonzero shifts.
        # Compression folds this factor into the same columns of the inverse
        # standard deviation.
        gate = xp.astype(
            xp_asarray_nodetach(xp, self.spin.spin_gate[...], device=device),
            descriptor.dtype,
        )
        spin_block = self.spin_output_slice()
        return xp.concat(
            [
                descriptor[:, : spin_block.start],
                descriptor[:, spin_block] * gate,
                descriptor[:, spin_block.stop :],
            ],
            axis=-1,
        )

    # === Parameter sharing and statistics ===

    def validate_sharing(self, base_class: Any, shared_level: int) -> None:
        """Check the layout before collecting or merging task statistics."""
        if self.__class__ != base_class.__class__:
            raise TypeError("Only DPA4C descriptors can share parameters.")
        signature = self.structure_signature()
        base_signature = base_class.structure_signature()
        mismatches = [
            f"{key} (got {value!r} and {base_signature[key]!r})"
            for key, value in signature.items()
            if value != base_signature[key]
        ]
        if mismatches:
            raise ValueError(
                f"DPA4C sharing requires matching {', '.join(mismatches)}."
            )
        if shared_level != 0:
            raise NotImplementedError("DPA4C supports only shared_level=0.")

    def share_params(
        self,
        base_class: Any,
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Bind learned layers while retaining each task's output calibration.

        Output shifts and scales depend on the sampled environments and
        exclusions. The neighborhood density floor and elemental spin
        references pool observations across tasks sharing the layers.

        Parameters
        ----------
        base_class
            DPA4C descriptor that owns the shared parameters.
        shared_level
            Sharing level. DPA4C supports only level ``0``, which shares all
            descriptor parameters.
        model_prob
            Weight of this task's observations relative to the first sampled
            task, or ``None`` when this task starts the weighted accumulation.
        resume
            Use the pooled statistics recorded in a restored checkpoint.
        """
        self.validate_sharing(base_class, shared_level)
        self.bind_calibration_parameters(base_class)
        if self.spin is not None:
            if not resume and self._spin_moments is not None:
                moments = base_class._spin_moments
                base_class._set_spin_moments(
                    self._spin_moments
                    if moments is None
                    else merge_statistic(moments, self._spin_moments, model_prob)
                )
            set_buffer(self.spin, "spin_reference", base_class.spin.spin_reference)
        if self.density_floor > 0.0:
            from deepmd.dpmodel.stats.envelope import (
                merge_envelope_mass,
            )

            if not resume:
                merge_envelope_mass(base_class, self, model_prob)
            set_buffer(self, "envelope_mass", base_class.envelope_mass)
            self.envelope_count = base_class.envelope_count

    def bind_calibration_parameters(self, source: DescrptDPA4C) -> None:
        """Share feature weights without transferring calibrated or folded state."""
        if self.compress or source.compress:
            raise RuntimeError(
                "Compressed DPA4C snapshots cannot participate in parameter sharing."
            )
        share_parameters(self, source)

    def structure_signature(self) -> dict[str, Any]:
        """Return the settings that determine the meaning of shared weights.

        Both the magnetic type mask and the spin mode govern shared layers.
        Each task retains its own fallback charge state, pair exclusions
        and measured contact edges. The density floor must agree because
        the tasks pool their envelope masses.
        """
        return {
            "rcut": self.block_rcut,
            "ntypes": self.ntypes,
            "channels": self.channels,
            "lmax": self.lmax,
            "basis_type": self.basis_type,
            "n_radial": self.n_radial,
            "radial_modes": self.radial_modes,
            "trainable": self.trainable,
            "type_map": self.type_map,
            "use_spin": self.use_spin,
            "spin_mode": self.spin_mode,
            "swiglu_width_multiple": self.swiglu_width_multiple,
            "add_chg_spin_ebd": self.add_chg_spin_ebd,
            "density_floor": self.density_floor,
            "degree_channels": self.degree_channels,
            "precision": self.precision,
            "pair_film": self.pair_film.structure_signature(),
        }

    def validate_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Check the element selection before any model component changes."""
        if type_map != self.type_map:
            self._type_selection(type_map)

    def _type_selection(self, type_map: list[str]) -> type_tables.TypeSelection:
        if self.compress:
            raise ValueError("Change the DPA4C type map before compression.")
        return type_tables.TypeSelection(self.type_map, type_map)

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
        selection = self._type_selection(type_map)
        type_tables.remap_descriptor_types(self, selection)
        self.pair_film.remap_types(selection)
        if self.spin is not None:
            self.spin.remap_types(selection)
            if self._spin_moments is not None:
                self._spin_moments = self._spin_moments[selection.padded]

    @torch.inference_mode(False)
    @torch.no_grad()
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
        storage_dtype = np.dtype(PRECISION_DICT[self.precision])
        with np.errstate(
            divide="ignore",
            invalid="ignore",
            over="ignore",
            under="ignore",
        ):
            stored_mean = np.asarray(to_numpy_array(mean), dtype=storage_dtype)
            stored_stddev = np.asarray(to_numpy_array(stddev), dtype=storage_dtype)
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
                "DPA4C output means are not representable "
                f"in {storage_dtype.name} at output indices "
                f"{np.array2string(np.flatnonzero(invalid_mean), threshold=16)}"
            )
        if np.any(invalid_scale):
            raise ValueError(
                "DPA4C output scales must be "
                f"positive, finite, and invertible in {storage_dtype.name} "
                "at output indices "
                f"{np.array2string(np.flatnonzero(invalid_scale), threshold=16)}"
            )
        xp = array_api_compat.array_namespace(self.stddev)
        device = array_api_compat.device(self.stddev)
        self.mean[...] = xp_asarray_nodetach(
            xp, stored_mean, dtype=self.mean.dtype, device=device
        )
        self.stddev[...] = xp_asarray_nodetach(
            xp, stored_stddev, dtype=self.stddev.dtype, device=device
        )

        if self.compress:
            from deepmd.execution.kernels.dpa4c.tables import (
                output_calibration,
            )

            mu, inv_std = output_calibration(self, self.compress_output_mean.device)
            set_buffer(self, "compress_output_mean", mu)
            set_buffer(self, "compress_output_inv_std", inv_std)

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

    @torch.no_grad()
    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: StatCache | None = None,
    ) -> None:
        """Calibrate polynomial output families against the type-embedding RMS.

        The calibration is a fixed initialization preconditioner. Every
        geometric coordinate is measured independently, while the center type
        tail is left unchanged. No sample-dependent normalization is evaluated
        during training or inference.

        Each block uses the identity output transform during measurement.
        At initialization the output maps of every attention block are zero,
        so each block reproduces the first block's moments independently of
        the calibration.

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
        from deepmd.dpmodel.stats.envelope import (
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

        # Relative floors enter the moments being measured, so their
        # envelope mass must be available before the graph evaluation.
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

        if (
            (self.spin is not None or self.density_floor > 0.0)
            and isinstance(merged, StatSampler)
            and merged.after_merge is not None
        ):
            merged.after_merge.append(partial(self._calibrate_outputs, sampled))
        else:
            self._calibrate_outputs(sampled)

    @staticmethod
    def _promote_record_precision(record: Any, precision: str) -> Any:
        """Rewrite module precision fields in a serialized descriptor record."""
        if isinstance(record, dict):
            return {
                key: precision
                if key == "precision"
                else DescrptDPA4C._promote_record_precision(value, precision)
                for key, value in record.items()
            }
        if isinstance(record, list):
            return [
                DescrptDPA4C._promote_record_precision(item, precision)
                for item in record
            ]
        return record

    def _calibrate_outputs(self, sampled: list[dict]) -> None:
        """Measure each task with the input statistics used for training."""
        # Evaluate half-precision descriptors in geometry precision (float32) so
        # symmetry cancellation and small divisor variations are not obscured by
        # half-precision rounding while retaining the exact stored weights.
        evaluator = self
        if self.precision != self.geometry_precision:
            evaluator = type(self).deserialize(
                self._promote_record_precision(
                    self.serialize(), self.geometry_precision
                )
            )
            evaluator.to(device=self.stddev.device)

        type_table = evaluator.type_embedding()
        # The weights are fixed within a calibration pass. A frame condition
        # enters after the first projection, so only that route needs live heads.
        pair_tables = (
            evaluator.pair_film(type_table)
            if evaluator.charge_spin_embedding is None
            else evaluator.pair_film.pair_latent(type_table)
        )
        storage_dtype = np.dtype(PRECISION_DICT[self.precision])
        geometry_dtype = np.dtype(PRECISION_DICT[self.geometry_precision])
        # Accommodate radial-slope and degree-lmax amplification of floating-point
        # rounding while remaining orders of magnitude below physical variation.
        rel_tol = 64.0 * precision_eps(geometry_dtype)
        accumulator = evaluator.readout.calibration_accumulator()
        frames = (
            evaluator._evaluate_calibration_frame(
                frame, type_table, pair_tables, accumulator
            )
            for system in sampled
            for frame in evaluator._calibration_frames(system)
        )
        calibration = output_calibration(
            frames,
            evaluator.spin_output_slice(),
            to_numpy_array(type_table)[: evaluator.ntypes],
            self._STAT_EPS,
            geometric_bounds=partial(accumulator.bounds, self._STAT_EPS, rel_tol),
            mass_rel_tol=rel_tol,
            storage_dtype=storage_dtype,
        )
        if calibration is not None:
            self.set_stat_mean_and_stddev(*calibration)

    def _evaluate_calibration_frame(
        self,
        frame: dict,
        type_table: Array,
        pair_tables: PairHeads | tuple[Array, Array],
        accumulator: Any = None,
    ) -> np.ndarray:
        """Evaluate one calibration frame and return a ``(N, total_dim)`` NumPy array."""
        from deepmd.dpmodel.neighbor.local.dense import (
            dense_graph,
        )
        from deepmd.dpmodel.neighbor.local.graph import (
            apply_pair_exclusion,
        )

        xp = array_api_compat.array_namespace(type_table)
        device = array_api_compat.device(type_table)
        geometry_dtype = get_xp_precision(xp, self.geometry_precision)
        # Construct relative edge vectors in float64 before casting to geometry
        # precision so global coordinate translations cancel cleanly.
        coord = xp_asarray_nodetach(xp, frame["coord"], dtype=xp.float64, device=device)
        atype = xp_asarray_nodetach(xp, frame["atype"], device=device)
        box = (
            None
            if frame["box"] is None
            else xp_asarray_nodetach(xp, frame["box"], dtype=xp.float64, device=device)
        )
        spin = (
            None
            if frame["spin"] is None
            else xp_asarray_nodetach(
                xp, frame["spin"], dtype=geometry_dtype, device=device
            )
        )
        charge_spin = (
            None
            if frame["charge_spin"] is None
            else xp_asarray_nodetach(
                xp, frame["charge_spin"], dtype=type_table.dtype, device=device
            )
        )
        graph = apply_pair_exclusion(
            dense_graph(coord, atype, box, self.get_rcut()),
            xp.reshape(atype, (-1,)),
            frame["pair_excl"],
        )
        if graph.edge_vec.dtype != geometry_dtype:
            graph = dataclasses.replace(
                graph,
                edge_vec=xp.astype(graph.edge_vec, geometry_dtype),
            )
        descriptor, _, _ = self._evaluate_graph(
            graph,
            xp.reshape(atype, (-1,)),
            type_table,
            spin=None if spin is None else xp.reshape(spin, (-1, 3)),
            charge_spin=self.require_charge_spin(charge_spin, 1, graph.edge_vec),
            normalize=False,
            pair_tables=pair_tables,
            calibration_observer=accumulator,
        )
        return to_numpy_array(descriptor)

    def _sampled_atoms(
        self, system: dict
    ) -> Iterator[tuple[slice, slice | np.ndarray, np.ndarray, np.ndarray | None]]:
        """Select nonempty frames and real atoms for both calibration passes.

        Each result contains the original frame and atom indices followed by
        the selected types and magnetic moments, with the frame axis intact.
        The model-facing spin takes precedence when both packings are present.
        """
        atype = to_numpy_array(system["atype"])
        nframes = atype.shape[0] if atype.ndim > 1 else system["coord"].shape[0]
        if not nframes:
            return
        atype = atype.reshape(nframes, -1)
        spin = None
        if self.spin is not None:
            raw_spin = (
                system["model_spin"]
                if "model_spin" in system
                else (
                    system.get("spin") if bool(system.get("find_spin", True)) else None
                )
            )
            moments = self.require_spin(raw_spin)
            spin = to_numpy_array(moments).reshape(nframes, -1, 3)

        for row, keep in sampled_rows(atype):
            yield row, keep, atype[row, keep], None if spin is None else spin[row, keep]

    def _calibration_frames(self, system: dict) -> Iterator[dict]:
        """Attach geometry, model exclusions and frame conditions to sampled atoms."""
        coord = to_numpy_array(system["coord"])
        nframes = coord.shape[0]
        if not nframes:
            return
        coord = coord.reshape(nframes, -1, 3)
        box = system.get("box")
        if box is not None:
            box = to_numpy_array(box).reshape(nframes, -1)
        charge_spin = (
            system.get("charge_spin")
            if self.add_chg_spin_ebd and bool(system.get("find_charge_spin", True))
            else None
        )
        if charge_spin is not None:
            charge_spin = bind_model_charge_spin(
                self, nframes, to_numpy_array(charge_spin)
            )

        # Model exclusions constrain graph construction. Descriptor exclusions
        # apply separately when the edge amplitudes are evaluated.
        exclusions = system.get("pair_exclude_types")
        pair_excl = (
            PairExclusions(self.ntypes, exclusions, like=self.stddev)
            if exclusions is not None and len(exclusions)
            else None
        )
        for row, keep, atype, spin in self._sampled_atoms(system):
            yield {
                "coord": coord[row, keep],
                "atype": atype,
                "pair_excl": pair_excl,
                "box": None if box is None else box[row],
                "spin": spin,
                "charge_spin": None if charge_spin is None else charge_spin[row],
            }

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
            (atype, spin, weight)
            for descriptor, data, weight in active
            for system in data
            for _, _, atype, spin in descriptor._sampled_atoms(system)
        )
        shared._set_spin_moments(spin_moments(shared.ntypes, frames))

    def _set_spin_moments(self, moments: np.ndarray) -> None:
        """Normalize each element by its root-mean-square magnetic moment.

        Spin invariants are quadratic and quartic in the moment. A single
        scale per element keeps the rescaling linear in the input and
        preserves smoothness. Pool counts and squared magnitudes before
        taking the root. Unit references for unseen and zero-moment types
        must never contribute as observations to another task.
        """
        self._spin_moments = moments
        count, square_sum = moments.T
        reference = np.ones(self.ntypes + 1, dtype=np.float64)
        observed = (count > 0.0) & (square_sum > count * self._STAT_EPS)
        reference[observed] = np.sqrt(square_sum[observed] / count[observed])
        self.spin.set_spin_reference(reference)

    # === Serialization and neighbor statistics ===

    def serialize(self) -> dict:
        """Serialize the descriptor.

        Returns
        -------
        dict
            Versioned descriptor configuration, nested DPA4 components, and
            interface statistics.
        """
        extra_options: dict[str, Any] = {}
        version = 5
        if self.swiglu_width_multiple != 8:
            extra_options["swiglu_width_multiple"] = self.swiglu_width_multiple
            version = 6
        if self._custom_degree_channels:
            extra_options["degree_channels"] = list(self.degree_channels)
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
            "precision": self.precision,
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
    @torch.inference_mode(False)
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
            clamp = ContactClamp.deserialize(contact_clamp)
            if clamp.type_map != obj.contact_clamp.type_map:
                raise ValueError(
                    "DPA4C contact_clamp must match the descriptor type_map."
                )
            obj.contact_clamp = clamp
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
                basis = radial.RadialBasis.deserialize(record, trainable=obj.trainable)
                # Format 1 can disable the envelope independently of its
                # exponent. Compare the effective basis after decoding.
                for field in ("basis_type", "rcut", "n_radial", "exponent"):
                    if getattr(basis, field) != getattr(module, field):
                        raise ValueError(
                            f"DPA4C radial_basis has inconsistent {field}."
                        )
                obj.radial_basis = basis
            elif name in ("radial_embedding", "radial_mode_head"):
                setattr(obj, name, deserialize_projection(module, record, name))
            elif module is not None:
                setattr(obj, name, type(module).deserialize(record))
        obj.pair_film.check_type_count(obj.ntypes)
        if obj.spin is not None and (
            obj.spin.use_spin != obj.use_spin
            or obj.spin.spin_mode != obj.spin_mode
            or obj.spin.degree_channels != obj.degree_channels
        ):
            raise ValueError(
                "DPA4C spin_channels must match use_spin, spin_mode and degree_channels."
            )
        if len(attentions) != len(obj.attentions):
            raise ValueError(
                f"Serialized descriptor holds {len(attentions)} further "
                f"blocks, but `n_blocks` = {len(obj.attentions) + 1} needs "
                f"{len(obj.attentions)}."
            )
        obj.attentions = ModuleList([BlockAttention.deserialize(r) for r in attentions])
        obj.set_stat_mean_and_stddev(
            variables["mean"],
            variables["stddev"],
        )
        if obj.density_floor > 0.0:
            set_buffer(
                obj,
                "envelope_mass",
                checked_envelope_mass(
                    variables["envelope_mass"],
                    obj.density_floor,
                    dtype=PRECISION_DICT[obj.precision],
                    size=1,
                ),
            )
        obj._apply_autocast_policy()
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
        """Restore the compressed payload on the descriptor's device."""
        from deepmd.execution.kernels.dpa4c.tables import (
            validate_compression_layout,
        )

        artifacts = self._compression_variables(compression)
        validate_compression_layout(self, artifacts)
        self._set_compression(artifacts)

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

    def response_layers(self, graph: NeighborGraph, atype: Array) -> tuple[Array, ...]:
        """Follow the descriptor's edge exclusions and block cutoffs."""
        return self._response_masks(graph, atype, self.emask, tuple(self.block_rcut))

    def condition_tables(self) -> tuple[Array, ...]:
        embedding = self.charge_spin_embedding
        if embedding is None:
            return ()
        return (
            embedding.charge_embedding.adam_type_embedding,
            embedding.spin_embedding.adam_type_embedding,
        )

    def table_dependencies(self) -> list[tuple[Any, tuple[float, ...], float | None]]:
        """Trace element lookups through subsequent message passing blocks."""
        radii = tuple(reversed(self.block_rcut))
        tables = [(self.type_embedding.adam_type_embedding, radii, None)]
        return tables

    def type_embeddings(
        self, type_map: tuple[str, ...], path: str
    ) -> dict[str, TypeEmbedding]:
        """Expose the element rows used by both centers and ordered pairs."""
        return {path: self.type_embedding.element_features(type_map)}

    def get_type_map(self) -> list[str] | None:
        """Return the ordered atom-type names."""
        return self.type_map

    def spin_output_slice(self) -> slice:
        """Return the contiguous slice of the descriptor occupied by spin features."""
        start = self.readout.get_dim_out()
        width = self.spin.get_dim_out() if self.spin is not None else 0
        return slice(start, start + width)

    def get_dim_out(self) -> int:
        r"""Return the complete invariant descriptor width ``D``.

        The output concatenates geometric invariants, optional spin
        invariants, two normalization divisors and the center-type embedding,
        in that order.

        .. math::

           D &= D_{\mathrm{geo}} + D_{\mathrm{spin}} + 2 + C_0,\\
           D_{\mathrm{geo}} &= C_0
             +\sum_{\ell=1}^{L}\frac{C_\ell(C_\ell+1)}{2}
             +D_{\mathrm{bispectrum}} + K_1K_2.

        The profile ``degree_channels`` gives the widths :math:`C_\ell`,
        either explicitly or from the scalar width and ``lmax``. The
        geometric block contains scalar moments, upper-triangular Grams,
        bispectrum probes of rank :math:`K_\ell` and the projected quartic
        :math:`|Q_b v_a|^2`. The radial mixing rank does not affect the
        output width. The spin width is zero for a spin-free descriptor.

        ``D_bispectrum`` is the sum over allowed O(3)-even degree triples:

        - distinct degrees contribute ``K_l1 * K_l2 * K_l3``;
        - two equal degrees contribute one symmetric pair count
          ``K * (K + 1) // 2`` times the remaining rank;
        - three equal degrees contribute ``K * (K + 1) * (K + 2) // 6``.

        Returns
        -------
        int
            Width of the invariant descriptor consumed by the fitting network.
        """
        return self.spin_output_slice().stop + 2 + self.channels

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

    def calibration_uses_charge_spin(self) -> bool:
        """Calibrating a conditioned descriptor requires consistent frame states."""
        return self.has_chg_spin_ebd()

    def has_chg_spin_ebd(self) -> bool:
        """Return whether a frame charge/spin condition is configured.

        Unlike :meth:`get_dim_chg_spin`, this stays true once the condition is
        folded into the compressed tables, which is what lets a deployment
        rebuild them for another state.
        """
        return self.add_chg_spin_ebd

    def get_dim_chg_spin(self) -> int:
        """Return 2 for a runtime charge and multiplicity pair.

        Return 0 if conditioning is disabled or compression has fixed
        the pair in the model tables.
        """
        return 0 if self.compress or not self.add_chg_spin_ebd else CHARGE_STATE_WIDTH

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

    def supports_full_neighbors(self) -> bool:
        """The graph retains every neighbor inside the cutoff."""
        return True

    def supports_graph_vacuum(self) -> bool:
        """Isolated references use the graph core without a dense sel capacity."""
        return True

    def supports_long_range(self) -> bool:
        """DPA4C is validated for public long-range energy models."""
        return True

    def graph_edge_dtype(self) -> str:
        """Return the edge-geometry dtype accepted by graph deployment.

        Returns
        -------
        str
            ``"float32"`` for compressed float32 inference, otherwise
            ``"float64"``.
        """
        return "float32" if self.compress and self.precision == "float32" else "float64"

    @property
    def exclude_types(self) -> list[tuple[int, int]]:
        """Return the descriptor exclusions in the order of the input."""
        return self.emask.input_pairs

    def reinit_exclude(
        self,
        exclude_types: list[tuple[int, int]] | None = None,
    ) -> None:
        """Rebuild the symmetric type-pair exclusion mask."""
        self.emask.reinit(self.ntypes, () if exclude_types is None else exclude_types)

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        """Mark the first radial projection as a sparse-input layer."""
        for parameter in self.radial_embedding.layers[0].parameters():
            yield parameter, "sparse"

    def _apply_autocast_policy(self) -> None:
        """Let the layers inside the autocast region emit reduced precision.

        ``NativeLayer`` restores the dtype of its input after the affine map,
        which would undo autocast at every layer of the radial network. Only
        the radial trunk and the mode head sit inside the region, so only they
        are opted out of that restoration. The per-call precision policy
        selects whether autocast is active.
        """
        enabled = self.spin is None
        for layer in self.radial_embedding.layers:
            layer.autocast_output = enabled
        if self.radial_mode_head is not None:
            self.radial_mode_head.autocast_output = enabled

    def _refresh_compression_tables(
        self, module: torch.nn.Module, incompatible_keys: Any
    ) -> None:
        """Rebuild derived tables after loading all of the descriptor's children."""
        if self.compress:
            self._cache_compression_tables()

    def _cache_compression_tables(self) -> None:
        """Derive operator scalars and contact edges from the current snapshot."""
        from deepmd.execution.kernels.dpa4c.tables import (
            contact_edges_input,
        )

        self._compression_scalars = (
            *self.compress_info.detach().cpu().tolist(),
            0.0 if self.contact_clamp is None else float(self.contact_clamp.inner),
        )
        with torch.inference_mode(False), torch.no_grad():
            set_buffer(
                self,
                "compress_contact_edges",
                contact_edges_input(self),
                persistent=False,
            )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if self.compress:
            from deepmd.execution.kernels.dpa4c.tables import (
                validate_compression_layout,
            )

            validate_compression_layout(self, state_dict, prefix + "compress_")
            # Without snapshot metadata the configured condition must match
            # the tables. It cannot be inferred from a learned projection.
            if "default_chg_spin" in local_metadata:
                self.default_chg_spin = validate_charge_state(
                    local_metadata["default_chg_spin"]
                )
        # The angular reduction uses broadcasting and needs no stored gather
        # indices. Accept checkpoints containing these derived tables.
        for name in ("angular_channel_index", "angular_harmonic_index"):
            state_dict.pop(prefix + name, None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, *args, **kwargs
        )
        # The CPU kernel prepares these immutable tables once per storage.
        # A state load normally copies into their existing storage; assign=True
        # can also restore aliases of it. Rebind after loading so either path
        # starts a new snapshot, without consulting tensor version counters.
        # Do not create inference tensors here: a later ordinary load must
        # still be able to copy into the buffers.
        with torch.inference_mode(False), torch.no_grad():
            for name in ("compress_data", "compress_pair_film", "compress_pair_mixing"):
                value = getattr(self, name, None)
                if prefix + name in state_dict and value is not None:
                    set_buffer(self, name, value.clone())

    def _set_compression(
        self,
        artifacts: Mapping[str, torch.Tensor | np.ndarray],
    ) -> None:
        """Bind the snapshot and derive operator constants from its tables.

        Table metadata retains the cutoff and stride in double precision.
        Operator scalars and contact edges are reconstructed on load and
        omitted from the state dictionary.
        """
        device = self.stddev.device
        for name in self._COMPRESSION_BUFFER_NAMES:
            dtype = self._COMPRESSION_BUFFER_DTYPES.get(name, torch.float32)
            value = artifacts[name]
            # A restored table owns its storage, including empty optional
            # tables. An empty NumPy view can have a non-null storage address
            # and a null tensor address, which invalidates archive offsets.
            if isinstance(value, torch.Tensor):
                value = value.to(device=device, dtype=dtype)
            else:
                value = torch.tensor(value, device=device, dtype=dtype)
            set_buffer(self, f"compress_{name}", value.contiguous())
        self._cache_compression_tables()
        self.compress = True
        self.eval().requires_grad_(False)
        if self.charge_spin_embedding is not None:
            self.register_state_dict_post_hook(self._save_charge_state)

    @staticmethod
    def _save_charge_state(
        module: DescrptDPA4C,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
    ) -> None:
        """Keep the condition for untabulated features with the folded tables."""
        local_metadata["default_chg_spin"] = tuple(module.default_chg_spin)

    def charge_state_constants(self) -> tuple[torch.Tensor, ...]:
        """Return the folded constants in the order produced by the charge encoder."""
        if not self.compress or self.charge_spin_embedding is None:
            return ()
        from deepmd.execution.kernels.dpa4c.tables import (
            CHARGE_STATE_ARTIFACTS,
        )

        return tuple(
            getattr(self, f"compress_{name}") for name in CHARGE_STATE_ARTIFACTS
        )

    def rebuild_charge_state(
        self, charge_spin: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Compute the tables in charge_state_constants order on the target device."""
        from deepmd.execution.kernels.dpa4c.tables import (
            CHARGE_STATE_ARTIFACTS,
            charge_state_artifacts,
        )

        artifacts = charge_state_artifacts(self, charge_spin)
        return tuple(artifacts[name] for name in CHARGE_STATE_ARTIFACTS)

    @torch.inference_mode(False)
    @torch.no_grad()
    def apply_charge_state(self, charge_spin: Any) -> None:
        """Rebuild the four charge-dependent tables when the frame condition changes.

        Each update evaluates all ``(T + 1) ** 2`` ordered type pairs. The
        radial table, readout projections, angular couplings, per-type spin
        scalars and output calibration remain unchanged.

        The PyTorch state dictionary stores the condition in module metadata.
        Preserve this metadata or use ``serialize`` when transferring a snapshot
        across conditions. Bare tensors require a matching default condition.

        Parameters
        ----------
        charge_spin
            Frame condition ``[charge, multiplicity]``.

        Raises
        ------
        RuntimeError
            If the descriptor is not a compressed snapshot, or carries no
            charge conditioning.
        """
        if not self.compress:
            raise RuntimeError(
                "For an uncompressed DPA4C model with charge conditioning, "
                "pass `charge_spin` to the forward call."
            )
        if self.charge_spin_embedding is None:
            raise RuntimeError(
                "This DPA4C was not built with `add_chg_spin_ebd`, so it has "
                "no charge state to apply."
            )
        from deepmd.execution.kernels.dpa4c.tables import (
            build_charge_state_artifacts,
        )

        state, artifacts = build_charge_state_artifacts(self, charge_spin)
        for name, value in artifacts.items():
            set_buffer(self, f"compress_{name}", value)
        self.default_chg_spin = state

    def train(self, mode: bool = True) -> DescrptDPA4C:
        """Set training mode while preserving compression immutability."""
        if mode and self.compress:
            raise RuntimeError(
                "A compressed DPA4C descriptor is an immutable inference "
                "snapshot and cannot re-enter training mode."
            )
        return super().train(mode)

    def compression_needs_min_nbor_dist(self) -> bool:
        """The radial table spans the full interval from zero to the cutoff."""
        return False

    def tabulated_functions(self) -> Iterator[dict]:
        """Identify the uniform radial spline and the physical cutoff in Å."""
        stride, end, cutoff, _, _ = self._compression_scalars[:5]
        yield {
            "buffer": "compress_data",
            "function": "radial_basis",
            "grid": {"start": 0.0, "end": end, "stride": stride, "unit": "Å"},
            "cutoff": cutoff,
        }

    def validate_compression(self) -> None:
        """Check the descriptor profile and charge state before building tables."""
        from deepmd.execution.kernels.dpa4c.tables import (
            compression_ineligibility_reason,
        )

        reason = compression_ineligibility_reason(self)
        if reason is not None:
            raise CompressionUnavailable(reason)

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 1.0,
        table_stride_1: float = 0.002,
        table_stride_2: float = 0.002,
        check_frequency: int = -1,
    ) -> None:
        """Tabulate the radial basis from zero to the cutoff.

        The uniform spline spacing is ``table_stride_1`` in Å. A
        charge-conditioned descriptor requires ``default_chg_spin``. The
        snapshot folds this state into its type and pair tables. Use
        :meth:`apply_charge_state` to select a different condition.
        """
        super().enable_compression(
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def _prepare_compression(self, settings: CompressionSettings) -> Callable[[], None]:
        from deepmd.execution.kernels.dpa4c.tables import (
            build_compression_artifacts,
        )

        return partial(
            self._freeze_compression,
            build_compression_artifacts(self, settings.stride_1),
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def _freeze_compression(self, artifacts: dict[str, torch.Tensor]) -> None:
        # Untabulated features and charge updates must read the same weights
        # and pooled calibration as the tables, even if a sibling task reloads.
        unshare_parameters(self)
        if self.spin is not None:
            self.spin.spin_reference = self.spin.spin_reference.clone()
        if self.density_floor > 0.0:
            self.envelope_mass = self.envelope_mass.clone()
        self._set_compression(artifacts)
