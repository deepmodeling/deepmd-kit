# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    cast_precision,
)
from deepmd.dpmodel.descriptor.blocks.normalization import (
    validate_axis_neuron,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
)
from deepmd.dpmodel.descriptor.representation.features import (
    GraphFeatures,
)
from deepmd.dpmodel.descriptor.se.embedding import (
    RadialEmbeddingSE,
    se_embedding,
)
from deepmd.dpmodel.descriptor.se.moments import (
    moment_input,
    se_graph_sum,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.ownership import (
    RowExchange,
)
from deepmd.tensors.array_api import (
    Array,
)


@BaseDescriptor._register_builtin("se_e2_a")
class DescrptSeA(RadialEmbeddingSE):
    r"""Combine radial embeddings with directional environment features [1]_.

    For atom :math:`i`, let :math:`N_c` be the sum of the neighbor
    capacities in ``sel``. The normalized environment matrix
    :math:`\mathcal{R}^i \in \mathbb{R}^{N_c \times 4}` contains one row
    per slot, including vacant slots. See
    :class:`~deepmd.dpmodel.neighbor.environment.matrix.EnvMat` for the radial and
    directional components. Excluded pairs have zero normalized rows.

    The network embeds the radial column into
    :math:`\mathcal{G}^i \in \mathbb{R}^{N_c \times M_1}`. Denote its
    first :math:`M_2` columns by :math:`\mathcal{G}^i_<`. The descriptor
    with shape :math:`M_1 \times M_2` is

    .. math::

        \mathcal{D}^i = \frac{1}{N_c^2}(\mathcal{G}^i)^T
            \mathcal{R}^i(\mathcal{R}^i)^T\mathcal{G}^i_<.

    Parameters
    ----------
    rcut
            Cutoff radius in Å.
    rcut_smth
            Distance in Å at which the cutoff switch starts to decrease.
    sel : list[int]
            Neighbor capacity of each species, in type-map order.
    neuron : list[int]
            Widths of the embedding layers.
    axis_neuron
            Number of leading embedding columns in the invariant projection.
            Use at least one column to retain geometric invariants.
    resnet_dt
            Include a per-channel residual scale when the layer width is
            unchanged or doubled. The scale follows ``trainable``.
    trainable
            Whether to train the embedding network weights.
    type_one_side
            Use one network per neighbor species when true, or one per ordered
            center-neighbor species pair when false.
    exclude_types : list[list[int]]
            Excluded pairs retain their slots with zero normalized rows.
            With a nonzero radial mean, replacing an excluded pair with a vacant
            slot at the cutoff can cause an energy discontinuity.
    env_protection: float
            Protection parameter to prevent division by zero errors during environment matrix calculations.
    set_davg_zero
            Set the shift of embedding net input to zero.
    activation_function
            Activation function of the embedding network.
    precision
            Precision of the embedding network parameters.
    spin
            Must be ``None``.
    type_map: list[str], Optional
            Element names in type-map order.
    ntypes : int
            The number of species, if given, must equal ``len(sel)``.

    References
    ----------
    .. [1] Linfeng Zhang, Jiequn Han, Han Wang, Wissam A. Saidi, Roberto Car, and E. Weinan. 2018.
       End-to-end symmetry preserving inter-atomic potential energy model for finite and extended
       systems. In Proceedings of the 32nd International Conference on Neural Information Processing
       Systems (NIPS'18). Curran Associates Inc., Red Hook, NY, USA, 4441-4451.
    """

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        sel: list[int],
        neuron: list[int] = [24, 48, 96],
        axis_neuron: int = 8,
        resnet_dt: bool = False,
        trainable: bool = True,
        type_one_side: bool = True,
        exclude_types: list[list[int]] = [],
        env_protection: float = 0.0,
        set_davg_zero: bool = False,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        spin: Any | None = None,
        type_map: list[str] | None = None,
        ntypes: int | None = None,
        seed: int | list[int] | None = None,
    ) -> None:
        if spin is not None:
            raise NotImplementedError("spin is not implemented")

        validate_axis_neuron(axis_neuron, neuron[-1], "neuron[-1]")
        super().__init__(
            rcut=rcut,
            rcut_smth=rcut_smth,
            sel=sel,
            ntypes=ntypes,
            neuron=neuron,
            resnet_dt=resnet_dt,
            trainable=trainable,
            exclude_types=exclude_types,
            env_protection=env_protection,
            set_davg_zero=set_davg_zero,
            activation_function=activation_function,
            precision=precision,
            type_map=type_map,
            seed=seed,
            ndim=1 if type_one_side else 2,
            components=4,
        )
        self.axis_neuron = axis_neuron
        self.type_one_side = type_one_side
        self.spin = spin

    def get_dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.neuron[-1] * self.axis_neuron

    @cast_precision
    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        comm_dict: RowExchange | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[Array, Array, None, None, Array]:
        """Return invariants, a rotation basis, two None entries and switches.

        The invariants have shape (nf, nloc, dim_out) and the basis has
        shape (nf, nloc, dim_emb, 3). Exclusions mask the input features
        and leave the EnvMat switches of shape (nf, nloc, nnei, 1) intact.
        """
        del mapping
        xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
        # nf x nloc x nnei x 4
        keep = self.emask(nlist, atype_ext)
        rr, _, ww = self.env_mat(
            coord_ext,
            atype_ext,
            nlist,
            self.davg[...],
            self.dstd[...],
            keep=keep if self.emask.excluded_pair_count else None,
        )
        nf, nloc, nnei, _ = rr.shape
        # Each row represents a center, including when the type order differs
        # between frames. Neighbor columns are already grouped by species.
        rr = rr * xp.astype(keep[..., None], rr.dtype)
        rr = xp.reshape(xp.astype(rr, self.dstd.dtype), (nf * nloc, nnei, 4))
        if self.type_one_side:
            gr = self._project(rr, None)
        else:
            centers = xp.reshape(atype_ext[:, :nloc], (nf * nloc,))
            gr = self._project_by_center(rr, centers)
        descriptor, rot_mat = self._contract(gr, (nf, nloc))
        return descriptor, rot_mat, None, None, ww

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: RowExchange | None = None,
        *,
        lookup: Callable = tabulate_points,
    ) -> GraphFeatures:
        """Return SE-A invariants and rotation matrices on the flat node axis."""
        gr = se_graph_sum(self, graph, atype, radial_only=False, lookup=lookup)
        descriptor, rot_mat = self._contract(gr, atype.shape)
        return GraphFeatures.for_fitting(descriptor, rot_mat)

    def _contract(self, gr: Array, node_shape: tuple[int, ...]) -> tuple[Array, Array]:
        """Form invariants and rotation matrices from the sum of GᵀR."""
        xp = array_api_compat.array_namespace(gr)
        gr = xp.reshape(gr, (*node_shape, self.neuron[-1], 4)) / self.nnei
        # Contract the four environment components to form the invariant
        # descriptor, retaining the spatial components for the rotation matrix.
        gr1 = gr[..., : self.axis_neuron, :]
        grrg = xp.matmul(gr, xp.matrix_transpose(gr1))
        grrg = xp.reshape(grrg, (*node_shape, self.get_dim_out()))
        dtype = self.dstd.dtype
        return xp.astype(grrg, dtype, copy=False), xp.astype(
            gr[..., 1:], dtype, copy=False
        )

    def _project_by_center(self, rr: Array, centers: Array) -> Array:
        """Select the embedding for each center without reading device counts."""
        xp = array_api_compat.array_namespace(rr)
        gr = xp.zeros(
            (rr.shape[0], self.neuron[-1], 4),
            dtype=xp.result_type(rr.dtype, xp.float32),
            device=array_api_compat.device(rr),
        )
        for ti in range(self.ntypes):
            if isinstance(rr, np.ndarray):
                # Host arrays can select just the matching rows for each net.
                rows = np.flatnonzero(centers == ti)
                if rows.size:
                    gr[rows] = self._project(rr[rows], ti)
            else:
                # Compiled arrays require a fixed row axis even for an absent
                # species. Each center contributes through exactly one network.
                gr = xp.where((centers == ti)[:, None, None], self._project(rr, ti), gr)
        return gr

    def _project(self, rr: Array, center: int | None) -> Array:
        """Accumulate G^T R over neighbor species for a fixed center network."""
        xp = array_api_compat.array_namespace(rr)
        ng = self.neuron[-1]
        gr = xp.zeros(
            (rr.shape[0], ng, 4),
            dtype=xp.result_type(rr.dtype, xp.float32),
            device=array_api_compat.device(rr),
        )
        sec = self.sel_cumsum
        for tt in range(self.ntypes):
            tr = rr[:, sec[tt] : sec[tt + 1], :]
            ss = tr[..., :1]
            key = (tt,) if center is None else (center, tt)
            gg = se_embedding(self, key, ss)
            gr += xp.matmul(xp.matrix_transpose(moment_input(gg)), moment_input(tr))
        return gr

    def structure_signature(self) -> dict:
        """Include the width of the invariant projection."""
        return {**super().structure_signature(), "axis_neuron": self.axis_neuron}

    def serialize(self) -> dict:
        """Write the descriptor configuration, weights and normalization."""
        return self._serialize("se_e2_a")
