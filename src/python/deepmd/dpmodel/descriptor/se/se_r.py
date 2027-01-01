# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import array_api_compat

from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    cast_precision,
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


@BaseDescriptor._register_builtin("se_e2_r")
class DescrptSeR(RadialEmbeddingSE):
    r"""Embed the radial components of the local environment [1]_.

    For atom :math:`i`, let :math:`N_c` be the sum of the neighbor
    capacities in ``sel``. Each slot :math:`j` has a species :math:`t_j`
    and a normalized radial feature :math:`s_{ij}` from
    :class:`~deepmd.dpmodel.neighbor.environment.matrix.EnvMat`. The descriptor is

    .. math::

        \mathcal{D}^i = \frac{1}{5 N_c} \sum_{j=1}^{N_c}
            \mathcal{N}_{t_j}(s_{ij}).

    The sum includes vacant slots. Their raw radial value is zero before
    normalization. An excluded pair receives zero after normalization.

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
    resnet_dt
            Include a per-channel residual scale when the layer width is
            unchanged or doubled. The scale follows ``trainable``.
    trainable
            Whether to train the embedding network weights.
    type_one_side
            Must be ``True``. Each neighbor species has one embedding network.
    exclude_types : list[list[int]]
            Excluded pairs retain their slots with zero normalized rows.
            With a nonzero radial mean, replacing an excluded pair with a vacant
            slot at the cutoff can cause an energy discontinuity.
            The radial network still evaluates its zero input.
    env_protection : float
            Distance offset in the reciprocal radial feature, in Å.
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

    _rescale = 1.0 / 5.0

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        sel: list[int],
        neuron: list[int] = [24, 48, 96],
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
        if not type_one_side:
            raise NotImplementedError("type_one_side == False not implemented")
        if spin is not None:
            raise NotImplementedError("spin is not implemented")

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
            ndim=1,
            components=1,
        )
        self.type_one_side = type_one_side
        self.spin = spin

    def get_dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.neuron[-1]

    def get_rotation_dim(self) -> int:
        """Radial invariants provide no rotation matrix."""
        return 0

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
    ) -> tuple[Array, None, None, None, Array]:
        """Return invariants, three None entries and switches.

        The invariants have shape (nf, nloc, dim_out). Exclusions mask the
        input features and leave the EnvMat switches of shape
        (nf, nloc, nnei, 1) intact.
        """
        xp = array_api_compat.array_namespace(coord_ext)
        del mapping
        # nf x nloc x nnei x 1
        keep_mask = self.emask(nlist, atype_ext)
        rr, _, ww = self.env_mat(
            coord_ext,
            atype_ext,
            nlist,
            self.davg[...],
            self.dstd[...],
            True,
            keep=keep_mask if self.emask.excluded_pair_count else None,
        )
        nf, nloc = rr.shape[:2]
        sec = self.sel_cumsum

        ng = self.neuron[-1]
        xyz_scatter = xp.zeros(
            [nf, nloc, ng],
            dtype=xp.result_type(self.dstd.dtype, xp.float32),
            device=array_api_compat.device(coord_ext),
        )
        rr = xp.astype(rr, self.dstd.dtype, copy=False)
        for tt in range(self.ntypes):
            mm = keep_mask[:, :, sec[tt] : sec[tt + 1]]
            tr = rr[:, :, sec[tt] : sec[tt + 1], :]
            tr = tr * xp.astype(mm[:, :, :, None], tr.dtype)
            gg = se_embedding(self, (tt,), tr)
            # Summing an empty species block preserves its zero gradients.
            # The normalization uses the total slot count across all species.
            xyz_scatter += xp.sum(gg, axis=2, dtype=xyz_scatter.dtype)

        return self._normalize(xyz_scatter), None, None, None, ww

    def _normalize(self, total: Array) -> Array:
        xp = array_api_compat.array_namespace(total)
        return xp.astype(total / self.nnei * self._rescale, self.dstd.dtype, copy=False)

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: RowExchange | None = None,
        *,
        lookup: Callable = tabulate_points,
    ) -> GraphFeatures:
        """Return SE-R invariants on the flat node axis."""
        total = se_graph_sum(self, graph, atype, radial_only=True, lookup=lookup)
        return GraphFeatures.for_fitting(self._normalize(total))

    def serialize(self) -> dict:
        """Write the descriptor configuration, weights and normalization."""
        return self._serialize("se_r")
