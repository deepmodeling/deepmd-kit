# SPDX-License-Identifier: LGPL-3.0-or-later
import itertools
from collections.abc import (
    Callable,
)

import array_api_compat

from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    cast_precision,
    get_xp_precision,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
)
from deepmd.dpmodel.descriptor.representation.features import (
    GraphFeatures,
)
from deepmd.dpmodel.descriptor.se.angles import (
    angular_matrix,
    angular_pairs,
    angular_rows,
    has_angular_mean,
)
from deepmd.dpmodel.descriptor.se.embedding import (
    SpeciesSE,
    se_embedding,
    se_graph_env,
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


@BaseDescriptor._register_builtin("se_e3")
class DescrptSeT(SpeciesSE):
    r"""DeepPot-SE constructed from all information (both angular and radial) of atomic
    configurations.

    The embedding takes angles between two neighboring atoms as input.

    The descriptor :math:`\mathcal{D}^i \in \mathbb{R}^{M}` is given by

    .. math::
        \mathcal{D}^i = \sum_{t_j \le t_k} \frac{1}{N_{t_j} N_{t_k}} \sum_{j \in t_j, k \in t_k} \tilde{g}_{jk} \, \mathcal{N}_{t_j, t_k}(\tilde{g}_{jk}),

    where :math:`\tilde{g}_{jk} = \boldsymbol{rr}_j \cdot \boldsymbol{rr}_k` is the dot product
    of the normalized directional vectors from the environment matrix, :math:`N_{t_j}` and
    :math:`N_{t_k}` are the configured capacities of the two neighbor types, and
    :math:`\mathcal{N}_{t_j, t_k}` is their embedding network. Only types with
    positive capacity enter the sum. Each same-type block includes both
    orders of every pair and the diagonal.

    Each vector contains the three directional components of the
    normalized environment matrix row for that neighbor slot.

    Parameters
    ----------
    rcut : float
            Cutoff radius in Å.
    rcut_smth : float
            Distance in Å at which the cutoff switch starts to decrease.
    sel : list[int]
            Neighbor capacity of each species, in type-map order.
    neuron : list[int]
            Widths of the embedding layers.
    resnet_dt : bool
            Include a per-channel residual scale when the layer width is
            unchanged or doubled. The scale follows ``trainable``.
    set_davg_zero : bool
            Set the shift of embedding net input to zero.
    activation_function : str
            Activation function of the embedding network.
    env_protection : float
            Protection parameter to prevent division by zero errors during environment matrix calculations.
    exclude_types : list[list[int]]
            Excluded pairs retain their slots with zero normalized rows.
    precision : str
            Precision of the embedding network parameters.
    trainable : bool
            Whether to train the embedding network weights.
    seed : int, Optional
            Random seed for initializing the network parameters.
    type_map: list[str], Optional
            Element names in type-map order.
    ntypes : int
            The number of species, if given, must equal ``len(sel)``.
    """

    _angular = True

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        sel: list[int],
        neuron: list[int] = [24, 48, 96],
        resnet_dt: bool = False,
        set_davg_zero: bool = False,
        activation_function: str = "tanh",
        env_protection: float = 0.0,
        exclude_types: list[tuple[int, int]] = [],
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        seed: int | list[int] | None = None,
        type_map: list[str] | None = None,
        ntypes: int | None = None,
    ) -> None:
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
            ndim=2,
            components=4,
        )
        # Symmetric neighbor pairs only use the upper triangle. The lower
        # triangle retains its parameter slots, independent of exclusions.
        for first, second in itertools.combinations(range(self.ntypes), 2):
            self.embeddings[second, first].clear()

    def get_dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.neuron[-1]

    def get_rotation_dim(self) -> int:
        """Angular invariants provide no rotation matrix."""
        return 0

    def _pair_scale(self, ti: int, tj: int) -> float:
        """Normalize by the configured pair count, with zero weight for empty blocks."""
        left, right = self.sel[ti], self.sel[tj]
        return 1.0 / left / right if left and right else 0.0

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
        sec = self.sel_cumsum

        ng = self.neuron[-1]
        result = 0
        directions = rr[..., 1:] * xp.astype(keep[..., None], rr.dtype)
        directions = xp.reshape(directions, (nf * nloc, nnei, 3))

        for ti, tj in itertools.combinations_with_replacement(range(self.ntypes), 2):
            left = directions[:, sec[ti] : sec[ti + 1], :]
            right = directions[:, sec[tj] : sec[tj + 1], :]
            # Same-species blocks retain both orientations and the diagonal.
            dot = angular_matrix(left, right)
            values = se_embedding(
                self, (ti, tj), xp.reshape(dot, (-1, 1)), angular=True
            )
            gg = xp.reshape(values, (*dot.shape[:-1], ng))
            total = xp.sum(dot * gg, axis=(1, 2))
            result = result + total * self._pair_scale(ti, tj)
        # nf x nloc x ng
        result = xp.reshape(xp.astype(result, rr.dtype, copy=False), (nf, nloc, ng))
        return result, None, None, None, ww

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: RowExchange | None = None,
        *,
        lookup: Callable = tabulate_points,
    ) -> GraphFeatures:
        """Sum angular embeddings over the species blocks of each center."""
        xp = array_api_compat.array_namespace(graph.edge_vec)
        atype = xp.astype(atype, xp.int64, copy=False)
        has_mean = has_angular_mean(self.davg)
        rows = [
            angular_rows(
                group.dst,
                group.count,
                group.env,
                group.vacant if has_mean else None,
                atype,
                slot=group.slot,
                keep=group.keep,
            )
            for group in se_graph_env(self, graph, atype)
        ]

        # Each unlike-species block occurs once. A same-species block
        # contains both directions and the diagonal. The denominator uses
        # the configured capacities even for partially occupied blocks.
        # Build the data-dependent pair indices before launching any network.
        # Otherwise each subsequent size query waits for the preceding network.
        blocks = [
            (ti, tj, angular_pairs(rows[ti], rows[tj]))
            for ti, tj in itertools.combinations_with_replacement(range(self.ntypes), 2)
        ]
        result = 0
        for ti, tj, pairs in blocks:
            embedding = se_embedding(
                self, (ti, tj), pairs.dot, angular=True, lookup=lookup
            )
            scale = self._pair_scale(ti, tj)
            result = result + pairs.reduce(embedding, atype.shape[0]) * scale
        dtype = get_xp_precision(xp, self.precision)
        return GraphFeatures.for_fitting(xp.astype(result, dtype, copy=False))

    def serialize(self) -> dict:
        """Write the descriptor configuration, weights and normalization."""
        return self._serialize("se_e3")
