# SPDX-License-Identifier: LGPL-3.0-or-later
import itertools
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.common import (
    cast_precision,
    get_xp_precision,
    to_numpy_array,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)

from .base_descriptor import (
    BaseDescriptor,
)
from .features import (
    GraphFeatures,
)
from .se import (
    SpeciesSE,
    se_embedding,
    se_graph_env,
    se_tables,
)
from .se_angular import (
    angular_pairs,
    angular_rows,
    has_angular_mean,
)


@BaseDescriptor.register("se_e3")
class DescrptSeT(SpeciesSE):
    r"""DeepPot-SE constructed from all information (both angular and radial) of atomic
    configurations.

    The embedding takes angles between two neighboring atoms as input.

    The descriptor :math:`\mathcal{D}^i \in \mathbb{R}^{M}` is given by

    .. math::
        \mathcal{D}^i = \sum_{t_j \le t_k} \frac{1}{N_{t_j} N_{t_k}} \sum_{j \in t_j, k \in t_k} \tilde{g}_{jk} \, \mathcal{N}_{t_j, t_k}(\tilde{g}_{jk}),

    where :math:`\tilde{g}_{jk} = \boldsymbol{rr}_j \cdot \boldsymbol{rr}_k` is the dot product
    of the smoothed directional vectors from the environment matrix, :math:`N_{t_j}` and
    :math:`N_{t_k}` are the configured capacities of the two neighbor types, and
    :math:`\mathcal{N}_{t_j, t_k}` is their embedding network. Only types with
    positive capacity enter the sum. Each same-type block includes both
    orders of every pair and the diagonal.

    The smoothed directional vector :math:`\boldsymbol{rr}_j` is computed as:

    .. math::
        \boldsymbol{rr}_j = s(r_{ji}) \frac{\boldsymbol{R}_j - \boldsymbol{R}_i}{r_{ji}},

    where :math:`s(r)` is the switching function.

    Parameters
    ----------
    rcut : float
            The cut-off radius
    rcut_smth : float
            From where the environment matrix should be smoothed
    sel : list[int]
            sel[i] specifies the maxmum number of type i atoms in the cut-off radius
    neuron : list[int]
            Number of neurons in each hidden layers of the embedding net
    resnet_dt : bool
            Time-step `dt` in the resnet construction:
            y = x + dt * \phi (Wx + b)
    set_davg_zero : bool
            Set the shift of embedding net input to zero.
    activation_function : str
            The activation function in the embedding net. Supported options are |ACTIVATION_FN|
    env_protection : float
            Protection parameter to prevent division by zero errors during environment matrix calculations.
    exclude_types : list[list[int]]
            The excluded pairs of types which have no interaction with each other.
            For example, `[[0, 1]]` means no interaction between type 0 and type 1.
    precision : str
            The precision of the embedding net parameters. Supported options are |PRECISION|
    trainable : bool
            If the weights of embedding net are trainable.
    seed : int, Optional
            Random seed for initializing the network parameters.
    type_map: list[str], Optional
            A list of strings. Give the name to each type of atoms.
    ntypes : int
            Number of element types.
            Not used in this descriptor, only to be compat with input.
    """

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
        del ntypes
        super().__init__(
            rcut=rcut,
            rcut_smth=rcut_smth,
            sel=sel,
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
        self.filter_neuron = self.neuron
        self.prec = PRECISION_DICT[precision]
        self.seed = seed
        # Symmetric neighbor pairs only use the upper triangle. The lower
        # triangle retains its parameter slots, independent of exclusions.
        for first, second in itertools.combinations(range(self.ntypes), 2):
            self.embeddings[second, first].clear()

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        raise NotImplementedError(
            "Descriptor se_e3 does not support changing for type related params!"
            "This feature is currently not implemented because it would require additional work to support the non-mixed-types case. "
            "We may consider adding this support in the future if there is a clear demand for it."
        )

    def get_dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.neuron[-1]

    def get_dim_emb(self) -> int:
        """Returns the embedding (g2) dimension of this descriptor."""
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
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[Array, Array]:
        """Compute the descriptor.

        Parameters
        ----------
        coord_ext
            The extended coordinates of atoms. shape: nf x (nallx3)
        atype_ext
            The extended aotm types. shape: nf x nall
        nlist
            The neighbor list. shape: nf x nloc x nnei
        mapping
            The index mapping from extended to local region. not used by this descriptor.

        Returns
        -------
        descriptor
            The descriptor. shape: nf x nloc x ng
        gr
            The rotationally equivariant and permutationally invariant single particle
            representation.
            This descriptor returns None.
        g2
            The rotationally invariant pair-partical representation.
            This descriptor returns None.
        h2
            The rotationally equivariant pair-partical representation.
            This descriptor returns None.
        sw
            The smooth switch function.
        """
        del mapping
        xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
        # nf x nloc x nnei x 4
        rr, diff, ww = self.env_mat(
            coord_ext,
            atype_ext,
            nlist,
            self.davg[...],
            self.dstd[...],
        )
        nf, nloc, nnei, _ = rr.shape
        sec = self.sel_cumsum

        ng = self.neuron[-1]
        result = xp.zeros(
            [nf * nloc, ng],
            dtype=get_xp_precision(xp, self.precision),
            device=array_api_compat.device(coord_ext),
        )
        exclude_mask = self.emask(nlist, atype_ext)
        # merge nf and nloc axis, so for type_one_side == False,
        # we don't require atype is the same in all frames
        exclude_mask = xp.reshape(exclude_mask, (nf * nloc, nnei))
        rr = xp.reshape(rr, (nf * nloc, nnei, 4))

        for embedding_idx in itertools.product(
            range(self.ntypes), repeat=self.embeddings.ndim
        ):
            ti, tj = embedding_idx
            if ti <= tj:
                # avoid repeat calculation
                # nfnl x nt_i x 3
                rr_i = rr[:, sec[ti] : sec[ti + 1], 1:]
                mm_i = exclude_mask[:, sec[ti] : sec[ti + 1]]
                rr_i = rr_i * xp.astype(mm_i[:, :, None], rr_i.dtype)
                # nfnl x nt_j x 3
                rr_j = rr[:, sec[tj] : sec[tj + 1], 1:]
                mm_j = exclude_mask[:, sec[tj] : sec[tj + 1]]
                rr_j = rr_j * xp.astype(mm_j[:, :, None], rr_j.dtype)
                # nfnl x nt_i x nt_j
                # env_ij = np.einsum("ijm,ikm->ijk", rr_i, rr_j)
                env_ij = xp.sum(rr_i[:, :, None, :] * rr_j[:, None, :, :], axis=-1)
                # Apply the scalar embedding to all ordered pairs in this block.
                values = se_embedding(
                    self, embedding_idx, xp.reshape(env_ij, (-1, 1)), angular=True
                )
                gg = xp.reshape(values, (*env_ij.shape, ng))
                # nfnl x nt_i x nt_j x ng
                # res_ij = np.einsum("ijk,ijkm->im", env_ij, gg)
                res_ij = xp.sum(env_ij[:, :, :, None] * gg, axis=(1, 2))
                result += res_ij * self._pair_scale(ti, tj)
        # nf x nloc x ng
        result = xp.reshape(result, (nf, nloc, ng))
        return result, None, None, None, ww

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: dict | None = None,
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
            embedding = se_embedding(self, (ti, tj), pairs.dot, angular=True)
            scale = self._pair_scale(ti, tj)
            result = result + pairs.reduce(embedding, atype.shape[0]) * scale
        return GraphFeatures.for_fitting(result)

    def serialize(self) -> dict:
        """Serialize the descriptor to dict."""
        data = {
            "@class": "Descriptor",
            "type": "se_e3",
            "@version": 3 if self.compress else 2,
            "rcut": self.rcut,
            "rcut_smth": self.rcut_smth,
            "sel": self.sel,
            "neuron": self.neuron,
            "resnet_dt": self.resnet_dt,
            "set_davg_zero": self.set_davg_zero,
            "activation_function": self.activation_function,
            "precision": np.dtype(PRECISION_DICT[self.precision]).name,
            "embeddings": self.embeddings.serialize(),
            "env_mat": self.env_mat.serialize(),
            "exclude_types": self.exclude_types,
            "env_protection": self.env_protection,
            "@variables": {
                "davg": to_numpy_array(self.davg),
                "dstd": to_numpy_array(self.dstd),
            },
            "type_map": self.type_map,
            "trainable": self.trainable,
        }
        if self.compress:
            data["compress"] = {"@variables": se_tables(self)}
        return data
