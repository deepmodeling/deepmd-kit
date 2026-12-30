# SPDX-License-Identifier: LGPL-3.0-or-later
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
    to_numpy_array,
)
from deepmd.dpmodel.compression.tabulate import (
    tabulate_fusion,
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
    RadialEmbeddingSE,
    se_graph_sum,
    se_tables,
)


@BaseDescriptor.register("se_e2_a")
class DescrptSeA(RadialEmbeddingSE):
    r"""DeepPot-SE constructed from all information (both angular and radial) of
    atomic configurations. The embedding takes the distance between atoms as input.

    The descriptor :math:`\mathcal{D}^i \in \mathcal{R}^{M_1 \times M_2}` is given by [1]_

    .. math::
        \mathcal{D}^i = (\mathcal{G}^i)^T \mathcal{R}^i (\mathcal{R}^i)^T \mathcal{G}^i_<

    where :math:`\mathcal{R}^i \in \mathbb{R}^{N \times 4}` is the coordinate
    matrix, and each row of :math:`\mathcal{R}^i` can be constructed as follows

    .. math::
        (\mathcal{R}^i)_j = [
        \begin{array}{c}
            s(r_{ji}) & \frac{s(r_{ji})x_{ji}}{r_{ji}} & \frac{s(r_{ji})y_{ji}}{r_{ji}} & \frac{s(r_{ji})z_{ji}}{r_{ji}}
        \end{array}
        ]

    where :math:`\mathbf{R}_{ji}=\mathbf{R}_j-\mathbf{R}_i = (x_{ji}, y_{ji}, z_{ji})` is
    the relative coordinate and :math:`r_{ji}=\lVert \mathbf{R}_{ji} \lVert` is its norm.
    The switching function :math:`s(r)` is defined as:

    .. math::
        s(r)=
        \begin{cases}
        \frac{1}{r}, & r<r_s \\
        \frac{1}{r} \{ {(\frac{r - r_s}{ r_c - r_s})}^3 (-6 {(\frac{r - r_s}{ r_c - r_s})}^2 +15 \frac{r - r_s}{ r_c - r_s} -10) +1 \}, & r_s \leq r<r_c \\
        0, & r \geq r_c
        \end{cases}

    Each row of the embedding matrix  :math:`\mathcal{G}^i \in \mathbb{R}^{N \times M_1}` consists of outputs
    of a embedding network :math:`\mathcal{N}` of :math:`s(r_{ji})`:

    .. math::
        (\mathcal{G}^i)_j = \mathcal{N}(s(r_{ji}))

    :math:`\mathcal{G}^i_< \in \mathbb{R}^{N \times M_2}` takes first :math:`M_2` columns of
    :math:`\mathcal{G}^i`. See :class:`deepmd.dpmodel.nn.network.EmbeddingNet` for
    the embedding network.

    Parameters
    ----------
    rcut
            The cut-off radius :math:`r_c`
    rcut_smth
            From where the environment matrix should be smoothed :math:`r_s`
    sel : list[int]
            sel[i] specifies the maxmum number of type i atoms in the cut-off radius
    neuron : list[int]
            Number of neurons in each hidden layers of the embedding net :math:`\mathcal{N}`
    axis_neuron
            Number of the axis neuron :math:`M_2` (number of columns of the sub-matrix of the embedding matrix)
    resnet_dt
            Time-step `dt` in the resnet construction:
            y = x + dt * \phi (Wx + b)
    trainable
            If the weights of embedding net are trainable.
    type_one_side
            Try to build N_types embedding nets. Otherwise, building N_types^2 embedding nets
    exclude_types : list[list[int]]
            The excluded pairs of types which have no interaction with each other.
            For example, `[[0, 1]]` means no interaction between type 0 and type 1.
    env_protection: float
            Protection parameter to prevent division by zero errors during environment matrix calculations.
    set_davg_zero
            Set the shift of embedding net input to zero.
    activation_function
            The activation function in the embedding net. Supported options are |ACTIVATION_FN|
    precision
            The precision of the embedding net parameters. Supported options are |PRECISION|
    spin
            The deepspin object.
    type_map: list[str], Optional
            A list of strings. Give the name to each type of atoms.
    ntypes : int
            Number of element types.
            Not used in this descriptor, only to be compat with input.

    Limitations
    -----------
    The descriptor requires ``spin=None``.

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
        del ntypes
        if spin is not None:
            raise NotImplementedError("spin is not implemented")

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
            ndim=1 if type_one_side else 2,
            components=4,
        )
        self.axis_neuron = axis_neuron
        self.type_one_side = type_one_side
        self.spin = spin

    def get_dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.neuron[-1] * self.axis_neuron

    def get_dim_emb(self) -> int:
        """Returns the embedding (g2) dimension of this descriptor."""
        return self.neuron[-1]

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        raise NotImplementedError(
            "Descriptor se_e2_a does not support changing for type related params!"
            "This feature is currently not implemented because it would require additional work to support the non-mixed-types case. "
            "We may consider adding this support in the future if there is a clear demand for it."
        )

    def cal_g(
        self,
        ss: Array,
        embedding_idx: tuple[int, ...],
    ) -> Array:
        xp = array_api_compat.array_namespace(ss)
        nf_times_nloc, nnei = ss.shape[0:2]
        ss = xp.reshape(ss, (nf_times_nloc, nnei, 1))
        # (nf x nloc) x nnei x ng
        gg = self.embeddings[embedding_idx](ss)
        return gg

    def _tabulate_fusion_se_a(
        self,
        table: Array,
        table_info: Array,
        em_x: Array,
        em: Array,
        last_layer_size: int,
    ) -> Array:
        """Pure Array API implementation of tabulate_fusion_se_a forward."""
        xp = array_api_compat.array_namespace(em_x, em)
        values = tabulate_fusion(
            table,
            table_info,
            em_x,
            last_layer_size,
            reference=em,
        )
        return xp.sum(em[:, :, :, None] * values[:, :, None, :], axis=1)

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
    ) -> Array:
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
            The descriptor. shape: nf x nloc x (ng x axis_neuron)
        gr
            The rotationally equivariant and permutationally invariant single particle
            representation. shape: nf x nloc x ng x 3
        g2
            The rotationally invariant pair-partical representation.
            this descriptor returns None
        h2
            The rotationally equivariant pair-partical representation.
            this descriptor returns None
        sw
            The smooth switch function.
        """
        del mapping
        xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
        input_dtype = coord_ext.dtype
        # nf x nloc x nnei x 4
        rr, _, ww = self.env_mat(
            coord_ext,
            atype_ext,
            nlist,
            self.davg[...],
            self.dstd[...],
        )
        nf, nloc, nnei, _ = rr.shape
        # Each row represents a center, including when the type order differs
        # between frames. Neighbor columns are already grouped by species.
        keep = self.emask(nlist, atype_ext)
        rr = rr * xp.astype(keep[..., None], rr.dtype)
        rr = xp.reshape(xp.astype(rr, self.dstd.dtype), (nf * nloc, nnei, 4))
        if self.type_one_side:
            gr = self._project(rr, None)
        else:
            centers = xp.reshape(atype_ext[:, :nloc], (nf * nloc,))
            gr = self._project_by_center(rr, centers)
        descriptor, rot_mat = self._contract(xp.astype(gr, input_dtype), (nf, nloc))
        return descriptor, rot_mat, None, None, ww

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: dict | None = None,
    ) -> GraphFeatures:
        """Return SE-A invariants and rotation matrices on the flat node axis."""
        gr = se_graph_sum(self, graph, atype, radial_only=False)
        descriptor, rot_mat = self._contract(gr, atype.shape)
        return GraphFeatures.for_fitting(descriptor, rot_mat)

    def _contract(self, gr: Array, node_shape: tuple[int, ...]) -> tuple[Array, Array]:
        """Form invariants and rotation matrices from the sum of GᵀR."""
        xp = array_api_compat.array_namespace(gr)
        gr = xp.reshape(gr, (*node_shape, self.neuron[-1], 4)) / self.nnei
        # Contract the four environment components to form the invariant
        # descriptor, retaining the spatial components for the rotation matrix.
        gr1 = gr[..., : self.axis_neuron, :]
        grrg = xp.sum(gr[..., :, None, :] * gr1[..., None, :, :], axis=-1)
        grrg = xp.reshape(grrg, (*node_shape, self.get_dim_out()))
        return grrg, gr[..., 1:]

    def _project_by_center(self, rr: Array, centers: Array) -> Array:
        """Select the embedding for each center without reading device counts."""
        xp = array_api_compat.array_namespace(rr)
        gr = xp.zeros(
            (rr.shape[0], self.neuron[-1], 4),
            dtype=rr.dtype,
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
            (rr.shape[0], ng, 4), dtype=rr.dtype, device=array_api_compat.device(rr)
        )
        sec = self.sel_cumsum
        for tt in range(self.ntypes):
            tr = rr[:, sec[tt] : sec[tt + 1], :]
            ss = tr[..., :1]
            if self.compress:
                idx = tt if center is None else tt * self.ntypes + center
                table = self.compress_data[idx]
                if array_api_compat.size(table) == 0:
                    continue
                value = self._tabulate_fusion_se_a(
                    table, self.compress_info[idx], ss, tr, ng
                )
                gr += xp.matrix_transpose(value)
            else:
                key = (tt,) if center is None else (center, tt)
                gg = self.cal_g(ss, key)
                gr += xp.matmul(xp.matrix_transpose(gg), tr)
        return gr

    def serialize(self) -> dict:
        """Serialize the descriptor to dict."""
        # Version 3 stores the tabulated embedding coefficients so compressed
        # models survive a portable record round trip. Plain models use version 2.
        data = {
            "@class": "Descriptor",
            "type": "se_e2_a",
            "@version": 3 if self.compress else 2,
            "rcut": self.rcut,
            "rcut_smth": self.rcut_smth,
            "sel": self.sel,
            "neuron": self.neuron,
            "axis_neuron": self.axis_neuron,
            "resnet_dt": self.resnet_dt,
            "trainable": self.trainable,
            "type_one_side": self.type_one_side,
            "exclude_types": self.exclude_types,
            "env_protection": self.env_protection,
            "set_davg_zero": self.set_davg_zero,
            "activation_function": self.activation_function,
            # make deterministic
            "precision": np.dtype(PRECISION_DICT[self.precision]).name,
            "spin": self.spin,
            "env_mat": self.env_mat.serialize(),
            "embeddings": self.embeddings.serialize(),
            "@variables": {
                "davg": to_numpy_array(self.davg),
                "dstd": to_numpy_array(self.dstd),
            },
            "type_map": self.type_map,
        }
        if self.compress:
            data["compress"] = {"@variables": se_tables(self)}
        return data
