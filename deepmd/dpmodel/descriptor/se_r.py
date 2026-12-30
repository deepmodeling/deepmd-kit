# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    NoReturn,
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


@BaseDescriptor.register("se_e2_r")
class DescrptSeR(RadialEmbeddingSE):
    r"""DeepPot-SE_R constructed from only the radial information of atomic configurations.

    The descriptor :math:`\mathcal{D}^i \in \mathbb{R}^{M}` is given by

    .. math::
        \mathcal{D}^i = \frac{1}{N_c} \sum_{j=1}^{N_c} \mathcal{N}(s(r_{ji})),

    where :math:`\mathcal{N}` is the embedding network, and :math:`s(r_{ji})` is the
    smoothed radial distance between atom :math:`i` and its neighbor :math:`j`.

    The switching function :math:`s(r)` is defined as:

    .. math::
        s(r)=
        \begin{cases}
        \frac{1}{r}, & r<r_s \\
        \frac{1}{r} \{ {(\frac{r - r_s}{ r_c - r_s})}^3 (-6 {(\frac{r - r_s}{ r_c - r_s})}^2 +15 \frac{r - r_s}{ r_c - r_s} -10) +1 \}, & r_s \leq r<r_c \\
        0, & r \geq r_c
        \end{cases}

    where :math:`r_c` is the cutoff radius and :math:`r_s` is the smooth cutoff parameter.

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
    The descriptor requires ``type_one_side=True`` and ``spin=None``.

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
        del ntypes
        if not type_one_side:
            raise NotImplementedError("type_one_side == False not implemented")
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
            ndim=1,
            components=1,
        )
        self.type_one_side = type_one_side
        self.spin = spin

    def get_dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.neuron[-1]

    def get_dim_emb(self) -> NoReturn:
        """Returns the embedding (g2) dimension of this descriptor."""
        raise NotImplementedError

    def get_rotation_dim(self) -> int:
        """Radial invariants provide no rotation matrix."""
        return 0

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        raise NotImplementedError(
            "Descriptor se_e2_r does not support changing for type related params!"
            "This feature is currently not implemented because it would require additional work to support the non-mixed-types case. "
            "We may consider adding this support in the future if there is a clear demand for it."
        )

    def cal_g(
        self,
        ss: Array,
        ll: int,
    ) -> Array:
        xp = array_api_compat.array_namespace(ss)
        nf, nloc, nnei = ss.shape[0:3]
        ss = xp.reshape(ss, (nf, nloc, nnei, 1))
        # nf x nloc x nnei x ng
        gg = self.embeddings[(ll,)](ss)
        return gg

    def _tabulate_fusion_se_r(
        self,
        table: Array,
        table_info: Array,
        em_x: Array,
        last_layer_size: int,
    ) -> Array:
        """Pure Array API implementation of tabulate_fusion_se_r forward."""
        return tabulate_fusion(table, table_info, em_x, last_layer_size)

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
        xp = array_api_compat.array_namespace(coord_ext)
        del mapping
        # nf x nloc x nnei x 1
        rr, diff, ww = self.env_mat(
            coord_ext,
            atype_ext,
            nlist,
            self.davg[...],
            self.dstd[...],
            True,
        )
        nf, nloc, nnei, _ = rr.shape
        sec = self.sel_cumsum

        ng = self.neuron[-1]
        xyz_scatter = xp.zeros(
            [nf, nloc, ng],
            dtype=get_xp_precision(xp, self.precision),
            device=array_api_compat.device(coord_ext),
        )
        exclude_mask = self.emask(nlist, atype_ext)
        rr = xp.astype(rr, xyz_scatter.dtype)
        if self.compress:
            rr = xp.reshape(rr, (nf * nloc, nnei, 1))
            exclude_mask = xp.reshape(exclude_mask, (nf * nloc, nnei))
            for tt, (compress_data_ii, compress_info_ii) in enumerate(
                zip(self.compress_data, self.compress_info, strict=True)
            ):
                if array_api_compat.size(compress_data_ii) == 0:
                    continue
                mm = exclude_mask[:, sec[tt] : sec[tt + 1]]
                tr = rr[:, sec[tt] : sec[tt + 1], :]
                tr = tr * xp.astype(mm[:, :, None], tr.dtype)
                gg = self._tabulate_fusion_se_r(
                    compress_data_ii,
                    compress_info_ii,
                    tr,
                    ng,
                )
                gg = xp.reshape(xp.sum(gg, axis=1), (nf, nloc, ng))
                xyz_scatter += gg / self.nnei
        else:
            for tt in range(self.ntypes):
                mm = exclude_mask[:, :, sec[tt] : sec[tt + 1]]
                tr = rr[:, :, sec[tt] : sec[tt + 1], :]
                tr = tr * xp.astype(mm[:, :, :, None], tr.dtype)
                gg = self.cal_g(tr, tt)
                # An empty block has a zero sum and no mean. Reducing it
                # keeps the zero gradients of its embedding parameters.
                width = self.sel[tt]
                mean = xp.mean(gg, axis=2) if width else xp.sum(gg, axis=2)
                xyz_scatter += mean * (width / self.nnei)

        res = xyz_scatter * self._rescale
        res = xp.reshape(res, (nf, nloc, ng))
        return res, None, None, None, ww

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: dict | None = None,
    ) -> GraphFeatures:
        """Return SE-R invariants on the flat node axis."""
        mean = se_graph_sum(self, graph, atype, radial_only=True)
        return GraphFeatures.for_fitting(mean * self._rescale)

    def serialize(self) -> dict:
        """Serialize the descriptor to dict."""
        data = {
            "@class": "Descriptor",
            "type": "se_r",
            "@version": 3 if self.compress else 2,
            "rcut": self.rcut,
            "rcut_smth": self.rcut_smth,
            "sel": self.sel,
            "neuron": self.neuron,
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
