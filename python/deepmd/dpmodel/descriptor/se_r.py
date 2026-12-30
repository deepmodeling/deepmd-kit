# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    NoReturn,
)

import array_api_compat

from deepmd.dpmodel import (
    DEFAULT_PRECISION,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.common import (
    cast_precision,
    get_xp_precision,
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
    se_embedding,
    se_graph_sum,
)


@BaseDescriptor.register("se_e2_r")
class DescrptSeR(RadialEmbeddingSE):
    r"""Embed the radial components of the local environment [1]_.

    For atom :math:`i`, let :math:`N_c` be the sum of the neighbor
    capacities in ``sel``. Each slot :math:`j` has a species :math:`t_j`
    and a normalized radial feature :math:`s_{ij}` from
    :class:`~deepmd.dpmodel.neighbor.env_mat.EnvMat`. The descriptor is

    .. math::

        \mathcal{D}^i = \frac{1}{5 N_c} \sum_{j=1}^{N_c}
            \mathcal{N}_{t_j}(s_{ij}).

    The sum includes vacant slots. Their raw radial value is zero before
    normalization. An excluded pair receives zero after normalization.

    Parameters
    ----------
    rcut
            The cut-off radius :math:`r_c`
    rcut_smth
            From where the environment matrix should be smoothed :math:`r_s`
    sel : list[int]
            Neighbor capacity of each species, in type-map order.
    neuron : list[int]
            Number of neurons in each hidden layer of the embedding network :math:`\mathcal{N}`
    resnet_dt
            Time-step `dt` in the resnet construction:
            y = x + dt * \phi (Wx + b)
    trainable
            If the weights of embedding net are trainable.
    type_one_side
            Must be ``True``. Each neighbor species has one embedding network.
    exclude_types : list[list[int]]
            The excluded pairs of types which have no interaction with each other.
            For example, `[[0, 1]]` means no interaction between type 0 and type 1.
    env_protection : float
            Distance offset in the reciprocal radial feature, in Å.
    set_davg_zero
            Set the shift of embedding net input to zero.
    activation_function
            The activation function in the embedding net. Supported options are |ACTIVATION_FN|
    precision
            The precision of the embedding net parameters. Supported options are |PRECISION|
    spin
            Must be ``None``.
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
        """Compute the descriptor.

        Parameters
        ----------
        coord_ext
            The extended coordinates of atoms. shape: nf x (nallx3)
        atype_ext
            The extended atom types. shape: nf x nall
        nlist
            The neighbor list. shape: nf x nloc x nnei
        mapping
            The index mapping from extended to local region. not used by this descriptor.

        Returns
        -------
        descriptor
            Radial invariants with shape (nf, nloc, ng).
        gr
            None. Radial features have no rotation matrix.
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
        rr, _, ww = self.env_mat(
            coord_ext,
            atype_ext,
            nlist,
            self.davg[...],
            self.dstd[...],
            True,
        )
        nf, nloc = rr.shape[:2]
        sec = self.sel_cumsum

        ng = self.neuron[-1]
        xyz_scatter = xp.zeros(
            [nf, nloc, ng],
            dtype=get_xp_precision(xp, self.precision),
            device=array_api_compat.device(coord_ext),
        )
        exclude_mask = self.emask(nlist, atype_ext)
        rr = xp.astype(rr, xyz_scatter.dtype)
        for tt in range(self.ntypes):
            mm = exclude_mask[:, :, sec[tt] : sec[tt + 1]]
            tr = rr[:, :, sec[tt] : sec[tt + 1], :]
            tr = tr * xp.astype(mm[:, :, :, None], tr.dtype)
            gg = se_embedding(self, (tt,), tr)
            # Summing an empty species block preserves its zero gradients.
            # The normalization uses the total slot count across all species.
            xyz_scatter += xp.sum(gg, axis=2)

        res = xyz_scatter / self.nnei * self._rescale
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
        """Write the descriptor configuration, weights and normalization."""
        return self._serialize("se_r", type_one_side=self.type_one_side, spin=self.spin)
