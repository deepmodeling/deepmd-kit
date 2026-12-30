# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    NoReturn,
    Optional,
)

import array_api_compat
import numpy as np

from deepmd.config.type_map import (
    get_index_between_two_maps,
    map_pair_exclude_types,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel import (
    PRECISION_DICT,
    NativeOP,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_take_along_axis,
    xp_take_rows,
)
from deepmd.dpmodel.common import (
    cast_precision,
    to_numpy_array,
)
from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.dpmodel.neighbor.env_mat import (
    EnvMat,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.graph.env import (
    slot_env_mat,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    TypeSlots,
    mixed_slots,
    vacant_neighbor_types,
)
from deepmd.dpmodel.neighbor.update_sel import (
    UpdateSel,
)
from deepmd.dpmodel.nn.network import (
    EmbeddingNet,
    NetworkCollection,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.type_embed import (
    TypeEmbedNet,
    remap_atype_to_padding,
    remap_type_rows,
    take_type_embedding,
)
from deepmd.dpmodel.stats.env_mat import (
    EnvMatStatSe,
)
from deepmd.dpmodel.stats.environment import (
    StatItem,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

from .base_descriptor import (
    BaseDescriptor,
)
from .descriptor import (
    DescriptorBlock,
    extend_descrpt_stat,
    neighbor_capacity,
)
from .make_base_descriptor import (
    GraphFeatures,
)
from .se_angular import (
    AngularRows,
    angular_pairs,
    angular_rows,
    has_angular_mean,
)


def _row_neighbors(
    rows: AngularRows,
    src: Array,
    sw: Array,
    graph: NeighborGraph,
    atype: Array,
) -> tuple[Array, Array]:
    """Align neighbor types and switches with the retained angular rows."""
    neigh = xp_take_rows(atype, src)
    if rows.index is None:
        return neigh, sw
    xp = array_api_compat.array_namespace(src)
    if rows.multiplicity is None:
        return xp_take_rows(neigh, rows.index), xp_take_rows(sw, rows.index)

    # A vacant slot has a zero switch even when its angular mean is nonzero.
    vacant = vacant_neighbor_types(graph, atype, rows.dst)
    device = array_api_compat.device(src)
    neigh = xp.concat([neigh, xp.zeros((1,), dtype=neigh.dtype, device=device)])
    neigh = xp_take_rows(neigh, rows.index)
    sw = xp.concat([sw, xp.zeros((1, 1), dtype=sw.dtype, device=device)])
    neigh = xp.where(rows.index == src.shape[0], vacant, neigh)
    return neigh, xp_take_rows(sw, rows.index)


@BaseDescriptor.register("se_e3_tebd")
class DescrptSeTTebd(NativeOP, BaseDescriptor):
    r"""Embed the ordered neighbor pairs of each center.

    Let :math:`\boldsymbol{u}_{ij}` be the three angular components of
    the normalized environment row for slot :math:`j` at center :math:`i`.
    The descriptor includes the diagonal and both orientations of each pair.

    .. math::

        z_{ijk} = \boldsymbol{u}_{ij} \cdot \boldsymbol{u}_{ik}, \qquad
        \mathcal{D}^i = \frac{1}{N_c^2}\sum_{j,k} z_{ijk}
        \mathcal{N}(z_{ijk}, \mathcal{T}_j, \mathcal{T}_k).

    Here :math:`N_c` is the mixed neighbor capacity. In ``concat`` mode
    the network receives the dot product and both type embeddings.
    In ``strip`` mode a separate type-pair network modulates the angular
    embedding. Smoothing weights this modulation by both neighbor switches.

    Parameters
    ----------
    rcut
            The cut-off radius
    rcut_smth
            From where the environment matrix should be smoothed
    sel : Union[list[int], int]
            Mixed neighbor capacity. A list contributes its sum across types.
    ntypes : int
            Number of element types
    neuron : list[int]
            Number of neurons in each hidden layers of the embedding net
    tebd_dim : int
            Dimension of the type embedding
    tebd_input_mode : str
            The input mode of the type embedding. Supported modes are ["concat", "strip"].
            - "concat": Concatenate the type embedding with the smoothed angular information as the union input for the embedding network.
            - "strip": Use a separated embedding network for the type embedding and combine the output with the angular embedding network output.
    resnet_dt
            Time-step `dt` in the resnet construction:
            y = x + dt * \phi (Wx + b)
    set_davg_zero
            Set the shift of embedding net input to zero.
    activation_function
            The activation function in the embedding net. Supported options are |ACTIVATION_FN|
    env_protection: float
            Protection parameter to prevent division by zero errors during environment matrix calculations.
    exclude_types : list[tuple[int, int]]
            The excluded pairs of types which have no interaction with each other.
            For example, `[[0, 1]]` means no interaction between type 0 and type 1.
    precision
            The precision of the embedding net parameters. Supported options are |PRECISION|
    trainable
            If the weights of embedding net are trainable.
    seed
            Random seed for initializing the network parameters.
    type_map: list[str], Optional
            A list of strings. Give the name to each type of atoms.
    concat_output_tebd: bool
            Whether to concat type embedding at the output of the descriptor.
    use_econf_tebd: bool, Optional
            Whether to use electronic configuration type embedding.
    use_tebd_bias : bool, Optional
            Whether to use bias in the type embedding layer.
    smooth: bool
            Whether to use smooth process in calculation.

    """

    _update_sel_cls = UpdateSel
    _tabulate_points = staticmethod(tabulate_points)

    uses_neighbor_slots = True

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        sel: list[int] | int,
        ntypes: int,
        neuron: list = [2, 4, 8],
        tebd_dim: int = 8,
        tebd_input_mode: str = "concat",
        resnet_dt: bool = False,
        set_davg_zero: bool = True,
        activation_function: str = "tanh",
        env_protection: float = 0.0,
        exclude_types: list[tuple[int, int]] = [],
        precision: str = "float64",
        trainable: bool = True,
        seed: int | list[int] | None = None,
        type_map: list[str] | None = None,
        concat_output_tebd: bool = True,
        use_econf_tebd: bool = False,
        use_tebd_bias: bool = False,
        smooth: bool = True,
    ) -> None:
        self.se_ttebd = DescrptBlockSeTTebd(
            rcut,
            rcut_smth,
            sel,
            ntypes,
            neuron=neuron,
            tebd_dim=tebd_dim,
            tebd_input_mode=tebd_input_mode,
            set_davg_zero=set_davg_zero,
            activation_function=activation_function,
            precision=precision,
            resnet_dt=resnet_dt,
            exclude_types=exclude_types,
            env_protection=env_protection,
            smooth=smooth,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.use_econf_tebd = use_econf_tebd
        self.type_map = type_map
        self.smooth = smooth
        self.type_embedding = TypeEmbedNet(
            ntypes=ntypes,
            neuron=[tebd_dim],
            padding=True,
            activation_function="Linear",
            precision=precision,
            use_econf_tebd=use_econf_tebd,
            use_tebd_bias=use_tebd_bias,
            type_map=type_map,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )
        self.tebd_dim = tebd_dim
        self.concat_output_tebd = concat_output_tebd
        self.trainable = trainable
        self.precision = precision
        self.compress = False
        # tebd-compression slot: declared here so presence is a class
        # property, not a runtime accident (issue #5897); optionally
        # populated by deserialize() (only present in compressed models
        # that carry type embedding compression data).
        self.type_embd_data = None

    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        return self.se_ttebd.get_rcut()

    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        return self.se_ttebd.get_rcut_smth()

    def get_nsel(self) -> int:
        """Returns the number of selected atoms in the cut-off radius."""
        return self.se_ttebd.get_nsel()

    def get_sel(self) -> list[int]:
        """Returns the number of selected atoms for each type."""
        return self.se_ttebd.get_sel()

    def supports_graph_vacuum(self) -> bool:
        """Isolated centers retain all normalized vacant slots."""
        return True

    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return self.se_ttebd.get_ntypes()

    def get_type_map(self) -> list[str]:
        """Get the name to each type of atoms."""
        return self.type_map

    def get_dim_out(self) -> int:
        """Returns the output dimension."""
        ret = self.se_ttebd.get_dim_out()
        if self.concat_output_tebd:
            ret += self.tebd_dim
        return ret

    def get_dim_emb(self) -> int:
        return self.se_ttebd.dim_emb

    def get_rotation_dim(self) -> int:
        """Angular invariants provide no rotation matrix."""
        return 0

    def mixed_types(self) -> bool:
        """If true, the descriptor
        1. assumes total number of atoms aligned across frames;
        2. requires a neighbor list that does not distinguish different atomic types.

        If false, the descriptor
        1. assumes total number of atoms of each atom type aligned across frames;
        2. requires a neighbor list that distinguishes different atomic types.

        """
        return self.se_ttebd.mixed_types()

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor has message passing."""
        return self.se_ttebd.has_message_passing()

    def has_message_passing_across_ranks(self) -> bool:
        """Returns whether per-layer node embeddings need MPI ghost exchange."""
        return False

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether external neighbor rows require sorting by distance."""
        return self.se_ttebd.need_sorted_nlist_for_lower()

    def get_env_protection(self) -> float:
        """Returns the protection of building environment matrix."""
        return self.se_ttebd.get_env_protection()

    def share_params(
        self, base_class: "DescrptSeTTebd", shared_level: int, resume: bool = False
    ) -> NoReturn:
        """
        Share the parameters of self to the base_class with shared_level during multitask training.
        If not start from checkpoint (resume is False),
        some separated parameters (e.g. mean and stddev) will be re-calculated across different classes.
        """
        raise NotImplementedError

    @property
    def dim_out(self) -> int:
        return self.get_dim_out()

    @property
    def dim_emb(self) -> int:
        return self.get_dim_emb()

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: DPPath | None = None,
    ) -> None:
        """
        Compute the input statistics (e.g. mean and stddev) for the descriptors from packed data.

        Parameters
        ----------
        merged : Union[Callable[[], list[dict]], list[dict]]
            - list[dict]: A list of data samples from various data systems.
                Each element, `merged[i]`, is a data dictionary containing `keys`: `torch.Tensor`
                originating from the `i`-th data system.
            - Callable[[], list[dict]]: A lazy function that returns data samples in the above format
                only when needed. Since the sampling process can be slow and memory-intensive,
                the lazy function helps by only sampling once.
        path : Optional[DPPath]
            The path to the stat file.

        """
        return self.se_ttebd.compute_input_stats(merged, path)

    def set_stat_mean_and_stddev(
        self,
        mean: Array,
        stddev: Array,
    ) -> None:
        """Update mean and stddev for descriptor."""
        self.se_ttebd.mean = mean
        self.se_ttebd.stddev = stddev

    def get_stat_mean_and_stddev(self) -> tuple[Array, Array]:
        """Get mean and stddev for descriptor."""
        return self.se_ttebd.mean, self.se_ttebd.stddev

    def change_type_map(
        self,
        type_map: list[str],
        model_with_new_type_stat: Optional["DescrptSeTTebd"] = None,
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        assert self.type_map is not None, (
            "'type_map' must be defined when performing type changing!"
        )
        remap_index, has_new_type = get_index_between_two_maps(self.type_map, type_map)
        obj = self.se_ttebd
        obj.ntypes = len(type_map)
        self.type_map = type_map
        self.type_embedding.change_type_map(type_map=type_map)
        obj.reinit_exclude(map_pair_exclude_types(obj.exclude_types, remap_index))
        if has_new_type:
            # the avg and std of new types need to be updated
            extend_descrpt_stat(
                obj,
                type_map,
                des_with_stat=model_with_new_type_stat.se_ttebd
                if model_with_new_type_stat is not None
                else None,
            )
        obj["davg"] = remap_type_rows(obj["davg"], remap_index)
        obj["dstd"] = remap_type_rows(obj["dstd"], remap_index)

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
            The descriptor. shape: nf x nloc x (ng x axis_neuron)
        gr
            This descriptor returns None. se_e3_tebd contracts the three-body
            angular information into a rotationally invariant descriptor and does
            not expose a separate equivariant single-particle representation.
        g2
            The rotationally invariant pair-partical representation.
            this descriptor returns None
        h2
            The rotationally equivariant pair-partical representation.
            this descriptor returns None
        sw
            The smooth switch function.
        """
        xp = array_api_compat.array_namespace(nlist, coord_ext, atype_ext)
        del mapping
        nf, nloc, nnei = nlist.shape
        nall = xp.reshape(coord_ext, (nf, -1)).shape[1] // 3
        type_embedding = self.type_embedding.call()
        # nf x nall x tebd_dim
        atype_embd_ext = xp.reshape(
            take_type_embedding(type_embedding, xp.reshape(atype_ext, (-1,))),
            (nf, nall, self.tebd_dim),
        )
        # nfnl x tebd_dim
        atype_embd = atype_embd_ext[:, :nloc, :]
        grrg, g2, h2, rot_mat, sw = self.se_ttebd(
            nlist,
            coord_ext,
            atype_ext,
            atype_embd_ext,
            mapping=None,
            type_embedding=type_embedding,
            angular_lookup=self._angular_lookup(),
            type_table=self.type_embd_data,
        )
        # nf x nloc x (ng + tebd_dim)
        if self.concat_output_tebd:
            grrg = xp.concat(
                [grrg, xp.reshape(atype_embd, (nf, nloc, self.tebd_dim))], axis=-1
            )
        return grrg, rot_mat, None, None, sw

    def _angular_lookup(self) -> Callable[[Array], Array] | None:
        """Bind the tabulated angular network for each ordered pair."""
        if not self.compress:
            return None
        return partial(
            self._tabulate_points, self.compress_data, self.compress_info, angular=True
        )

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: dict | None = None,
    ) -> GraphFeatures:
        """Return invariant node features over the selected mixed neighborhood.

        The graph preserves the distance order of the capped neighborhood,
        including the positions of pairs masked by the model. Each frame's
        first node supplies its vacant-slot type. The returned invariants
        have shape (N, dim_out) and carry no separate rotation matrix.
        """
        xp = array_api_compat.array_namespace(atype)
        if type_embedding is None:
            type_embedding = self.type_embedding.call()
        slots = mixed_slots(graph, atype.shape[0], preserve_holes=True)
        result = self.se_ttebd.call_graph(
            graph,
            atype,
            type_embedding,
            slots,
            angular_lookup=self._angular_lookup(),
            type_table=self.type_embd_data,
        )
        if self.concat_output_tebd:
            result = xp.concat(
                [result, take_type_embedding(type_embedding, atype)], axis=-1
            )
        return GraphFeatures.for_fitting(result)

    def serialize(self) -> dict:
        """Serialize the descriptor to dict."""
        obj = self.se_ttebd
        data = {
            "@class": "Descriptor",
            "type": "se_e3_tebd",
            "@version": 2 if self.compress else 1,
            "rcut": obj.rcut,
            "rcut_smth": obj.rcut_smth,
            "sel": obj.sel,
            "ntypes": obj.ntypes,
            "neuron": obj.neuron,
            "tebd_dim": obj.tebd_dim,
            "tebd_input_mode": obj.tebd_input_mode,
            "set_davg_zero": obj.set_davg_zero,
            "activation_function": obj.activation_function,
            "resnet_dt": obj.resnet_dt,
            "concat_output_tebd": self.concat_output_tebd,
            "use_econf_tebd": self.use_econf_tebd,
            "type_map": self.type_map,
            # make deterministic
            "precision": np.dtype(PRECISION_DICT[obj.precision]).name,
            "embeddings": obj.embeddings.serialize(),
            "env_mat": obj.env_mat.serialize(),
            "type_embedding": self.type_embedding.serialize(),
            "exclude_types": obj.exclude_types,
            "env_protection": obj.env_protection,
            "smooth": self.smooth,
            "@variables": {
                "davg": to_numpy_array(obj["davg"]),
                "dstd": to_numpy_array(obj["dstd"]),
            },
            "trainable": self.trainable,
        }
        if obj.tebd_input_mode in ["strip"]:
            data.update({"embeddings_strip": obj.embeddings_strip.serialize()})
        if self.compress:
            compress_dict: dict = {
                "@variables": {
                    "compress_data": [to_numpy_array(d) for d in self.compress_data],
                    "compress_info": [to_numpy_array(i) for i in self.compress_info],
                },
            }
            if self.type_embd_data is not None:
                compress_dict["@variables"]["type_embd_data"] = to_numpy_array(
                    self.type_embd_data
                )
            data["compress"] = compress_dict
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptSeTTebd":
        """Deserialize from dict."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 2, 1)
        data.pop("@class")
        data.pop("type")
        variables = data.pop("@variables")
        embeddings = data.pop("embeddings")
        type_embedding = data.pop("type_embedding")
        env_mat = data.pop("env_mat")
        compress = data.pop("compress", None)
        tebd_input_mode = data["tebd_input_mode"]
        if tebd_input_mode in ["strip"]:
            embeddings_strip = data.pop("embeddings_strip")
        else:
            embeddings_strip = None
        obj = cls(**data)

        obj.type_embedding = TypeEmbedNet.deserialize(type_embedding)
        obj.se_ttebd["davg"] = variables["davg"]
        obj.se_ttebd["dstd"] = variables["dstd"]
        obj.se_ttebd.embeddings = NetworkCollection.deserialize(embeddings)
        if tebd_input_mode in ["strip"]:
            obj.se_ttebd.embeddings_strip = NetworkCollection.deserialize(
                embeddings_strip
            )
        if compress is not None:
            obj._load_compress_data(compress)

        return obj

    def _load_compress_data(self, compress: dict) -> None:
        """Load compression state from serialized data."""
        variables = compress["@variables"]
        self.compress_data = variables["compress_data"]
        self.compress_info = variables["compress_info"]
        if "type_embd_data" in variables:
            self.type_embd_data = variables["type_embd_data"]
        self.compress = True

    @classmethod
    def update_sel(
        cls,
        train_data: DeepmdDataSystem,
        type_map: list[str] | None,
        local_jdata: dict,
    ) -> tuple[Array, Array]:
        """Update the selection and perform neighbor statistics.

        Parameters
        ----------
        train_data : DeepmdDataSystem
            data used to do neighbor statistics
        type_map : list[str], optional
            The name of each type of atoms
        local_jdata : dict
            The local data refer to the current class

        Returns
        -------
        dict
            The updated local data
        float
            The minimum distance between two atoms
        """
        local_jdata_cpy = local_jdata.copy()
        min_nbor_dist, sel = cls._update_sel_cls().update_one_sel(
            train_data, type_map, local_jdata_cpy["rcut"], local_jdata_cpy["sel"], True
        )
        local_jdata_cpy["sel"] = sel[0]
        return local_jdata_cpy, min_nbor_dist


@DescriptorBlock.register("se_ttebd")
class DescrptBlockSeTTebd(NativeOP, DescriptorBlock):
    r"""The three-body descriptor block with type embedding.

    The block computes the invariant pair sum of :class:`DescrptSeTTebd`
    with a caller-supplied type embedding table.

    Parameters
    ----------
    rcut : float
        The cut-off radius.
    rcut_smth : float
        Where to start smoothing.
    sel : Union[list[int], int]
        Maximally possible number of selected neighbors.
    ntypes : int
        Number of element types.
    neuron : list[int], optional
        Number of neurons in each hidden layer of the embedding net.
    tebd_dim : int, optional
        Dimension of the type embedding.
    tebd_input_mode : str, optional
        The input mode of the type embedding. Supported modes are ["concat", "strip"].
    set_davg_zero : bool, optional
        Set the shift of embedding net input to zero.
    activation_function : str, optional
        The activation function in the embedding net.
    precision : str, optional
        The precision of the embedding net parameters.
    resnet_dt : bool, optional
        Time-step `dt` in the resnet construction.
    exclude_types : list[tuple[int, int]], optional
        The excluded pairs of types which have no interaction.
    env_protection : float, optional
        Protection parameter to prevent division by zero.
    smooth : bool, optional
        Whether to use smoothness.
    seed : int, optional
        Random seed for parameter initialization.
    trainable : bool, optional
        If the parameters are trainable.
    """

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        sel: list[int] | int,
        ntypes: int,
        neuron: list = [25, 50, 100],
        tebd_dim: int = 8,
        tebd_input_mode: str = "concat",
        set_davg_zero: bool = True,
        activation_function: str = "tanh",
        precision: str = "float64",
        resnet_dt: bool = False,
        exclude_types: list[tuple[int, int]] = [],
        env_protection: float = 0.0,
        smooth: bool = True,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        self.rcut = rcut
        self.rcut_smth = rcut_smth
        self.neuron = neuron
        self.filter_neuron = self.neuron
        self.tebd_dim = tebd_dim
        self.tebd_input_mode = tebd_input_mode
        self.set_davg_zero = set_davg_zero
        self.activation_function = activation_function
        self.precision = precision
        self.resnet_dt = resnet_dt
        self.env_protection = env_protection
        self.seed = seed
        self.smooth = smooth

        if isinstance(sel, int):
            sel = [sel]

        self.ntypes = ntypes
        self.sel = sel
        self.sec = self.sel
        self.split_sel = self.sel
        self.nnei = neighbor_capacity(sel)
        self.ndescrpt = self.nnei * 4
        # order matters, placed after the assignment of self.ntypes
        self.reinit_exclude(exclude_types)

        self.tebd_dim_input = self.tebd_dim * 2
        if self.tebd_input_mode in ["concat"]:
            self.embd_input_dim = 1 + self.tebd_dim_input
        else:
            self.embd_input_dim = 1

        embeddings = NetworkCollection(
            ndim=0,
            ntypes=self.ntypes,
            network_type="embedding_network",
        )
        embeddings[0] = EmbeddingNet(
            self.embd_input_dim,
            self.neuron,
            self.activation_function,
            self.resnet_dt,
            self.precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.embeddings = embeddings
        if self.tebd_input_mode in ["strip"]:
            embeddings_strip = NetworkCollection(
                ndim=0,
                ntypes=self.ntypes,
                network_type="embedding_network",
            )
            embeddings_strip[0] = EmbeddingNet(
                self.tebd_dim_input,
                self.neuron,
                self.activation_function,
                self.resnet_dt,
                self.precision,
                seed=child_seed(seed, 1),
                trainable=trainable,
            )
            self.embeddings_strip = embeddings_strip
        else:
            self.embeddings_strip = None

        wanted_shape = (self.ntypes, self.nnei, 4)
        self.env_mat = EnvMat(self.rcut, self.rcut_smth, protection=self.env_protection)
        self.mean = np.zeros(wanted_shape, dtype=PRECISION_DICT[self.precision])
        self.stddev = np.ones(wanted_shape, dtype=PRECISION_DICT[self.precision])
        self.orig_sel = self.sel

    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        return self.rcut

    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        return self.rcut_smth

    def get_nsel(self) -> int:
        """Returns the number of selected atoms in the cut-off radius."""
        return sum(self.sel)

    def get_sel(self) -> list[int]:
        """Returns the number of selected atoms for each type."""
        return self.sel

    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return self.ntypes

    def get_dim_in(self) -> int:
        """Returns the input dimension."""
        return self.dim_in

    def get_dim_out(self) -> int:
        """Returns the output dimension."""
        return self.dim_out

    def get_dim_emb(self) -> int:
        """Returns the output dimension of embedding."""
        return self.filter_neuron[-1]

    def __setitem__(self, key: str, value: Array) -> None:
        if key in ("avg", "data_avg", "davg"):
            self.mean = value
        elif key in ("std", "data_std", "dstd"):
            self.stddev = value
        else:
            raise KeyError(key)

    def __getitem__(self, key: str) -> Array:
        if key in ("avg", "data_avg", "davg"):
            return self.mean
        elif key in ("std", "data_std", "dstd"):
            return self.stddev
        else:
            raise KeyError(key)

    def mixed_types(self) -> bool:
        """If true, the descriptor
        1. assumes total number of atoms aligned across frames;
        2. requires a neighbor list that does not distinguish different atomic types.

        If false, the descriptor
        1. assumes total number of atoms of each atom type aligned across frames;
        2. requires a neighbor list that distinguishes different atomic types.

        """
        return True

    def get_env_protection(self) -> float:
        """Returns the protection of building environment matrix."""
        return self.env_protection

    @property
    def dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.filter_neuron[-1]

    @property
    def dim_in(self) -> int:
        """Returns the atomic input dimension of this descriptor."""
        return self.tebd_dim

    @property
    def dim_emb(self) -> int:
        """Returns the output dimension of embedding."""
        return self.get_dim_emb()

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: DPPath | None = None,
    ) -> None:
        """
        Compute the input statistics (e.g. mean and stddev) for the descriptors from packed data.

        Parameters
        ----------
        merged : Union[Callable[[], list[dict]], list[dict]]
            One dictionary of sampled arrays per system, or a callable that
            loads the samples only when the statistics need to be computed.
        path : Optional[DPPath]
            The path to the stat file.

        """
        env_mat_stat = EnvMatStatSe(self)
        if path is not None:
            path = path / env_mat_stat.get_hash()
        env_mat_stat.load_or_compute_stats(merged, path)
        self.stats = env_mat_stat.stats
        mean, stddev = env_mat_stat()
        xp = array_api_compat.array_namespace(self.stddev)
        device = array_api_compat.device(self.stddev)
        if not self.set_davg_zero:
            self.mean = xp.asarray(
                mean, dtype=self.mean.dtype, copy=True, device=device
            )
        self.stddev = xp.asarray(
            stddev, dtype=self.stddev.dtype, copy=True, device=device
        )

    def get_stats(self) -> dict[str, StatItem]:
        """Get the statistics of the descriptor."""
        if self.stats is None:
            raise RuntimeError(
                "The statistics of the descriptor has not been computed."
            )
        return self.stats

    def reinit_exclude(
        self,
        exclude_types: list[tuple[int, int]] = [],
    ) -> None:
        self.exclude_types = exclude_types
        self.emask = PairExcludeMask(self.ntypes, exclude_types=exclude_types)

    def cal_g(
        self,
        ss: Array,
        embedding_idx: int,
    ) -> Array:
        # nfnl x nt_i x nt_j x ng
        gg = self.embeddings[embedding_idx].call(ss)
        return gg

    def cal_g_strip(
        self,
        ss: Array,
        embedding_idx: int,
    ) -> Array:
        assert self.embeddings_strip is not None
        # nfnl x nt_i x nt_j x ng
        gg = self.embeddings_strip[embedding_idx].call(ss)
        return gg

    def type_pair_embedding(self, type_embedding: Array) -> Array:
        """Embed ordered type pairs, including the padding type on each axis."""
        xp = array_api_compat.array_namespace(type_embedding)
        ntypes, dim = type_embedding.shape
        shape = (ntypes, ntypes, dim)
        table = xp.concat(
            [
                xp.broadcast_to(type_embedding[:, None, :], shape),
                xp.broadcast_to(type_embedding[None, :, :], shape),
            ],
            axis=-1,
        )
        return self.cal_g_strip(xp.reshape(table, (-1, 2 * dim)), 0)

    def _strip_embedding(
        self,
        angular: Array,
        type_i: Array,
        type_j: Array,
        sw_i: Array,
        sw_j: Array,
        type_embedding: Array,
        type_table: Array | None = None,
    ) -> Array:
        """Combine each angular embedding with its ordered type-pair gate."""
        xp = array_api_compat.array_namespace(angular)
        if type_table is None:
            type_table = self.type_pair_embedding(type_embedding)
        ntypes = type_embedding.shape[0]
        index = xp.astype(type_i * ntypes + type_j, xp.int64, copy=False)
        pair = xp_take_rows(type_table, xp.reshape(index, (-1,)))
        pair = xp.reshape(pair, angular.shape)
        if self.smooth:
            pair = pair * sw_i * sw_j
        return angular * pair + angular

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array,
        slots: TypeSlots,
        *,
        angular_lookup: Callable[[Array], Array] | None = None,
        type_table: Array | None = None,
    ) -> Array:
        """Contract ordered pairs, including the diagonal, at each center.

        The caller selects the neighborhood in ``slots`` and supplies the
        type table with shape (ntypes + 1, tebd_dim). Slot indices refer
        to the statistics before descriptor exclusions. A missing slot has
        zero raw geometry, whereas an excluded edge has zero normalized
        geometry. In strip mode, the angular coefficients and grid bounds
        replace the scalar network, and the type table supplies its gates.
        The pair sum has shape (N, dim_out).
        """
        xp = array_api_compat.array_namespace(atype)
        geometry = slot_env_mat(
            graph,
            atype,
            slots.edges,
            slots.slot,
            self.mean,
            self.stddev,
            self.rcut,
            self.rcut_smth,
            self.env_protection,
            precision=self.precision,
        )
        src = xp_take_rows(graph.edge_index[0, :], slots.edges)
        keep = None
        if self.emask.get_exclude_types():
            edges = xp.stack([src, geometry.dst], axis=0)
            keep = xp.astype(self.emask.build_edge_exclude_mask(edges, atype), xp.bool)
        rows = angular_rows(
            geometry.dst,
            slots.count,
            geometry.env,
            geometry.vacant() if has_angular_mean(self.mean) else None,
            atype,
            slot=slots.slot,
            keep=keep,
        )
        neigh, sw = _row_neighbors(rows, src, geometry.sw, graph, atype)
        pairs = angular_pairs(rows, rows)
        if self.tebd_input_mode == "concat":
            embeddings = take_type_embedding(type_embedding, neigh)
            inputs = xp.concat(
                [
                    pairs.dot,
                    xp_take_rows(embeddings, pairs.q),
                    xp_take_rows(embeddings, pairs.k),
                ],
                axis=-1,
            )
            values = self.cal_g(inputs, 0)
        elif self.tebd_input_mode == "strip":
            angular = (
                self.cal_g(pairs.dot, 0)
                if angular_lookup is None
                else angular_lookup(pairs.dot)
            )
            values = self._strip_embedding(
                angular,
                xp_take_rows(neigh, pairs.q),
                xp_take_rows(neigh, pairs.k),
                xp_take_rows(sw, pairs.q),
                xp_take_rows(sw, pairs.k),
                type_embedding,
                type_table,
            )
        else:
            raise NotImplementedError
        total = pairs.reduce(values, atype.shape[0])
        return total * (1.0 / float(self.nnei) / float(self.nnei))

    def call(
        self,
        nlist: Array,
        coord_ext: Array,
        atype_ext: Array,
        atype_embd_ext: Array | None = None,
        mapping: Array | None = None,
        type_embedding: Array | None = None,
        *,
        angular_lookup: Callable[[Array], Array] | None = None,
        type_table: Array | None = None,
    ) -> tuple[Array, Array]:
        xp = array_api_compat.array_namespace(nlist, coord_ext, atype_ext)
        # nf x nloc x nnei x 4
        dmatrix, diff, sw = self.env_mat.call(
            coord_ext,
            atype_ext,
            nlist,
            self.mean[...],
            self.stddev[...],
        )
        nf, nloc, nnei, _ = dmatrix.shape
        exclude_mask = self.emask.build_type_exclude_mask(nlist, atype_ext)
        # nfnl x nnei
        exclude_mask = xp.reshape(exclude_mask, (nf * nloc, nnei))
        # nfnl x nnei
        nlist = xp.reshape(nlist, (nf * nloc, nnei))
        exclude_mask = xp.astype(exclude_mask, xp.bool)
        nlist = xp.where(exclude_mask, nlist, xp.full_like(nlist, -1))
        # nfnl x nnei
        nlist_mask = nlist != -1
        # nfnl x nnei x 1
        sw = xp.where(
            nlist_mask[:, :, None],
            xp.reshape(sw, (nf * nloc, nnei, 1)),
            xp.zeros(
                (nf * nloc, nnei, 1), dtype=sw.dtype, device=array_api_compat.device(sw)
            ),
        )

        # nfnl x nnei x 4
        dmatrix = xp.reshape(dmatrix, (nf * nloc, nnei, 4))
        # nfnl x nnei x 4
        rr = dmatrix
        rr = rr * xp.astype(exclude_mask[:, :, None], rr.dtype)
        # nfnl x nt_i x 3
        rr_i = rr[:, :, 1:]
        # nfnl x nt_j x 3
        rr_j = rr[:, :, 1:]
        # nfnl x nt_i x nt_j
        # env_ij = np.einsum("ijm,ikm->ijk", rr_i, rr_j)
        env_ij = xp.sum(rr_i[:, :, None, :] * rr_j[:, None, :, :], axis=-1)
        # nfnl x nt_i x nt_j x 1
        ss = env_ij[..., None]
        nlist_masked = xp.where(nlist_mask, nlist, xp.zeros_like(nlist))

        if self.tebd_input_mode in ["concat"]:
            index = xp.tile(
                xp.reshape(nlist_masked, (nf, -1, 1)), (1, 1, self.tebd_dim)
            )
            # nfnl x nnei x tebd_dim
            atype_embd_nlist = xp_take_along_axis(atype_embd_ext, index, axis=1)
            atype_embd_nlist = xp.reshape(
                atype_embd_nlist, (nf * nloc, nnei, self.tebd_dim)
            )
            # nfnl x nt_i x nt_j x tebd_dim
            nlist_tebd_i = xp.tile(
                atype_embd_nlist[:, :, None, :], (1, 1, self.nnei, 1)
            )
            nlist_tebd_j = xp.tile(
                atype_embd_nlist[:, None, :, :], (1, self.nnei, 1, 1)
            )
            # nfnl x nt_i x nt_j x (1 + tebd_dim * 2)
            ss = xp.concat([ss, nlist_tebd_i, nlist_tebd_j], axis=-1)
            # nfnl x nt_i x nt_j x ng
            gg = self.cal_g(ss, 0)
        elif self.tebd_input_mode in ["strip"]:
            assert type_embedding is not None
            nlist_index = xp.reshape(nlist_masked, (nf, nloc * nnei))
            nei_type = xp_take_along_axis(atype_ext, nlist_index, axis=1)
            nei_type = xp.reshape(nei_type, (nf * nloc, nnei))
            nei_type = remap_atype_to_padding(nei_type, type_embedding.shape[0])
            if angular_lookup is None:
                angular = self.cal_g(ss, 0)
            else:
                flat = angular_lookup(xp.reshape(ss, (-1, 1)))
                angular = xp.reshape(flat, (*env_ij.shape, self.filter_neuron[-1]))
            gg = self._strip_embedding(
                angular,
                nei_type[:, :, None],
                nei_type[:, None, :],
                sw[:, :, None, :],
                sw[:, None, :, :],
                type_embedding,
                type_table,
            )
        else:
            raise NotImplementedError

        # nfnl x ng
        # res_ij = np.einsum("ijk,ijkm->im", env_ij, gg)
        res_ij = xp.sum(env_ij[:, :, :, None] * gg[:, :, :, :], axis=(1, 2))
        res_ij = res_ij * (1.0 / float(self.nnei) / float(self.nnei))
        # nf x nl x ng
        result = xp.reshape(res_ij, (nf, nloc, self.filter_neuron[-1]))
        return (
            result,
            None,
            None,
            None,
            sw,
        )

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor block has message passing."""
        return False

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether the block requires neighbors sorted by distance."""
        return False

    def serialize(self) -> dict:
        """Serialize the descriptor to dict."""
        obj = self
        data = {
            "@class": "Descriptor",
            "type": "se_e3_tebd",
            "@version": 1,
            "rcut": obj.rcut,
            "rcut_smth": obj.rcut_smth,
            "sel": obj.sel,
            "ntypes": obj.ntypes,
            "neuron": obj.neuron,
            "tebd_dim": obj.tebd_dim,
            "tebd_input_mode": obj.tebd_input_mode,
            "set_davg_zero": obj.set_davg_zero,
            "activation_function": obj.activation_function,
            "resnet_dt": obj.resnet_dt,
            # make deterministic
            "precision": np.dtype(PRECISION_DICT[obj.precision]).name,
            "embeddings": obj.embeddings.serialize(),
            "env_mat": obj.env_mat.serialize(),
            "exclude_types": obj.exclude_types,
            "env_protection": obj.env_protection,
            "smooth": obj.smooth,
            "@variables": {
                "davg": to_numpy_array(obj["davg"]),
                "dstd": to_numpy_array(obj["dstd"]),
            },
        }
        if obj.tebd_input_mode in ["strip"]:
            data.update({"embeddings_strip": obj.embeddings_strip.serialize()})
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptSeTTebd":
        """Deserialize from dict."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        data.pop("type")
        variables = data.pop("@variables")
        embeddings = data.pop("embeddings")
        env_mat = data.pop("env_mat")
        tebd_input_mode = data["tebd_input_mode"]
        if tebd_input_mode in ["strip"]:
            embeddings_strip = data.pop("embeddings_strip")
        else:
            embeddings_strip = None
        se_ttebd = cls(**data)

        se_ttebd["davg"] = variables["davg"]
        se_ttebd["dstd"] = variables["dstd"]
        se_ttebd.embeddings = NetworkCollection.deserialize(embeddings)
        if tebd_input_mode in ["strip"]:
            se_ttebd.embeddings_strip = NetworkCollection.deserialize(embeddings_strip)

        return se_ttebd
