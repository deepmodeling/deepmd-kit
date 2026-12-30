# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Optional,
)

import array_api_compat

from deepmd.data.paths import (
    DPPath,
)
from deepmd.dpmodel.array_api import (
    Array,
    to_numpy_array,
    xp_take_rows,
)
from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.compression.records import (
    load_splines,
    spline_variables,
)
from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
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
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.type_embed import (
    TypeEmbedNet,
    remap_atype_to_padding,
    take_type_embedding,
)
from deepmd.dpmodel.precision import (
    cast_precision,
    get_xp_precision,
    precision_name,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)

from .base_descriptor import (
    BaseDescriptor,
)
from .descriptor import (
    neighbor_capacity,
)
from .features import (
    GraphFeatures,
)
from .se import (
    TypeEmbeddingBlock,
    remap_type_embedding,
)
from .se_angular import (
    AngularRows,
    angular_pairs,
    angular_rows,
    angular_terms,
    has_angular_mean,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.update_sel import (
        UpdateSel,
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
    vacant = vacant_neighbor_types(graph, atype, 1)
    neigh = xp_take_rows(xp.concat((neigh, vacant)), rows.index)
    zero = xp.zeros((1, 1), dtype=sw.dtype, device=array_api_compat.device(sw))
    sw = xp.concat((sw, zero))
    return neigh, xp_take_rows(sw, rows.index)


class DescrptBlockSeTTebd(TypeEmbeddingBlock):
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
        One limit shared by all atom types, equal to the sum for a list.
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
        In strip mode, multiply the type-pair gate by both neighbor switches.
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
        self.tebd_dim = tebd_dim
        self.tebd_input_mode = tebd_input_mode
        self.set_davg_zero = set_davg_zero
        self.activation_function = activation_function
        self.precision = precision
        self.resnet_dt = resnet_dt
        self.env_protection = env_protection
        self.smooth = smooth

        if isinstance(sel, int):
            sel = [sel]

        self.ntypes = ntypes
        self.sel = sel
        self.nnei = neighbor_capacity(sel)
        self._init_environment(exclude_types, self.tebd_dim * 2, seed, trainable)

    @property
    def dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.neuron[-1]

    def strip_type_table(self, type_embedding: Array) -> Array:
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
        assert self.embeddings_strip is not None
        return self.embeddings_strip[0](xp.reshape(table, (-1, 2 * dim)))

    def _strip_embedding(
        self,
        dot: Array,
        type_i: Array,
        type_j: Array,
        sw_i: Array,
        sw_j: Array,
        type_embedding: Array,
        type_table: Array | None,
        angular_lookup: Callable[[Array], Array] | None,
    ) -> Array:
        """Embed scalar dot products and apply ordered type-pair gates."""
        xp = array_api_compat.array_namespace(dot)
        if angular_lookup is None:
            angular = self.embeddings[0](dot)
        else:
            flat = angular_lookup(xp.reshape(dot, (-1, 1)))
            angular = xp.reshape(flat, (*dot.shape[:-1], self.neuron[-1]))
        if type_table is None:
            type_table = self.strip_type_table(type_embedding)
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
            values = self.embeddings[0](inputs)
        else:
            neigh = remap_atype_to_padding(neigh, type_embedding.shape[0])
            values = self._strip_embedding(
                pairs.dot,
                xp_take_rows(neigh, pairs.q),
                xp_take_rows(neigh, pairs.k),
                xp_take_rows(sw, pairs.q),
                xp_take_rows(sw, pairs.k),
                type_embedding,
                type_table,
                angular_lookup,
            )
        total = pairs.reduce(values, atype.shape[0])
        return self._normalize_pairs(total)

    def _normalize_pairs(self, total: Array) -> Array:
        """Scale by the number of ordered slots before narrowing the result."""
        xp = array_api_compat.array_namespace(total)
        dtype = get_xp_precision(xp, self.precision)
        return xp.astype(total * (1.0 / self.nnei / self.nnei), dtype, copy=False)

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
    ) -> tuple[Array, None, None, None, Array]:
        xp = array_api_compat.array_namespace(nlist, coord_ext, atype_ext)
        # nf x nloc x nnei x 4
        dmatrix, _, sw = self.env_mat(
            coord_ext,
            atype_ext,
            nlist,
            self.mean[...],
            self.stddev[...],
        )
        nf, nloc, nnei, _ = dmatrix.shape
        keep = xp.astype(self.emask(nlist, atype_ext), xp.bool)
        valid = keep & (nlist != -1)
        sw = xp.where(valid[..., None], sw, xp.zeros_like(sw))
        sw = xp.reshape(sw, (nf * nloc, nnei, 1))
        directions = dmatrix[..., 1:] * xp.astype(keep[..., None], dmatrix.dtype)
        directions = xp.reshape(directions, (nf * nloc, nnei, 3))
        # The ordered square of a mixed neighborhood includes its diagonal.
        dot = xp.sum(
            directions[:, :, None, :] * directions[:, None, :, :],
            axis=-1,
            keepdims=True,
        )
        neighbor = self._slot_type_inputs(nlist, valid, atype_ext, atype_embd_ext)
        if self.tebd_input_mode == "concat":
            shape = (nf * nloc, nnei, nnei, self.tebd_dim)
            inputs = xp.concat(
                [
                    dot,
                    xp.broadcast_to(neighbor[:, :, None, :], shape),
                    xp.broadcast_to(neighbor[:, None, :, :], shape),
                ],
                axis=-1,
            )
            gg = self.embeddings[0](inputs)
        else:
            assert type_embedding is not None
            nei_type = remap_atype_to_padding(neighbor, type_embedding.shape[0])
            gg = self._strip_embedding(
                dot,
                nei_type[:, :, None],
                nei_type[:, None, :],
                sw[:, :, None, :],
                sw[:, None, :, :],
                type_embedding,
                type_table,
                angular_lookup,
            )

        total = self._normalize_pairs(xp.sum(angular_terms(dot, gg), axis=(1, 2)))
        result = xp.reshape(total, (nf, nloc, self.neuron[-1]))
        return result, None, None, None, sw

    def serialize(self) -> dict:
        """Record the ordered angular embedding and its type gates."""
        return {
            "@class": "Descriptor",
            "type": "se_e3_tebd",
            "@version": 1,
            "rcut": self.rcut,
            "rcut_smth": self.rcut_smth,
            "sel": self.sel,
            "ntypes": self.ntypes,
            "neuron": self.neuron,
            "tebd_dim": self.tebd_dim,
            "tebd_input_mode": self.tebd_input_mode,
            "set_davg_zero": self.set_davg_zero,
            "activation_function": self.activation_function,
            "resnet_dt": self.resnet_dt,
            "precision": precision_name(self.precision),
            "exclude_types": self.exclude_types,
            "env_protection": self.env_protection,
            "smooth": self.smooth,
            "env_mat": self.env_mat.serialize(),
            **self.embedding_variables(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptBlockSeTTebd":
        """Deserialize from dict."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        data.pop("type")
        state = cls.pop_embedding_variables(data)
        block = cls(**data)
        block._restore_embeddings(*state)
        return block


@BaseDescriptor.register("se_e3_tebd")
class DescrptSeTTebd(BaseDescriptor):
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
            Widths of the embedding layers.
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
            Activation function of the embedding network.
    env_protection: float
            Protection parameter to prevent division by zero errors during environment matrix calculations.
    exclude_types : list[tuple[int, int]]
            The excluded pairs of types which have no interaction with each other.
            For example, `[[0, 1]]` means no interaction between type 0 and type 1.
    precision
            Precision of the embedding network parameters.
    trainable
            If the weights of embedding net are trainable.
    seed
            Random seed for initializing the network parameters.
    type_map: list[str], Optional
            Element names in type-map order.
    concat_output_tebd: bool
            Whether to concat type embedding at the output of the descriptor.
    use_econf_tebd: bool, Optional
            Whether to use electronic configuration type embedding.
    use_tebd_bias : bool, Optional
            Whether to use bias in the type embedding layer.
    smooth: bool
            In strip mode, multiply the type-pair gate by both neighbor switches.

    """

    _block_cls = DescrptBlockSeTTebd
    _type_embedding_cls = TypeEmbedNet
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
        self.se_ttebd = self._block_cls(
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
        self.type_embedding = self._type_embedding_cls(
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
        # A compressed record may include precomputed ordered type-pair gates.
        set_buffer(self, "type_embd_data", None)

    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        return self.se_ttebd.get_rcut()

    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        return self.se_ttebd.get_rcut_smth()

    def get_sel(self) -> list[int]:
        """Return the capacities whose sum limits the mixed neighborhood."""
        return self.se_ttebd.get_sel()

    def supports_graph_vacuum(self) -> bool:
        """Isolated centers retain all normalized vacant slots."""
        return True

    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return self.se_ttebd.get_ntypes()

    def get_type_map(self) -> list[str] | None:
        """Return the element names in type-index order, if available."""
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
        """All atom types share one neighbor list."""
        return self.se_ttebd.mixed_types()

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor has message passing."""
        return self.se_ttebd.has_message_passing()

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether external neighbor rows require sorting by distance."""
        return self.se_ttebd.need_sorted_nlist_for_lower()

    def get_env_protection(self) -> float:
        """Returns the protection of building environment matrix."""
        return self.se_ttebd.get_env_protection()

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
        """Estimate the three-body environment statistics on demand."""
        return self.se_ttebd.compute_input_stats(merged, path)

    def set_stat_mean_and_stddev(
        self,
        mean: Array,
        stddev: Array,
    ) -> None:
        """Update mean and stddev for descriptor."""
        self.se_ttebd.set_stat_mean_and_stddev(mean, stddev)

    def get_stat_mean_and_stddev(self) -> tuple[Array, Array]:
        """Get mean and stddev for descriptor."""
        return self.se_ttebd.get_stat_mean_and_stddev()

    def _environment_blocks(self) -> tuple[DescrptBlockSeTTebd]:
        return (self.se_ttebd,)

    def change_type_map(
        self,
        type_map: list[str],
        model_with_new_type_stat: Optional["DescrptSeTTebd"] = None,
    ) -> None:
        """Remap statistics and rebuild compressed gates for ordered type pairs."""
        remap_type_embedding(self, type_map, self.se_ttebd, model_with_new_type_stat)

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
        """Return the descriptor, three None entries and neighbor switches.

        The descriptor has shape (nf, nloc, dim_out). When ``concat_output_tebd``
        is enabled, dim_out includes tebd_dim additional features. Switches
        have shape (nf * nloc, nnei, 1).
        """
        xp = array_api_compat.array_namespace(nlist, coord_ext, atype_ext)
        type_embedding = self.type_embedding()
        atype_embd_ext = take_type_embedding(type_embedding, atype_ext)
        grrg, _, _, _, sw = self.se_ttebd(
            nlist,
            coord_ext,
            atype_ext,
            atype_embd_ext,
            mapping=None,
            type_embedding=type_embedding,
            angular_lookup=self._angular_lookup(),
            type_table=self.type_embd_data,
        )
        if self.concat_output_tebd:
            grrg = xp.concat([grrg, atype_embd_ext[:, : nlist.shape[1], :]], axis=-1)
        return grrg, None, None, None, sw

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
        including the positions of pairs masked by the model. Vacant slots
        use the padding type unless the graph specifies a query type.
        The invariants have shape (N, dim_out) and no rotation matrix.
        """
        xp = array_api_compat.array_namespace(atype)
        if type_embedding is None:
            type_embedding = self.type_embedding()
        slots = mixed_slots(graph, atype.shape[0], preserve_holes=True)
        result = self.se_ttebd(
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
        """Extend the block record with the type embedding and optional tables."""
        data = self.se_ttebd.serialize()
        data["@version"] = 2 if self.compress else 1
        data.update(
            concat_output_tebd=self.concat_output_tebd,
            use_econf_tebd=self.use_econf_tebd,
            type_map=self.type_map,
            type_embedding=self.type_embedding.serialize(),
            trainable=self.trainable,
        )
        if self.compress:
            tables = spline_variables(self)
            if self.type_embd_data is not None:
                tables["type_embd_data"] = to_numpy_array(self.type_embd_data)
            data["compress"] = {"@variables": tables}
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptSeTTebd":
        """Deserialize from dict."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 2, 1)
        data.pop("@class")
        data.pop("type")
        state = cls._block_cls.pop_embedding_variables(data)
        type_embedding = data.pop("type_embedding")
        compress = data.pop("compress", None)
        obj = cls(**data)
        obj.type_embedding = cls._type_embedding_cls.deserialize(type_embedding)
        obj.se_ttebd._restore_embeddings(*state)
        if compress is not None:
            tables = compress["@variables"]
            load_splines(obj, tables)
            obj.compress = True
            set_buffer(obj, "type_embd_data", tables.get("type_embd_data"))
        return obj

    @classmethod
    def update_sel(cls, config: dict, selector: "UpdateSel") -> dict:
        """Resolve the total three-body neighborhood capacity."""
        sel = selector.capacity(config, mixed_type=True)
        return {**config, "sel": sel}
