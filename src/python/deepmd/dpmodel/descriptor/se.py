# SPDX-License-Identifier: LGPL-3.0-or-later
"""State, species-resolved environment rows and graph reductions for SE descriptors."""

from __future__ import (
    annotations,
)

import itertools
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    NoReturn,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
    to_numpy_array,
    xp_add_at,
    xp_index_iota,
    xp_take_rows,
)
from deepmd.dpmodel.binding import (
    layers,
    parameter_list,
    set_buffer,
)
from deepmd.dpmodel.compression.tables import (
    build_tables,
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
from deepmd.dpmodel.neighbor.graph.env import (
    slot_env_mat,
)
from deepmd.dpmodel.neighbor.graph.segment import (
    segment_sum,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    type_slots,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.precision import (
    PRECISION_DICT,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)
from deepmd.dpmodel.stats.env_mat import (
    EnvMatStatSe,
)

from .base_descriptor import (
    BaseDescriptor,
)
from .descriptor import (
    neighbor_capacity,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.data.paths import (
        DPPath,
    )
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.neighbor.update_sel import (
        UpdateSel,
    )

    from .se_t_tebd import (
        DescrptBlockSeTTebd,
        DescrptSeTTebd,
    )


def load_se_tables(descriptor: SpeciesSE | DescrptSeTTebd, variables: dict) -> None:
    """Restore the frozen spline coefficients and bounds in network order."""
    descriptor.compress_data = parameter_list(
        descriptor, variables["compress_data"], trainable=False
    )
    descriptor.compress_info = parameter_list(
        descriptor, variables["compress_info"], trainable=False
    )
    descriptor.compress = True


def se_tables(descriptor: SpeciesSE | DescrptSeTTebd) -> dict:
    """Return the spline arrays of a portable SE record."""
    return {
        "compress_data": [to_numpy_array(d) for d in descriptor.compress_data],
        "compress_info": [to_numpy_array(i) for i in descriptor.compress_info],
    }


def compute_se_stats(
    descriptor: SpeciesSE | DescrptBlockSeTTebd,
    merged: Callable[[], list[dict]] | list[dict],
    path: DPPath | None,
) -> None:
    """Normalize each element and slot in the descriptor's working precision."""
    env_mat_stat = EnvMatStatSe(descriptor)
    if path is not None:
        path = path / env_mat_stat.get_hash()
    env_mat_stat.load_or_compute_stats(merged, path)
    descriptor.stats = env_mat_stat.stats
    mean, stddev = env_mat_stat()
    offset, scale = descriptor.get_stat_mean_and_stddev()
    xp = array_api_compat.array_namespace(scale)
    device = array_api_compat.device(scale)
    if not descriptor.set_davg_zero:
        offset = xp.asarray(mean, dtype=offset.dtype, copy=True, device=device)
    scale = xp.asarray(stddev, dtype=scale.dtype, copy=True, device=device)
    descriptor.set_stat_mean_and_stddev(offset, scale)


class SpeciesSE(BaseDescriptor):
    """Species-indexed scalar networks and normalized slots of SE-A, SE-R and SE-T."""

    _pair_exclude_mask_cls = PairExcludeMask
    _tabulate_points = staticmethod(tabulate_points)
    uses_neighbor_slots = True

    def __init__(
        self,
        *,
        rcut: float,
        rcut_smth: float,
        sel: list[int],
        neuron: list[int],
        resnet_dt: bool,
        trainable: bool,
        exclude_types: list[list[int]] | list[tuple[int, int]],
        env_protection: float,
        set_davg_zero: bool,
        activation_function: str,
        precision: str,
        type_map: list[str] | None,
        seed: int | list[int] | None,
        ndim: int,
        components: int,
    ) -> None:
        self.rcut = rcut
        self.rcut_smth = rcut_smth
        self.sel = sel
        self.nnei = neighbor_capacity(sel)
        self.ntypes = len(sel)
        self.neuron = neuron
        self.resnet_dt = resnet_dt
        self.trainable = trainable
        self.env_protection = env_protection
        self.set_davg_zero = set_davg_zero
        self.activation_function = activation_function
        self.precision = precision
        self.type_map = type_map
        self.compress = False
        self.exclude_types = exclude_types
        self.emask = self._pair_exclude_mask_cls(self.ntypes, self.exclude_types)

        # The seed enumerates the Cartesian product with the last species
        # varying fastest. NetworkCollection stores the first species fastest.
        nn = layers(self)
        embeddings = nn.NetworkCollection(
            ntypes=self.ntypes, ndim=ndim, network_type="embedding_network"
        )
        for index, key in enumerate(itertools.product(range(self.ntypes), repeat=ndim)):
            embeddings[key] = nn.EmbeddingNet(
                1,
                neuron,
                activation_function,
                resnet_dt,
                precision,
                seed=child_seed(seed, index),
                trainable=trainable,
            )
        self.embeddings = embeddings
        self.env_mat = EnvMat(rcut, rcut_smth, protection=env_protection)
        shape = (self.ntypes, self.nnei, components)
        dtype = PRECISION_DICT[precision]
        self.set_stat_mean_and_stddev(
            np.zeros(shape, dtype=dtype), np.ones(shape, dtype=dtype)
        )
        self.orig_sel = sel
        self.sel_cumsum = [0, *np.cumsum(sel).tolist()]
        self.ndescrpt = self.nnei * components

    def reinit_exclude(
        self, exclude_types: list[list[int]] | list[tuple[int, int]] = []
    ) -> None:
        self.exclude_types = exclude_types
        self.emask.reinit(self.ntypes, self.exclude_types)

    def __setitem__(self, key: str, value: Array) -> None:
        if key in ("avg", "data_avg", "davg"):
            set_buffer(self, "davg", value)
        elif key in ("std", "data_std", "dstd"):
            set_buffer(self, "dstd", value)
        else:
            raise KeyError(key)

    def __getitem__(self, key: str) -> Array:
        if key in ("avg", "data_avg", "davg"):
            return self.davg
        elif key in ("std", "data_std", "dstd"):
            return self.dstd
        else:
            raise KeyError(key)

    @property
    def dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.get_dim_out()

    def get_rcut(self) -> float:
        """Return the cutoff radius in Å."""
        return self.rcut

    def get_rcut_smth(self) -> float:
        """Return the start of the smooth cutoff in Å."""
        return self.rcut_smth

    def get_sel(self) -> list[int]:
        """Return the neighbor capacity of each species."""
        return self.sel

    def supports_graph_vacuum(self) -> bool:
        """Isolated centers retain all normalized vacant slots."""
        return True

    def mixed_types(self) -> bool:
        """Use a separate neighbor quota for each species."""
        return False

    def has_message_passing(self) -> bool:
        """SE features depend only on the immediate neighborhood."""
        return False

    def has_message_passing_across_ranks(self) -> bool:
        """No layer exchanges node embeddings across ranks."""
        return False

    def need_sorted_nlist_for_lower(self) -> bool:
        """External rows need no distance ordering before species selection."""
        return False

    def get_env_protection(self) -> float:
        """Return the distance offset in the reciprocal radial feature."""
        return self.env_protection

    def share_params(
        self, base_class: Any, shared_level: int, resume: bool = False
    ) -> NoReturn:
        """Parameter sharing requires a trainable backend."""
        raise NotImplementedError

    def get_ntypes(self) -> int:
        """Return the number of species."""
        return self.ntypes

    def get_type_map(self) -> list[str] | None:
        """Return the element names in network order, if specified."""
        return self.type_map

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: DPPath | None = None,
    ) -> None:
        """Estimate per-species environment statistics from samples or a cache."""
        compute_se_stats(self, merged, path)

    def set_stat_mean_and_stddev(self, mean: Array, stddev: Array) -> None:
        """Set the per-species normalization for all occupied and vacant slots."""
        self["davg"] = mean
        self["dstd"] = stddev

    def get_stat_mean_and_stddev(self) -> tuple[Array, Array]:
        """Return the slot offsets and scales."""
        return self.davg, self.dstd

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any = None
    ) -> NoReturn:
        """Species-indexed networks require their original element order."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support changing the type map."
        )

    def _serialize(self, kind: str, **options: Any) -> dict:
        """Record the species networks and slot statistics in type order."""
        data = {
            "@class": "Descriptor",
            "type": kind,
            "@version": 3 if self.compress else 2,
            "rcut": self.rcut,
            "rcut_smth": self.rcut_smth,
            "sel": self.sel,
            "neuron": self.neuron,
            "resnet_dt": self.resnet_dt,
            "trainable": self.trainable,
            "exclude_types": self.exclude_types,
            "env_protection": self.env_protection,
            "set_davg_zero": self.set_davg_zero,
            "activation_function": self.activation_function,
            "precision": np.dtype(PRECISION_DICT[self.precision]).name,
            "env_mat": self.env_mat.serialize(),
            "embeddings": self.embeddings.serialize(),
            "@variables": {
                "davg": to_numpy_array(self.davg),
                "dstd": to_numpy_array(self.dstd),
            },
            "type_map": self.type_map,
            **options,
        }
        if self.compress:
            data["compress"] = {"@variables": se_tables(self)}
        return data

    @classmethod
    def deserialize(cls, data: dict) -> SpeciesSE:
        """Restore normalization, networks and optional spline tables."""
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 3, 1)
        data.pop("@class", None)
        data.pop("type", None)
        variables = data.pop("@variables")
        embeddings = data.pop("embeddings")
        data.pop("env_mat")
        compress = data.pop("compress", None)
        obj = cls(**data)
        obj.set_stat_mean_and_stddev(variables["davg"], variables["dstd"])
        obj.embeddings = layers(cls).NetworkCollection.deserialize(embeddings)
        if compress is not None:
            load_se_tables(obj, compress["@variables"])
        return obj

    @classmethod
    def update_sel(cls, config: dict, selector: UpdateSel) -> dict:
        """Resolve the neighbor capacity for each species."""
        sel = selector.capacity(config, mixed_type=False)
        return {**config, "sel": sel}


class RadialEmbeddingSE(SpeciesSE):
    """SE-A and SE-R embed radial inputs indexed by neighbor or center-neighbor type."""

    type_one_side: bool

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Tabulate the scalar network for each species or ordered species pair."""
        if self.compress:
            raise ValueError("Compression is already enabled.")
        self.compress_data, self.compress_info = build_tables(
            self,
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
        )
        self.compress = True


class SeGraphEnv(NamedTuple):
    """Environment rows of one species block with capacity W.

    The E selected edges have center indices ``dst`` and normalized
    rows ``env`` with shape (E, D). Each of the N centers uses the
    suffix of ``vacant`` starting at ``count``, its
    number of occupied slots. The table has shape (ntypes, W, D) and
    is indexed by center type and slot.
    The optional boolean ``keep`` identifies edges eligible for angles.
    """

    dst: Array
    count: Array
    env: Array
    vacant: Array
    keep: Array | None


def se_graph_env(
    descriptor: SpeciesSE,
    graph: NeighborGraph,
    atype: Array,
    *,
    radial_only: bool = False,
) -> Iterator[SeGraphEnv]:
    """Yield occupied and vacant rows in neighbor species order.

    The mixed cap and model pair exclusions precede species selection.
    Only occupied slots read displacements. A vacant slot has zero raw
    geometry, whereas a descriptor exclusion zeros the normalized row.
    """
    xp = array_api_compat.array_namespace(graph.edge_vec)

    # Evaluate the geometry once across species. Absolute slot numbers
    # index the statistics, while edge counts delimit the network inputs.
    groups = tuple(type_slots(graph, atype, descriptor.sel))
    edges = xp.concat([group.edges for group in groups], axis=0)
    slot = xp.concat(
        [group.slot + descriptor.sel_cumsum[tt] for tt, group in enumerate(groups)],
        axis=0,
    )
    rows = slot_env_mat(
        graph,
        atype,
        edges,
        slot,
        descriptor.davg,
        descriptor.dstd,
        descriptor.rcut,
        descriptor.rcut_smth,
        descriptor.env_protection,
        precision=descriptor.precision,
        radial_only=radial_only,
    )
    env = rows.env
    vacant = rows.vacant()
    keep = None
    if descriptor.emask.get_exclude_types():
        edge_keep = descriptor.emask.build_edge_exclude_mask(graph.edge_index, atype)
        keep = xp.astype(xp_take_rows(edge_keep, edges), xp.bool)
        env = env * xp.astype(keep[:, None], env.dtype)

    start = 0
    for tt, group in enumerate(groups):
        left, right = descriptor.sel_cumsum[tt : tt + 2]
        end = start + group.edges.shape[0]
        yield SeGraphEnv(
            rows.dst[start:end],
            group.count,
            env[start:end, :],
            vacant[:, left:right, :],
            None if keep is None else keep[start:end],
        )
        start = end


def se_embedding(
    descriptor: SpeciesSE,
    key: tuple[int, ...],
    inputs: Array,
    *,
    angular: bool = False,
) -> Array:
    """Evaluate scalar inputs in the species network or its tabulated form."""
    if not descriptor.compress:
        return descriptor.embeddings[key](inputs)

    # Tables follow NetworkCollection order, with the first species varying
    # fastest. A fully excluded network can have an empty table in a record.
    index = descriptor.embeddings._convert_key(key)
    table = descriptor.compress_data[index]
    xp = array_api_compat.array_namespace(inputs)
    shape = (*inputs.shape[:-1], descriptor.neuron[-1])
    if array_api_compat.size(table) == 0:
        return xp.zeros(
            shape,
            dtype=inputs.dtype,
            device=array_api_compat.device(inputs),
        )
    values = descriptor._tabulate_points(
        descriptor.compress_data,
        descriptor.compress_info,
        xp.reshape(inputs, (-1, 1)),
        index=index,
        angular=angular,
    )
    return xp.reshape(values, shape)


def _embed(
    descriptor: RadialEmbeddingSE,
    species: int,
    group: SeGraphEnv,
    atype: Array,
) -> tuple[Array, Array]:
    """Evaluate each vacant row once, in the same network call as the real edges."""
    xp = array_api_compat.array_namespace(group.env)
    slots = group.vacant[..., :1]
    radial = group.env[:, :1]
    ntypes, width, _ = slots.shape
    ng = descriptor.neuron[-1]
    if descriptor.type_one_side:
        size = ntypes * width
        inputs = xp.concat((xp.reshape(slots, (size, 1)), radial), axis=0)
        values = se_embedding(descriptor, (species,), inputs)
        return xp.reshape(values[:size, :], (ntypes, width, ng)), values[
            size : values.shape[0], :
        ]

    # A fixed edge axis keeps center selection independent of device-side
    # counts. Each vacant block needs only its own center network.
    centers = xp_take_rows(atype, group.dst)
    real = xp.zeros(
        (centers.shape[0], ng),
        dtype=radial.dtype,
        device=array_api_compat.device(radial),
    )
    vacant = []
    for ti in range(ntypes):
        inputs = xp.concat((slots[ti, :, :], radial), axis=0)
        values = se_embedding(descriptor, (ti, species), inputs)
        vacant.append(values[:width, :])
        real = xp.where(
            (centers == ti)[:, None], values[width : values.shape[0], :], real
        )
    return xp.stack(vacant, axis=0), real


def _vacant_sum(vacant: Array, atype: Array, count: Array) -> Array:
    """Sum the suffix of unoccupied slots for each center."""
    xp = array_api_compat.array_namespace(vacant)
    ntypes, width = vacant.shape[:2]
    # A center with k real neighbors uses slots [k, width) of its type.
    # The initial zero accounts for a completely filled block.
    rows = xp.flip(vacant, axis=1)
    sums = xp.cumulative_sum(rows, axis=1, include_initial=True)
    shape = (ntypes * (width + 1), *vacant.shape[2:])
    sums = xp.reshape(sums, shape)
    return xp_take_rows(sums, atype * (width + 1) + (width - count))


def project_edges(
    dst: Array,
    count: Array,
    env: Array,
    embedding: Array,
    missing: Array | None = None,
) -> Array:
    """Sum outer products over the neighbors of each center.

    For E edges in ``dst`` order, ``count`` gives the number of rows at each
    of N centers. The product of ``env`` with shape (E, D) and ``embedding``
    with shape (E, ng) reduces the edge axis within each block. An optional
    vacancy contribution initializes the result with shape (N, D, ng).
    """
    xp = array_api_compat.array_namespace(embedding)
    edges, ng = embedding.shape
    # Direct accumulation avoids padding and intermediate reductions for
    # small neighborhoods. Block contraction bounds the number of outer
    # products held at once when the edge axis is large or symbolic.
    terms = edges * env.shape[1] * ng
    if isinstance(terms, int) and terms <= 1 << 20:
        centers = dst
        product = env[:, :, None] * embedding[:, None, :]
    else:
        centers, product = _project_blocks(dst, count, env, embedding)
    if missing is None:
        return segment_sum(product, centers, count.shape[0])
    return xp_add_at(missing, centers, xp.astype(product, missing.dtype, copy=False))


def _project_blocks(
    dst: Array, count: Array, env: Array, embedding: Array
) -> tuple[Array, Array]:
    """Return center IDs and partial moments for blocks of adjacent edges."""
    xp = array_api_compat.array_namespace(embedding)
    edges, ng = embedding.shape
    block = 8
    # Edges are grouped by center. Each center requires at most block - 1
    # trailing zeros, so the allocation needs no device-side count readback.
    blocks = (edges + (block - 1) * count.shape[0]) // block
    # Each occupied block also needs an edge. Concrete lengths permit
    # this tighter bound for sparse species without guarding symbolic sizes.
    if isinstance(edges, int) and isinstance(blocks, int):
        blocks = min(blocks, edges)
    padding = (-count) % block
    offsets = xp.cumulative_sum(padding) - padding
    slot = xp_index_iota(dst) + xp_take_rows(offsets, dst)

    # Slot indices are unique. The first occupied row identifies the center
    # of each block, and unused blocks contribute a zero matrix to center zero.
    size = blocks * block
    centers = segment_sum(dst, slot, size)[:size:block]
    g = xp.reshape(segment_sum(embedding, slot, size), (blocks, block, ng))
    r = xp.reshape(segment_sum(env, slot, size), (blocks, block, env.shape[1]))
    return centers, xp.matmul(xp.matrix_transpose(r), g)


def _species_sum(
    descriptor: RadialEmbeddingSE,
    species: int,
    group: SeGraphEnv,
    atype: Array,
    radial_only: bool,
) -> Array:
    """Accumulate occupied rows into each center's vacant-slot contribution."""
    vacant, real = _embed(descriptor, species, group, atype)
    width = descriptor.sel[species]
    if radial_only:
        missing = _vacant_sum(vacant, atype, group.count)
        # SE-R averages each species block before weighting its share of
        # the total capacity. Both denominators include unoccupied slots.
        total = xp_add_at(missing, group.dst, real)
        mean = total / width if width else total
        return mean * (width / descriptor.nnei)

    vacant = group.vacant[..., :, None] * vacant[..., None, :]
    missing = _vacant_sum(vacant, atype, group.count)
    return project_edges(group.dst, group.count, group.env, real, missing)


def se_graph_sum(
    descriptor: RadialEmbeddingSE,
    graph: NeighborGraph,
    atype: Array,
    *,
    radial_only: bool,
) -> Array:
    """Accumulate the mean of G for SE-R or the sum of GᵀR for SE-A."""
    groups = se_graph_env(descriptor, graph, atype, radial_only=radial_only)
    total = sum(
        _species_sum(descriptor, tt, group, atype, radial_only)
        for tt, group in enumerate(groups)
    )
    if radial_only:
        return total
    xp = array_api_compat.array_namespace(total)
    return xp.matrix_transpose(total)
