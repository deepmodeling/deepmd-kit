# SPDX-License-Identifier: LGPL-3.0-or-later
"""State, species-resolved environment rows and graph reductions for SE descriptors."""

from __future__ import (
    annotations,
)

import itertools
from abc import (
    abstractmethod,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    NoReturn,
)

import array_api_compat
import numpy as np
import torch

from deepmd.dpmodel.compression.records import (
    load_splines,
    spline_variables,
)
from deepmd.dpmodel.compression.tables import (
    build_tables,
)
from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.dpmodel.definition.precision import (
    PRECISION_DICT,
    precision_name,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.blocks.normalization import (
    DescriptorBlock,
    neighbor_capacity,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
    CompressionSettings,
    EnvironmentDescriptor,
    SelectableDescriptor,
)
from deepmd.dpmodel.elements.type_map import (
    map_pair_exclude_types,
    source_rows_for_target_types,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    EnvMat,
    slot_env_mat,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.selection import (
    ordered_type_mask,
    type_slots,
)
from deepmd.dpmodel.nn.layers.network import (
    EmbeddingNet,
    NetworkCollection,
)
from deepmd.dpmodel.nn.state.module import (
    parameter_list,
    set_buffer,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.stats.env_mat import (
    compute_env_stats,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_add_at,
    xp_index_iota,
    xp_take_along_axis,
    xp_take_rows,
)
from deepmd.tensors.segments import (
    segment_sum,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.stats.samples import (
        StatCache,
    )
    from deepmd.train.prepare.neighbors import (
        UpdateSel,
    )


class TypeEmbeddingBlock(DescriptorBlock):
    """Shared scalar and type networks of attention and three-body blocks."""

    _vacancy_channels = slice(None)

    def uses_first_atom_type(self) -> bool:
        """Whether a mixed vacancy reads a type with a nonzero coefficient.

        Smooth strip gates vanish at a vacant slot. When every relevant
        mean vanishes the normalized zero geometry contributes nothing.
        Resolve this once with the selected statistics before evaluation.
        """
        if self.ntypes == 1 or (self.tebd_input_mode == "strip" and self.smooth):
            return False
        xp = array_api_compat.array_namespace(self.mean)
        return bool(xp.any(self.mean[..., self._vacancy_channels] != 0))

    def _init_environment(
        self,
        exclude_types: list[tuple[int, int]],
        type_width: int,
        seed: int | list[int] | None,
        trainable: bool,
    ) -> None:
        """Prepare shared neighbor masks, embedding networks and normalization."""
        mode = self.tebd_input_mode
        if mode not in ("concat", "strip"):
            raise ValueError(
                f"tebd_input_mode must be 'concat' or 'strip', got {mode!r}."
            )

        def embedding(width: int, index: int) -> NetworkCollection:
            return NetworkCollection(
                ndim=0,
                ntypes=self.ntypes,
                network_type="embedding_network",
                networks=[
                    EmbeddingNet(
                        width,
                        self.neuron,
                        self.activation_function,
                        self.resnet_dt,
                        self.precision,
                        seed=child_seed(seed, index),
                        trainable=trainable,
                    )
                ],
            )

        self.emask = PairExclusions(self.ntypes, exclude_types)
        self.embeddings = embedding(1 + type_width if mode == "concat" else 1, 0)
        self.embeddings_strip = embedding(type_width, 1) if mode == "strip" else None
        self.env_mat = EnvMat(self.rcut, self.rcut_smth, protection=self.env_protection)
        shape = (self.ntypes, self.nnei, 4)
        dtype = PRECISION_DICT[self.precision]
        self.set_stat_mean_and_stddev(
            np.zeros(shape, dtype=dtype), np.ones(shape, dtype=dtype)
        )

    def _slot_type_inputs(
        self,
        nlist: Array,
        valid: Array,
        atype_ext: Array,
        atype_embd_ext: Array | None,
    ) -> Array:
        """Gather mixed slot types or embeddings at frame-local indices.

        Vacant slots use index zero in their own frame. Their normalized
        environment can contribute even when the raw geometry is zero.
        """
        xp = array_api_compat.array_namespace(nlist, atype_ext)
        nf, nloc, nnei = nlist.shape
        # Gather within each frame so the same indexing also covers nall == nloc.
        indices = xp.reshape(
            xp.where(valid, nlist, xp.zeros_like(nlist)), (nf, nloc * nnei)
        )
        if self.tebd_input_mode == "strip":
            types = xp_take_along_axis(atype_ext, indices, axis=1)
            return xp.reshape(types, (nf * nloc, nnei))

        assert atype_embd_ext is not None
        index = xp.broadcast_to(indices[..., None], (nf, nloc * nnei, self.tebd_dim))
        values = xp_take_along_axis(atype_embd_ext, index, axis=1)
        return xp.reshape(values, (nf * nloc, nnei, self.tebd_dim))

    def get_sel(self) -> list[int]:
        """Return the capacities whose sum limits the mixed neighborhood."""
        return self.sel

    def get_ntypes(self) -> int:
        return self.ntypes

    def get_rcut(self) -> float:
        return self.rcut

    def get_rcut_smth(self) -> float:
        return self.rcut_smth

    def get_env_protection(self) -> float:
        return self.env_protection

    def get_dim_emb(self) -> int:
        """Return the width of the scalar embedding network."""
        return self.neuron[-1]

    def get_dim_out(self) -> int:
        return self.dim_out

    @property
    def dim_in(self) -> int:
        """Return the number of type embedding channels per atom."""
        return self.tebd_dim

    @property
    def dim_emb(self) -> int:
        return self.get_dim_emb()

    def mixed_types(self) -> bool:
        """All atom types share one neighbor list."""
        return True

    def has_message_passing(self) -> bool:
        """Embedding each center requires only its own neighborhood."""
        return False

    def need_sorted_nlist_for_lower(self) -> bool:
        """Explicit slots retain their original ranks."""
        return False

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: StatCache | None = None,
    ) -> None:
        """Count vacant and excluded slots in the environment statistics."""
        compute_env_stats(self, merged, path)

    @abstractmethod
    def strip_type_table(self, type_embedding: Array) -> Array:
        """Return type gates in the order used by this block's embedding."""

    def structure_signature(self) -> dict:
        """Describe the scalar embedding, its type gates and neighborhood rules."""
        return {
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
        }

    def embedding_variables(self) -> dict:
        """Record the scalar and optional type networks with their input statistics."""
        data = {
            "embeddings": {**self.embeddings.serialize(), "ntypes": self.ntypes},
            "@variables": {
                "davg": to_numpy_array(self.mean),
                "dstd": to_numpy_array(self.stddev),
            },
        }
        if self.embeddings_strip is not None:
            data["embeddings_strip"] = {
                **self.embeddings_strip.serialize(),
                "ntypes": self.ntypes,
            }
        return data

    @staticmethod
    def pop_embedding_variables(data: dict) -> tuple[dict, dict, dict | None]:
        """Separate the block's state from its constructor arguments."""
        data.pop("env_mat")
        return (
            data.pop("@variables"),
            data.pop("embeddings"),
            data.pop("embeddings_strip", None),
        )

    def _restore_embeddings(
        self, variables: dict, embeddings: dict, embeddings_strip: dict | None
    ) -> None:
        """Restore statistics and networks in the declared type embedding mode."""
        self.set_stat_mean_and_stddev(variables["davg"], variables["dstd"])
        self.embeddings = NetworkCollection.deserialize(embeddings)
        if self.tebd_input_mode == "strip":
            if embeddings_strip is None:
                raise ValueError("Missing type embedding network for strip mode.")
            self.embeddings_strip = NetworkCollection.deserialize(embeddings_strip)


def vacant_neighbor_types(graph: NeighborGraph, atype: Array, owner: Array) -> Array:
    """Resolve the type of each vacant mixed slot in its owner's frame.

    Explicit neighbor lists address the first atom of the frame. Query
    neighborhoods prescribe a single reserved type for all vacancies.
    """
    xp = array_api_compat.array_namespace(atype)
    if graph.selection is not None and graph.selection.vacant_type >= 0:
        return xp.full_like(owner, graph.selection.vacant_type, dtype=atype.dtype)
    offsets = xp.cumulative_sum(graph.n_node, include_initial=True)
    frames = xp.searchsorted(offsets[1:-1], owner, side="right")
    first = xp_take_rows(offsets, frames)
    if graph.selection is not None and graph.selection.first_atom_type is not None:
        # Isolated reference frames follow the physical frames. Each one
        # keeps its own element even when the domain has no physical rows.
        supplied = xp.astype(graph.selection.first_atom_type, atype.dtype, copy=False)
        count = supplied.shape[0]
        indices = xp.where(frames < count, frames, first + count)
        return xp_take_rows(xp.concat((supplied, atype)), indices)
    return xp_take_rows(atype, first)


def refresh_type_table(descriptor: Any, block: TypeEmbeddingBlock) -> None:
    """Rebuild frozen gates after the descriptor changes its type embedding."""
    if descriptor.compress:
        with torch.no_grad():
            gates = block.strip_type_table(descriptor.type_embedding())
        set_buffer(descriptor, "type_embd_data", gates)


def remap_type_embedding(
    descriptor: Any,
    type_map: list[str],
    block: TypeEmbeddingBlock,
    source: BaseDescriptor | None,
) -> None:
    """Remap an embedding, its environment statistics and any frozen type gates."""
    descriptor.validate_type_map(type_map, source)
    indices = source_rows_for_target_types(descriptor.type_map, type_map)
    source_block = None
    if source is not None and any(index < 0 for index in indices):
        source_block = source._environment_blocks()[0]
    descriptor.type_embedding.change_type_map(type_map)
    descriptor.type_map = type_map
    block.remap_types(
        indices, map_pair_exclude_types(block.exclude_types, indices), source_block
    )
    refresh_type_table(descriptor, block)


class TabulatedSE:
    """Evaluate SE embeddings using frozen tables on graph edges or edge pairs."""

    _angular = False

    def validate_compression(self) -> None:
        """Check that the model still holds uncompressed embeddings."""
        if self.compress:
            raise ValueError("Compression is already enabled.")

    def tabulated_functions(self) -> Iterator[dict]:
        """Identify stripped type gates and nonempty scalar spline networks."""
        if getattr(self, "type_embd_data", None) is not None:
            yield {"buffer": "type_embd_data", "function": "type_embedding"}
        for index, bounds in enumerate(getattr(self, "compress_info", ())):
            if not self.compress_data[index].numel():
                continue
            lower, upper, end, fine, coarse = bounds[:5].tolist()
            yield {
                "buffer": f"compress_data.{index}",
                "function": "angular_embedding"
                if self._angular
                else "radial_embedding",
                "grid": {
                    "start": -end if self._angular else lower,
                    "end": end,
                    "fine_bounds": [lower, upper],
                    "fine_stride": fine,
                    "coarse_stride": coarse,
                },
            }

    def _bind_splines(self, data: list, info: list) -> None:
        """Keep coefficients with the model and grid metadata on the host."""
        self.compress_data = parameter_list(self, data, trainable=False).train(
            self.training
        )
        bounds = (torch.as_tensor(row, device="cpu") for row in info)
        self.compress_info = parameter_list(self, bounds, trainable=False).train(
            self.training
        )


class AttentionDescriptor(TabulatedSE, SelectableDescriptor):
    """Bind the type table and optional radial splines of a stripped embedding."""

    _check_compression_exclusions = False

    def validate_compression(self) -> None:
        """Check the tabulation prerequisites without binding weights."""
        super().validate_compression()
        block = self._compression_block()
        block.validate_compression(check_exclusions=self._check_compression_exclusions)

    @torch.no_grad()
    def _prepare_compression(self, settings: CompressionSettings) -> Callable[[], None]:
        """Precompute type gates and tabulate radial embeddings without attention."""
        block = self._compression_block()
        return prepare_embedding_tables(
            self, block, settings, tabulate=block.tabulates_radial_embedding()
        )


class SpeciesSE(TabulatedSE, EnvironmentDescriptor):
    """Species-indexed scalar networks and normalized slots of SE-A, SE-R and SE-T."""

    def __init__(
        self,
        *,
        rcut: float,
        rcut_smth: float,
        sel: list[int],
        ntypes: int | None,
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
        super().__init__()
        self.rcut = rcut
        self.rcut_smth = rcut_smth
        self.sel = sel
        self.nnei = neighbor_capacity(sel)
        self.ntypes = len(sel)
        for name, count in (
            ("ntypes", ntypes),
            ("type_map", len(type_map) if type_map is not None else None),
        ):
            if count is not None and count != self.ntypes:
                raise ValueError(
                    f"Expected one sel entry per species ({count} from {name}), got {sel}."
                )
        self.neuron = neuron
        self.resnet_dt = resnet_dt
        self.trainable = trainable
        self.env_protection = env_protection
        self.set_davg_zero = set_davg_zero
        self.activation_function = activation_function
        self.precision = precision
        self.type_map = type_map
        self.compress = False
        self.emask = PairExclusions(self.ntypes, exclude_types)

        # The seed enumerates the Cartesian product with the last species
        # varying fastest. NetworkCollection stores the first species fastest.
        embeddings = NetworkCollection(
            ntypes=self.ntypes, ndim=ndim, network_type="embedding_network"
        )
        for index, key in enumerate(itertools.product(range(self.ntypes), repeat=ndim)):
            embeddings[key] = EmbeddingNet(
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
        self.sel_cumsum = [0, *np.cumsum(sel).tolist()]

    def supports_ranked_neighbors(self) -> bool:
        """Evaluate distance-ranked species slots within the cutoff."""
        return True

    @property
    def exclude_types(self) -> list[tuple[int, int]]:
        """Return exclusions in the order used by the portable record."""
        return self.emask.ordered_pairs

    def reinit_exclude(
        self, exclude_types: list[list[int]] | list[tuple[int, int]] = []
    ) -> None:
        self.emask.reinit(self.ntypes, exclude_types)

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

    def need_sorted_nlist_for_lower(self) -> bool:
        """External rows need no distance ordering before species selection."""
        return False

    def get_env_protection(self) -> float:
        """Return the distance offset in the reciprocal radial feature."""
        return self.env_protection

    def get_dim_emb(self) -> int:
        """Return the number of channels in each species embedding."""
        return self.neuron[-1]

    def get_ntypes(self) -> int:
        """Return the number of species."""
        return self.ntypes

    def get_type_map(self) -> list[str] | None:
        """Return the element names in network order, if specified."""
        return self.type_map

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: StatCache | None = None,
    ) -> None:
        """Estimate per-species environment statistics from samples or a cache."""
        compute_env_stats(self, merged, path)

    def set_stat_mean_and_stddev(self, mean: Array, stddev: Array) -> None:
        """Set the per-species normalization for all occupied and vacant slots."""
        set_buffer(self, "davg", mean)
        set_buffer(self, "dstd", stddev)

    def get_stat_mean_and_stddev(self) -> tuple[Array, Array]:
        """Return the slot offsets and scales."""
        return self.davg, self.dstd

    def _environment_blocks(self) -> tuple[SpeciesSE]:
        return (self,)

    def validate_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> NoReturn:
        """Species-indexed networks require their original element order."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support changing the type map."
        )

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any = None
    ) -> NoReturn:
        self.validate_type_map(type_map)

    def structure_signature(self) -> dict:
        """Return the static settings of the species-indexed embeddings."""
        return {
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
            "precision": precision_name(self.precision),
            "type_map": self.type_map,
        }

    def _serialize(self, kind: str) -> dict:
        """Record the species networks and slot statistics in type order."""
        data = {
            "@class": "Descriptor",
            "type": kind,
            "@version": 3 if self.compress else 2,
            **self.structure_signature(),
            "env_mat": self.env_mat.serialize(),
            "embeddings": self.embeddings.serialize(),
            "@variables": {
                "davg": to_numpy_array(self.davg),
                "dstd": to_numpy_array(self.dstd),
            },
        }
        if self.compress:
            data["compress"] = {"@variables": spline_variables(self)}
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
        obj.embeddings = NetworkCollection.deserialize(embeddings)
        if compress is not None:
            load_splines(obj, compress["@variables"])
            obj.compress = True
        return obj

    @classmethod
    def update_sel(cls, config: dict, selector: UpdateSel) -> dict:
        """Resolve the neighbor capacity for each species."""
        sel = selector.capacity(config, mixed_type=False)
        return {**config, "sel": sel}

    @torch.no_grad()
    def _prepare_compression(self, settings: CompressionSettings) -> Callable[[], None]:
        """Tabulate the species networks in checkpoint order."""
        return prepare_embedding_tables(self, self, settings, angular=self._angular)


def prepare_embedding_tables(
    descriptor: BaseDescriptor,
    block: SpeciesSE | TypeEmbeddingBlock,
    settings: CompressionSettings,
    *,
    angular: bool = False,
    tabulate: bool = True,
) -> Callable[[], None]:
    """Prepare splines and optional stripped type gates on the weight device."""
    tables = build_tables(block, *settings, angular=angular) if tabulate else None
    gates = None
    if isinstance(block, TypeEmbeddingBlock):
        gates = block.strip_type_table(descriptor.type_embedding())

    def bind() -> None:
        if tables is not None:
            data, info = tables
            load_splines(descriptor, {"compress_data": data, "compress_info": info})
        if gates is not None:
            set_buffer(descriptor, "type_embd_data", gates)
            if not angular:
                descriptor.geo_compress = tabulate
        descriptor.compress = True

    return bind


class RadialEmbeddingSE(SpeciesSE):
    """SE-A and SE-R embed radial inputs indexed by neighbor or center-neighbor type."""

    type_one_side: bool

    def response_layers(
        self, graph: NeighborGraph, atype: Array
    ) -> tuple[Array, tuple[float, ...]]:
        """Only occupied slots have a coordinate path after normalization."""
        keep = ordered_type_mask(graph, atype, self.sel)
        if self.emask.excluded_pair_count:
            keep = keep & self.emask.edge_keep_mask(graph.edge_index, atype)
        return keep, (self.rcut,)

    def parameter_types(self) -> Iterator[tuple[Array, set[int], set[int]]]:
        """Select by center, including the normalized vacant rows of each slot block."""
        centers = set(range(self.ntypes))
        for neighbor, width in enumerate(self.sel):
            for center in range(1 if self.type_one_side else self.ntypes):
                key = (neighbor,) if self.type_one_side else (center, neighbor)
                selected = centers if self.type_one_side else {center}
                types = selected if width else set()
                for parameter in self.embeddings[key].parameters():
                    yield parameter, types, types

    def structure_signature(self) -> dict:
        """Identify the species indices used by each radial embedding."""
        return {
            **super().structure_signature(),
            "type_one_side": self.type_one_side,
            "spin": self.spin,
        }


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
    keep = None
    if descriptor.emask.excluded_pair_count:
        edge_keep = descriptor.emask.edge_keep_mask(graph.edge_index, atype)
        keep = xp.astype(xp_take_rows(edge_keep, edges), xp.bool)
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
        keep=keep,
    )
    env = rows.env
    vacant = rows.vacant()
    if keep is not None:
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
    lookup: Callable = tabulate_points,
) -> Array:
    """Evaluate scalar inputs in the species network or its tabulated form."""
    if not descriptor.compress:
        return descriptor.embeddings[key](inputs)

    # Tables follow NetworkCollection order, with the first species varying
    # fastest. A fully excluded network can have an empty table in a record.
    index = descriptor.embeddings.slot_index(key)
    table = descriptor.compress_data[index]
    xp = array_api_compat.array_namespace(inputs)
    shape = (*inputs.shape[:-1], descriptor.neuron[-1])
    if array_api_compat.size(table) == 0:
        return xp.zeros(
            shape,
            dtype=inputs.dtype,
            device=array_api_compat.device(inputs),
        )
    values = lookup(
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
    lookup: Callable,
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
        values = se_embedding(descriptor, (species,), inputs, lookup=lookup)
        # The explicit stop keeps the data-dependent edge count in the
        # slice bounds used by the graph compiler.
        real = values[size : values.shape[0], :]
        return xp.reshape(values[:size, :], (ntypes, width, ng)), real

    centers = xp_take_rows(atype, group.dst)
    real = xp.zeros(
        (centers.shape[0], ng),
        dtype=radial.dtype,
        device=array_api_compat.device(radial),
    )
    vacant = []
    # Keep a fixed edge axis to avoid synchronizing on per-species counts.
    for ti in range(ntypes):
        selected = centers == ti
        inputs = xp.concat((slots[ti, :, :], radial), axis=0)
        values = se_embedding(descriptor, (ti, species), inputs, lookup=lookup)
        vacant.append(values[:width, :])
        occupied = values[width : values.shape[0], :]
        real = xp.where(selected[:, None], occupied, real)
    return xp.stack(vacant, axis=0), real


def moment_input(value: Array) -> Array:
    """Accumulate products and sums in at least single precision before normalization."""
    xp = array_api_compat.array_namespace(value)
    return xp.astype(value, xp.result_type(value.dtype, xp.float32), copy=False)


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
    lookup: Callable,
) -> Array:
    """Accumulate occupied rows into each center's vacant-slot contribution."""
    vacant, real = _embed(descriptor, species, group, atype, lookup)
    vacant, real = moment_input(vacant), moment_input(real)
    if radial_only:
        return xp_add_at(_vacant_sum(vacant, atype, group.count), group.dst, real)

    product = moment_input(group.vacant)[..., :, None] * vacant[..., None, :]
    missing = _vacant_sum(product, atype, group.count)
    return project_edges(group.dst, group.count, moment_input(group.env), real, missing)


def se_graph_sum(
    descriptor: RadialEmbeddingSE,
    graph: NeighborGraph,
    atype: Array,
    *,
    radial_only: bool,
    lookup: Callable,
) -> Array:
    """Accumulate G for SE-R or GᵀR for SE-A before normalizing by slot count."""
    groups = se_graph_env(descriptor, graph, atype, radial_only=radial_only)
    total = sum(
        _species_sum(descriptor, tt, group, atype, radial_only, lookup)
        for tt, group in enumerate(groups)
    )
    if radial_only:
        return total
    xp = array_api_compat.array_namespace(total)
    return xp.matrix_transpose(total)
