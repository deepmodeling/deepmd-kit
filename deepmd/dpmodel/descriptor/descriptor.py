# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from abc import (
    abstractmethod,
)
from collections.abc import (
    Callable,
)
from typing import (
    Any,
    NamedTuple,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_take_along_axis,
)
from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.stats.environment import (
    StatItem,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.plugin import (
    PluginRegistry,
)

log = logging.getLogger(__name__)


def neighbor_capacity(sel: list[int], name: str = "sel") -> int:
    """Return the normalization width of a slot-based descriptor."""
    count = sum(sel)
    if count <= 0 or any(n < 0 for n in sel):
        raise ValueError(
            f"{name} must have nonnegative entries and a positive total, got {sel}."
        )
    return count


class DescriptorOp(NativeOP):
    """A descriptor or constituent block with graph and neighbor-slot inputs."""

    # Statistics merging reads the same two constraints on blocks and descriptors.
    set_davg_zero: bool = False
    set_stddev_constant: bool = False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Evaluate a graph or an independently supplied table of neighbor slots."""
        graph = args[0] if args else kwargs.get("graph")
        if isinstance(graph, NeighborGraph):
            return self.call_graph(*args, **kwargs)
        return self.call(*args, **kwargs)


class DescriptorBlock(DescriptorOp, PluginRegistry, registry="DescriptorBlock"):
    """A constituent block of a descriptor."""

    local_cluster = False

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls is DescriptorBlock:
            try:
                descrpt_type = kwargs["type"]
            except KeyError as e:
                raise KeyError(
                    "the type of DescriptorBlock should be set by `type`"
                ) from e
            cls = cls.get_class_by_type(descrpt_type)
        return super().__new__(cls)

    @abstractmethod
    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        pass

    @abstractmethod
    def get_nsel(self) -> int:
        """Returns the number of selected atoms in the cut-off radius."""
        pass

    @abstractmethod
    def get_sel(self) -> list[int]:
        """Returns the number of selected atoms for each type."""
        pass

    @abstractmethod
    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        pass

    @abstractmethod
    def get_dim_out(self) -> int:
        """Returns the output dimension."""
        pass

    @abstractmethod
    def get_dim_in(self) -> int:
        """Returns the input dimension."""
        pass

    @abstractmethod
    def get_dim_emb(self) -> int:
        """Returns the embedding dimension."""
        pass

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
        raise NotImplementedError

    def get_stats(self) -> dict[str, StatItem]:
        """Get the statistics of the descriptor."""
        raise NotImplementedError

    def set_stat_mean_and_stddev(
        self,
        mean: Array,
        stddev: Array,
    ) -> None:
        """Update the normalization arrays of the descriptor block.

        Parameters
        ----------
        mean
            Mean of the environment matrix.
        stddev
            Standard deviation of the environment matrix.

        Returns
        -------
        None
        """
        self["davg"] = mean
        self["dstd"] = stddev

    def get_stat_mean_and_stddev(self) -> tuple[Array, Array]:
        """Return the normalization arrays of the descriptor block.

        Returns
        -------
        tuple[Array, Array]
            Mean and standard deviation of the environment matrix.
        """
        return self["davg"], self["dstd"]

    def share_params(
        self, base_class: Any, shared_level: Any, resume: bool = False
    ) -> None:
        """
        Share the parameters of self to the base_class with shared_level during multitask training.
        If not start from checkpoint (resume is False),
        some separated parameters (e.g. mean and stddev) will be re-calculated across different classes.
        """
        raise NotImplementedError

    @abstractmethod
    def call(
        self,
        nlist: Array,
        coord_ext: Array,
        atype_ext: Array,
        atype_embd_ext: Array | None = None,
        mapping: Array | None = None,
        type_embedding: Array | None = None,
    ) -> Any:
        """Calculate DescriptorBlock."""
        pass

    @abstractmethod
    def has_message_passing(self) -> bool:
        """Returns whether the descriptor block has message passing."""

    @abstractmethod
    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether the block requires neighbors sorted by distance."""


class FeatureMapping(NamedTuple):
    """Owner indices and a validity mask shared by message-passing layers."""

    indices: Array
    valid: Array

    @classmethod
    def from_mapping(cls, mapping: Array, width: int) -> "FeatureMapping":
        """Prepare a per-frame image-to-owner mapping for feature gathers.

        Negative indices mark unmapped rows. The mask has one value per
        image, while the gather indices broadcast across the feature width.
        """
        xp = array_api_compat.array_namespace(mapping)
        valid = mapping >= 0
        owners = xp.where(valid, mapping, xp.zeros_like(mapping))
        indices = xp.broadcast_to(owners[..., None], (*mapping.shape, width))
        return cls(indices, valid[..., None])

    def gather(self, features: Array) -> Array:
        """Extend local features to image rows and zero unmapped entries."""
        xp = array_api_compat.array_namespace(features)
        extended = xp_take_along_axis(features, self.indices, axis=1)
        return xp.where(self.valid, extended, xp.zeros_like(extended))


def extend_descrpt_stat(
    des: Any, type_map: list[str], des_with_stat: Any = None
) -> None:
    r"""
    Extend the statistics of a descriptor block with types from newly provided `type_map`.

    After extending, the type related dimension of the extended statistics will have a length of
    `len(old_type_map) + len(type_map)`, where `old_type_map` represents the type map in `des`.
    The `get_index_between_two_maps()` function can then be used to correctly select statistics for types
    from `old_type_map` or `type_map`.
    Positive indices from 0 to `len(old_type_map) - 1` will select old statistics of types in `old_type_map`,
    while negative indices from `-len(type_map)` to -1 will select new statistics of types in `type_map`.

    Parameters
    ----------
    des : DescriptorBlock
        The descriptor block to be extended.
    type_map : list[str]
        The name of each type of atoms to be extended.
    des_with_stat : DescriptorBlock, Optional
        The descriptor block has additional statistics of types from newly provided `type_map`.
        If None, the default statistics will be used.
        Otherwise, the statistics provided in this DescriptorBlock will be used.

    """
    if des_with_stat is not None:
        extend_davg = des_with_stat["davg"]
        extend_dstd = des_with_stat["dstd"]
    else:
        extend_shape = [len(type_map), *list(des["davg"].shape[1:])]
        # Use array_api_compat to infer device and dtype from context
        xp = array_api_compat.array_namespace(des["davg"])
        extend_davg = xp.zeros(
            extend_shape,
            dtype=des["davg"].dtype,
            device=array_api_compat.device(des["davg"]),
        )
        extend_dstd = xp.ones(
            extend_shape,
            dtype=des["dstd"].dtype,
            device=array_api_compat.device(des["dstd"]),
        )
    xp = array_api_compat.array_namespace(des["davg"])
    des["davg"] = xp.concat([des["davg"], extend_davg], axis=0)
    des["dstd"] = xp.concat([des["dstd"], extend_dstd], axis=0)
