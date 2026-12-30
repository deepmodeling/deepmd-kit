# SPDX-License-Identifier: LGPL-3.0-or-later
from abc import (
    abstractmethod,
)
from collections.abc import (
    Callable,
)
from typing import (
    Any,
    ClassVar,
    NamedTuple,
)

import array_api_compat

from deepmd.data.paths import (
    DPPath,
)
from deepmd.dpmodel.array_api import (
    Array,
    NativeOP,
    xp_take_along_axis,
)
from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.elements.type_map import (
    remap_type_rows,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.stats import (
    StatItem,
)


def neighbor_capacity(sel: list[int], name: str = "sel") -> int:
    """Return the normalization width of a slot-based descriptor."""
    count = sum(sel)
    if count <= 0 or any(n < 0 for n in sel):
        raise ValueError(
            f"{name} must have nonnegative entries and a positive total, got {sel}."
        )
    return count


def validate_axis_neuron(axis_neuron: int, width: int, name: str) -> None:
    """Check that a Gram projection can select the requested feature columns."""
    if not 0 <= axis_neuron <= width:
        raise ValueError(
            f"Expected 0 <= axis_neuron <= {name}, got axis_neuron={axis_neuron} "
            f"and {name}={width}."
        )


class DescriptorOp(NativeOP):
    """A descriptor or constituent block with graph and neighbor-slot inputs."""

    # Statistics merging reads the same two constraints on blocks and descriptors.
    set_davg_zero: bool = False
    fix_stat_std: float = 0.0
    stats: dict[str, StatItem] | None = None

    @property
    def set_stddev_constant(self) -> bool:
        """Whether the descriptor supplies a fixed scale instead of fitting it."""
        return self.fix_stat_std != 0.0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Evaluate a graph or an independently supplied table of neighbor slots."""
        graph = args[0] if args else kwargs.get("graph")
        if isinstance(graph, NeighborGraph):
            return self.call_graph(*args, **kwargs)
        return self.call(*args, **kwargs)

    @abstractmethod
    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        pass

    @abstractmethod
    def get_sel(self) -> list[int]:
        """Return the configured neighbor capacities.

        A bounded list uses one total limit for a mixed neighborhood
        or one limit per species for grouped neighbors. A full graph
        can retain every neighbor regardless of these capacities.
        """
        pass

    def get_nsel(self) -> int:
        """Return the total configured number of neighbor slots."""
        return sum(self.get_sel())

    @abstractmethod
    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        pass

    @abstractmethod
    def get_dim_out(self) -> int:
        """Returns the output dimension."""
        pass

    @abstractmethod
    def get_dim_emb(self) -> int:
        """Return the number of embedding channels."""
        pass

    @abstractmethod
    def has_message_passing(self) -> bool:
        """Returns whether the descriptor block has message passing."""

    @abstractmethod
    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether the block requires neighbors sorted by distance."""

    @abstractmethod
    def set_stat_mean_and_stddev(self, mean: Any, stddev: Any) -> None:
        """Set the normalization offsets and scales in descriptor order."""

    @abstractmethod
    def get_stat_mean_and_stddev(self) -> tuple[Any, Any]:
        """Return the normalization offsets and scales in descriptor order."""

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: DPPath | None = None,
    ) -> None:
        """Compute normalization statistics from samples or a cache.

        Provide one array dictionary per system or a callable that loads
        the samples on demand. A cache hit at ``path`` skips sampling.
        """
        raise NotImplementedError


class DescriptorBlock(DescriptorOp):
    """An internal block constructed by its enclosing descriptor."""

    local_cluster = False
    mean: Array
    stddev: Array

    _stat_buffers: ClassVar[dict[str, str]] = {
        "avg": "mean",
        "data_avg": "mean",
        "davg": "mean",
        "std": "stddev",
        "data_std": "stddev",
        "dstd": "stddev",
    }

    @property
    def initial_stddev(self) -> float:
        """Use the prescribed scale, or start at unity for fitted statistics."""
        return self.fix_stat_std or 1.0

    def get_dim_in(self) -> int:
        """Return the width of the input features."""
        return self.dim_in

    def get_stats(self) -> dict[str, StatItem]:
        """Return sampled moments, independent of the normalization buffers."""
        if self.stats is None:
            raise RuntimeError("No sampled environment statistics are available.")
        return self.stats

    def __setitem__(self, key: str, value: Array) -> None:
        set_buffer(self, self._stat_buffers[key], value)

    def __getitem__(self, key: str) -> Array:
        return getattr(self, self._stat_buffers[key])

    def set_stat_mean_and_stddev(self, mean: Array, stddev: Array) -> None:
        """Set the per-type offsets and scales in slot order."""
        set_buffer(self, "mean", mean)
        set_buffer(self, "stddev", stddev)

    def get_stat_mean_and_stddev(self) -> tuple[Array, Array]:
        """Return the normalization arrays, including those loaded from a record."""
        return self.mean, self.stddev

    @property
    def exclude_types(self) -> list[tuple[int, int]]:
        """Return the exclusions in the original order and orientation."""
        return self.emask.ordered_pairs

    def reinit_exclude(self, exclude_types: list[tuple[int, int]] = []) -> None:
        """Refresh the symmetric mask without replacing its module."""
        self.emask.reinit(self.ntypes, exclude_types)

    def remap_types(
        self,
        remap_index: list[int],
        exclude_types: list[tuple[int, int]],
        source: "DescriptorBlock | None" = None,
    ) -> None:
        """Reorder type rows and rebuild exclusions in target type order.

        Negative indices select unseen types from an appended copy of
        the target statistics. With no source, those rows use zero
        offsets and the same initial scales as the original rows.
        """
        mean, stddev = self.get_stat_mean_and_stddev()
        ntypes = len(remap_index)
        if any(index < 0 for index in remap_index):
            xp = array_api_compat.array_namespace(mean)
            if source is None:
                shape = (ntypes, *mean.shape[1:])
                device = array_api_compat.device(mean)
                extra_mean = xp.zeros(shape, dtype=mean.dtype, device=device)
                extra_stddev = xp.full(
                    shape, self.initial_stddev, dtype=stddev.dtype, device=device
                )
            else:
                extra_mean, extra_stddev = source.get_stat_mean_and_stddev()
            mean = xp.concat((mean, extra_mean), axis=0)
            stddev = xp.concat((stddev, extra_stddev), axis=0)
        self.set_stat_mean_and_stddev(
            remap_type_rows(mean, remap_index), remap_type_rows(stddev, remap_index)
        )
        self.ntypes = ntypes
        self.reinit_exclude(exclude_types)

    def share_params(
        self, base_class: Any, shared_level: int, resume: bool = False
    ) -> None:
        """Share block parameters when the implementation supports it."""
        raise NotImplementedError("This block does not implement parameter sharing.")

    @abstractmethod
    def call(
        self,
        nlist: Array,
        coord_ext: Array,
        atype_ext: Array,
        atype_embd_ext: Array | None = None,
        mapping: Array | None = None,
        type_embedding: Array | None = None,
    ) -> tuple[Array, Array | None, Array | None, Array | None, Array]:
        """Return node features, two pair features, rotation basis and switches."""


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
