# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import dataclasses
from abc import (
    abstractmethod,
)
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
)
from contextlib import (
    nullcontext,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    NamedTuple,
    Self,
)

import array_api_compat
import torch

from deepmd.dpmodel.conditions.inputs import (
    common_default,
    folded_charge_state,
)
from deepmd.dpmodel.definition.names import (
    DESCRIPTOR_TYPE_ALIASES,
    j_get_type,
)
from deepmd.dpmodel.definition.precision import (
    PRECISION_DICT,
    RESERVED_PRECISION_DICT,
    get_xp_precision,
)
from deepmd.dpmodel.definition.registry import (
    AtomicComponent,
    check_graph_implementation,
)
from deepmd.dpmodel.descriptor.blocks.normalization import (
    DescriptorOp,
)
from deepmd.dpmodel.descriptor.representation.features import (
    GraphFeatures,
    TypeEmbedding,
)
from deepmd.dpmodel.elements.type_map import (
    source_rows_for_target_types,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.ownership import (
    RowExchange,
)
from deepmd.dpmodel.nn.layers.type_embed import (
    validate_econf_types,
)
from deepmd.dpmodel.nn.state.module import (
    matching_weights,
    share_parameters,
)
from deepmd.dpmodel.nn.state.parameters import (
    parameter_device,
)
from deepmd.tensors.array_api import (
    Array,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.nn.experts.routing import (
        ExpertScenario,
    )
    from deepmd.dpmodel.stats.env_mat import (
        ParentNeighborhood,
    )
    from deepmd.train.prepare.neighbors import (
        UpdateSel,
    )


def check_saved_indices(
    state: Mapping[str, Any], key: str, expected: torch.Tensor, definition: str
) -> None:
    """Validate an archived index table against its defining configuration."""
    if key not in state:
        return
    saved = state[key]
    if (
        not isinstance(saved, torch.Tensor)
        or saved.dtype != expected.dtype
        or not torch.equal(saved, expected.to(saved.device))
    ):
        raise ValueError(
            f"Checkpoint indices at {key!r} disagree with the {definition}."
        )


class CompressionUnavailable(ValueError):
    """The requested descriptor has no table implementation for its configuration."""


class CompressionSettings(NamedTuple):
    """Tabulation arguments in the order used by the embedding networks."""

    min_nbor_dist: float
    extrapolate: float = 5.0
    stride_1: float = 0.01
    stride_2: float = 0.1
    check_frequency: int = -1


def prepare_descriptor_tables(
    descriptors: Iterable["BaseDescriptor"], settings: CompressionSettings
) -> list[Callable[[], None]]:
    """Prepare one binding per distinct descriptor without changing live weights."""
    leaves = {}
    for descriptor in descriptors:
        for component in descriptor.compression_components():
            component.validate_compression()
        for leaf in descriptor.iter_leaf_descriptors():
            leaves[id(leaf)] = leaf
    # A shared frame cannot satisfy two different conditions baked into tables.
    states = [
        leaf.get_default_chg_spin()
        for leaf in leaves.values()
        if leaf.has_chg_spin_ebd()
    ]
    if len(states) > 1 and common_default(states) is None:
        raise ValueError("Cannot compress conflicting charge/spin states together.")
    return [leaf._prepare_compression(settings) for leaf in leaves.values()]


class BaseDescriptor(DescriptorOp, AtomicComponent, registry="descriptor"):
    """Define the geometric inputs and features of an atomic descriptor."""

    _aliases = DESCRIPTOR_TYPE_ALIASES

    # The constructor accepts native spin options. An instance reports
    # whether those options are active through supports_native_spin().
    accepts_native_spin: ClassVar[bool] = False
    manages_amp: ClassVar[bool] = False
    requires_global_count: bool = False
    use_econf_tebd: bool = False

    @staticmethod
    def _validate_plugin(cls: type) -> None:
        check_graph_implementation(
            cls, "call_graph", ("call", "forward"), delegate=DescriptorOp.forward
        )

    @abstractmethod
    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        pass

    def get_nnei(self) -> int:
        """Return the configured neighborhood width."""
        return self.get_nsel()

    @abstractmethod
    def get_type_map(self) -> list[str] | None:
        """Return the element names in type-index order, or None if unavailable."""
        pass

    def get_dim_chg_spin(self) -> int:
        """Number of charge and multiplicity values read at runtime."""
        return 0

    def get_default_chg_spin(self) -> Any:
        """Returns the default charge_spin value, or None."""
        return None

    def merge_experts(self, scenario: "ExpertScenario") -> Self:
        """Bind the frame default independently of any routing or reference state."""
        if scenario.charge_spin is None or not self.get_dim_chg_spin():
            return self
        result = copy.copy(self)
        result.default_chg_spin = scenario.charge_spin.copy()
        return result

    def has_chg_spin_ebd(self) -> bool:
        """Whether the model includes charge and multiplicity conditioning.

        Compression can fold a fixed condition into tables, reducing the
        runtime input width to zero without removing the conditioning.
        """
        return False

    def folded_charge_states(self) -> tuple[tuple[float, ...] | None, ...]:
        """Return distinct electronic states baked into compressed tables."""
        return folded_charge_state(self)

    @property
    def neutral_requires_global_count(self) -> bool:
        """Whether a neutral singlet needs the global atom count at inference.

        A charged or open-shell reference produces a nonzero deviation
        scaled by the reciprocal atom count even for a neutral singlet.
        """
        reference = getattr(self, "reference_charge_spin", None)
        if not self.requires_global_count or reference is None:
            return False
        xp = array_api_compat.array_namespace(reference)
        return bool(xp.any((reference[:, 0] != 0) | (reference[:, 1] != 1)))

    def set_reference_charge_spin(self, conditions: Any) -> None:
        """Receive the charge/spin condition the isolated atoms reference.

        The atomic model resolves the condition of the reference atom of
        every type from the preset of its fitting (see
        :mod:`deepmd.dpmodel.elements.vacuum_reference`) and passes it here. A
        descriptor that measures a learned quantity from that condition
        stores the table; a descriptor without such a quantity ignores it,
        which is the concrete default.

        Parameters
        ----------
        conditions : array-like
            The charge and multiplicity of every type with shape
            (ntypes, 2).
        """
        del conditions

    @abstractmethod
    def mixed_types(self) -> bool:
        """Whether the neighbor list mixes atom types or groups them by type.

        True indicates a mixed list with the total atom count aligned
        across frames. False indicates grouped neighbors with the count
        of each species aligned across frames.
        """
        pass

    def get_rotation_dim(self) -> int:
        """Number of vector rows available for a tensor fitting."""
        return self.get_dim_emb()

    def ranked_edge_precision(self) -> str | None:
        """Return the concrete endpoint dtype before combining ranked consumers."""
        return RESERVED_PRECISION_DICT[PRECISION_DICT[self.precision]]

    def min_frame_size(self) -> int:
        """Minimum number of valid atoms per frame."""
        return 0

    def requires_complete_frames(self) -> bool:
        """Whether the descriptor consumes molecular coordinates directly."""
        return False

    def uses_multihop_geometry(self) -> bool:
        """Whether a site energy can depend on edges of another center."""
        return self.has_message_passing()

    def has_message_passing_across_ranks(self) -> bool:
        """Whether each rank needs intermediate features from other ranks.

        This excludes the exchange of ghost coordinates and forces.
        """
        return False

    def supports_edge_parallel(self) -> bool:
        """Whether the descriptor supports MPI domain decomposition."""
        return True

    def supports_autocast(self) -> bool:
        """Whether the descriptor admits mixed precision in its computation."""
        return True

    def supports_native_spin(self) -> bool:
        """Whether this descriptor conditions on per-node magnetic moments."""
        return False

    def has_additive_spin_energy(self) -> bool:
        """Whether the descriptor contributes a separate magnetic site energy."""
        return False

    def has_onsite_spin_energy(self) -> bool:
        """Return whether the descriptor emits an additive on-site spin energy."""
        return False

    def onsite_spin_energy(self, spin: Any, atype: Any) -> Any | None:
        """Return additive per-atom on-site spin energy with shape ``(N, 1)``, or ``None``."""
        if self.has_onsite_spin_energy():
            raise NotImplementedError(
                "A descriptor with on-site spin energy must implement onsite_spin_energy"
            )
        return None

    def has_additive_energy(self) -> bool:
        """Return whether the descriptor emits additive per-atom site energy."""
        return False

    def get_l1_channels(self) -> int:
        """Return the number of Cartesian vector channels in the final state."""
        return 0

    def supports_compressed_l1(self) -> bool:
        """Whether compression preserves all vectors requested by ``return_l1``."""
        return False

    def supports_long_range(self) -> bool:
        """Whether this descriptor is validated for public long-range models.

        Exposing invariant or degree-one graph features does not admit a
        descriptor on its own. Public long-range support requires explicit
        opt-in after verifying the graph domain, node ownership, cutoff
        exclusions, vacuum reference and derivative contracts.
        """
        return False

    @abstractmethod
    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        *,
        type_embedding: Array | None = None,
        comm_dict: RowExchange | None = None,
        **kwargs: Any,
    ) -> GraphFeatures:
        """Evaluate the selected neighborhood on the flat node axis.

        Parameters
        ----------
        graph
            Neighbor identities, displacements and optional slot selection.
        atype
            Atom types with shape (N,), including any halo and reference rows.
        type_embedding
            Table supplied by ``graph_type_embedding_table()``, or ``None``
            for descriptors that embed their own types.
        comm_dict
            Halo exchange metadata, or ``None`` for a local evaluation.
        **kwargs
            Additional inputs for declared capabilities, including
            ``charge_spin``, ``spin``, expert ``condition`` and ``return_l1``.

        Returns
        -------
        GraphFeatures
            Invariant node features and any rotation matrix, additive
            site energies or degree-one vectors required by the model.
        """

    def supports_charge_spin(self) -> bool:
        """Whether the graph calculation consumes the frame charge and multiplicity."""
        return self.has_chg_spin_ebd()

    def calibration_uses_charge_spin(self) -> bool:
        """Whether ``compute_input_stats`` evaluates frame charge and spin states."""
        return False

    def parameter_types(self) -> Iterator[tuple[Any, set[int], set[int]]]:
        """Yield center types that read each conditional network for values and responses."""
        return iter(())

    def _parameter_blocks(self) -> Iterator[tuple[Iterable[Any], bool]]:
        """Yield geometry-dependent parameter groups and their static availability."""
        return iter(())

    def _block_support(
        self, graph: NeighborGraph, atype: Array, incident: Array | None
    ) -> Iterator[tuple[Array, Array, Array]]:
        """Yield value, isolated reference and response masks in parameter block order.

        An affine fitting passes the observed edge variations in ``incident``.
        A nonlinear fitting also reads the block value in its derivative.
        """
        return iter(())

    def leaf_graphs(
        self, graph: NeighborGraph
    ) -> Iterator[tuple["BaseDescriptor", NeighborGraph]]:
        """Yield each leaf with the neighborhood used by its forward pass."""
        yield self, graph

    def response_layers(
        self, graph: NeighborGraph, atype: Array
    ) -> tuple[Array, ...] | None:
        """Return one active edge mask per propagation step, or None for global reads."""
        return None

    @staticmethod
    def _response_masks(
        graph: NeighborGraph,
        atype: Array,
        exclusions: PairExclusions,
        radii: tuple[float, ...],
        selected: Array | None = None,
    ) -> tuple[Array, ...]:
        """Apply exclusions after slot assignment and reuse equal cutoff masks."""
        keep = graph.edge_mask if selected is None else selected
        if exclusions.excluded_pair_count:
            keep = keep & (exclusions.edge_keep_mask(graph.edge_index, atype) != 0)
        xp = array_api_compat.array_namespace(graph.edge_vec)
        distance2 = xp.sum(graph.edge_vec**2, axis=-1)
        masks = {r: keep & (distance2 < r**2) for r in set(radii)}
        return tuple(masks[r] for r in radii)

    def condition_tables(self) -> tuple[Array, ...]:
        """Return the frame charge and multiplicity tables in input column order."""
        return ()

    def table_dependencies(self) -> list[tuple[Any, tuple[float, ...], float | None]]:
        """Declare input rows, reverse message cutoffs and an optional edge lookup radius."""
        return []

    def type_embeddings(
        self, type_map: tuple[str, ...], path: str
    ) -> dict[str, TypeEmbedding]:
        """Return the descriptor's learned element tables independently of frames."""
        return {}

    def iter_leaf_descriptors(self) -> Iterator["BaseDescriptor"]:
        """Yield the constituent descriptors, or this descriptor if it is a leaf."""
        yield self

    def supports_full_neighbors(self) -> bool:
        """Whether the descriptor can evaluate every neighbor inside the cutoff.

        Descriptors with a selectable neighbor limit report the capability
        of their weights independently of the current selection.
        """
        return False

    def supports_ranked_neighbors(self) -> bool:
        """Whether the descriptor can evaluate a distance-ranked neighbor selection."""
        return False

    def uses_full_neighbors(self) -> bool:
        """Whether the descriptor currently selects the full cutoff neighborhood.

        A bounded descriptor evaluates the selected graph with its
        configured neighbor counts and slot statistics.
        """
        return self.supports_full_neighbors() and self.mixed_types()

    def requires_full_neighbors(self) -> bool:
        """Whether every neighbor inside the cutoff must be retained.

        Selection counts cannot bound the neighborhood of a descriptor that
        supports full neighborhoods without ranked neighbor selection.
        """
        return self.supports_full_neighbors() and not self.supports_ranked_neighbors()

    def uses_ranked_neighbors(self) -> bool:
        """Whether the descriptor currently evaluates a ranked neighbor selection."""
        return not self.uses_full_neighbors() and self.supports_ranked_neighbors()

    def select_ranked_neighbors(self) -> None:
        """Select bounded distance-ranked neighbors when the descriptor supports them."""
        if not self.supports_ranked_neighbors():
            if self.requires_full_neighbors():
                raise NotImplementedError(
                    "A descriptor requiring a full neighbor list cannot use "
                    "a bounded neighborhood."
                )
            raise NotImplementedError(
                f"{type(self).__name__} does not support ranked neighbor selection."
            )

    def graph_output_dtype(self, xp: Any, edge_dtype: Any) -> Any:
        """Return the invariant feature dtype for the given edge-vector dtype."""
        return edge_dtype

    def graph_edge_dtype(self) -> str:
        """Edge-geometry dtype the graph deployment artifact accepts.

        ``"float64"`` is the model-agnostic ABI; geometrically
        compressed float32 descriptors override to ``"float32"``.
        """
        return "float64"

    def supports_graph_export(self) -> bool:
        """Whether an exportable graph-lower implementation exists.

        Deployment requires a traceable implementation of every
        active component on the selected device.
        """
        return True

    def supports_canonical_graph(self) -> bool:
        """Whether the descriptor accepts a compact canonical graph.

        The graph has destination-major edges with single-precision bond
        vectors. Descriptors that exchange ghost features receive the
        border plan in ``comm_dict``.
        """
        return False

    def graph_type_embedding_table(self) -> Any | None:
        """Full type-embedding table consumed by the graph-route forward.

        Returns
        -------
        Any | None
            The ``(ntypes + 1, tebd_dim)`` type-embedding table for
            descriptors whose graph lower consumes an external table, or
            ``None`` (the concrete default) for descriptors that embed
            types internally or have no graph lower.
        """
        return None

    def supports_graph_vacuum(self) -> bool:
        """Whether isolated references can be appended to the physical graph.

        A reference that includes contributions from vacant slots needs
        a ranked graph even when the physical graph uses all neighbors.
        """
        return False

    @abstractmethod
    def get_env_protection(self) -> float:
        """Returns the protection of building environment matrix."""
        pass

    def share_params(
        self,
        base_class: "BaseDescriptor",
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Bind parameters and optional shared statistics during multitask training."""
        raise NotImplementedError(
            "This descriptor does not implement parameter sharing."
        )

    def _environment_blocks(self) -> tuple[DescriptorOp, ...]:
        """Return the owners of environment statistics in transfer order."""
        return ()

    def _env_stat_targets(
        self, selection: "ParentNeighborhood"
    ) -> list[tuple[DescriptorOp, "ParentNeighborhood"]] | None:
        """Bind each environment block to its parent neighborhood view.

        Returns ``None`` for descriptors whose ``compute_input_stats`` does not
        consume bounded environment-matrix statistics.
        """
        blocks = self._environment_blocks()
        if not blocks:
            return None
        return [(block, selection) for block in blocks]

    def validate_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Check all sources of element rows before changing descriptor state."""
        current = self.get_type_map()
        if current is None:
            raise ValueError("A type_map is required to remap descriptor types.")
        indices = source_rows_for_target_types(current, type_map)
        if self.use_econf_tebd:
            validate_econf_types(type_map)
        source = model_with_new_type_stat
        if source is None or not any(i < 0 for i in indices):
            return
        names = source.get_type_map()
        if names is not None and names != type_map:
            raise ValueError(
                f"Expected statistics in target type order {type_map}, got {names}."
            )
        blocks = self._environment_blocks()
        sources = source._environment_blocks()
        if len(blocks) != len(sources):
            raise ValueError(
                f"Expected {len(blocks)} environment blocks, got {len(sources)}."
            )
        for block, other in zip(blocks, sources, strict=True):
            if type(block) is not type(other):
                raise ValueError(
                    f"Expected {type(block).__name__} statistics, got {type(other).__name__}."
                )
            mean, _ = block.get_stat_mean_and_stddev()
            expected = (len(type_map), *mean.shape[1:])
            for value in other.get_stat_mean_and_stddev():
                if value.shape != expected:
                    raise ValueError(
                        f"Expected {type(block).__name__} statistics with shape "
                        f"{expected}, got {value.shape}."
                    )

    @abstractmethod
    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Reorder element-dependent parameters and statistics.

        For unseen types, an optional ``model_with_new_type_stat`` supplies
        normalization rows in target type order. Its environment blocks
        must have the same slot and component dimensions.
        """
        pass

    def compression_components(self) -> Iterator["BaseDescriptor"]:
        """Yield each component that can constrain embedding tabulation."""
        yield self

    def validate_compression(self) -> None:
        """Check the component's own restrictions before tabulating its leaves."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support compression."
        )

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Prepare the descriptor's lookup tables for inference.

        Parameters
        ----------
        min_nbor_dist
            Minimum interatomic distance in Å.
        table_extrapolate
            Factor extending the tabulation range.
        table_stride_1
            Grid spacing within the fitted range.
        table_stride_2
            Grid spacing in the extrapolation range.
        check_frequency
            Stored table metadata. Values beyond a table use endpoint tangents.
        """
        settings = CompressionSettings(
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
        )
        for bind in prepare_descriptor_tables([self], settings):
            bind()

    def _prepare_compression(self, settings: CompressionSettings) -> Callable[[], None]:
        """Build tables without replacing any live descriptor state."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support compression."
        )

    def compression_needs_min_nbor_dist(self) -> bool:
        """Whether tabulation requires a measured minimum neighbor distance."""
        return True

    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        *,
        fparam: Array | None = None,
        comm_dict: RowExchange | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[Array, Array | None, Array | None, Array | None, Array | None]:
        """Evaluate explicitly supplied neighbor slots when supported.

        Parameters
        ----------
        coord_ext
            Extended coordinates with shape (nf, nall, 3) or (nf, nall * 3) in Å.
        atype_ext
            Extended types with shape (nf, nall).
        nlist
            Neighbor indices with shape (nf, nloc, nnei), padded with -1.
        mapping
            Extended-to-local indices with shape (nf, nall).
        fparam
            Optional frame parameters.
        comm_dict
            Halo exchange metadata for descriptors supporting distributed slots.
        charge_spin
            Optional charge and multiplicity with shape (nf, 2).

        Returns
        -------
        descriptor, rot_mat, g2, h2, sw
            Center invariants, rotation basis, invariant and equivariant
            pair features, and switch weights. Unused outputs are ``None``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} evaluates a NeighborGraph through call_graph "
            "and does not implement explicit neighbor-slot evaluation."
        )

    @abstractmethod
    def serialize(self) -> dict:
        """Serialize this descriptor to a portable record."""
        pass

    @staticmethod
    def validate_config(config: dict[str, Any]) -> None:
        """Validate constraints between descriptor options before construction."""

    @classmethod
    def resolve_selection(cls, config: dict, selector: "UpdateSel") -> dict:
        """Apply the selected descriptor's neighborhood requirements."""
        descriptor = cls.get_class_by_type(j_get_type(config, cls._registry_name))
        return descriptor.update_sel(config, selector)

    @classmethod
    def update_sel(cls, config: dict, selector: "UpdateSel") -> dict:
        """Request only the neighbor measurements needed before construction.

        Descriptors with a fixed computation domain need no dataset survey.
        A component that estimates or checks a capacity overrides this method
        and requests counts from the task's shared selector.
        """
        return config

    autocast = staticmethod(nullcontext)

    @staticmethod
    def autocast_dtype(training: bool) -> torch.dtype | None:
        """Select reduced precision for an internal part of the descriptor."""
        return None

    def train(self, mode: bool = True) -> "BaseDescriptor":
        """Keep frozen descriptors in inference mode across trainer mode switches."""
        if mode and not getattr(self, "trainable", True):
            # A resumed optimizer can retain active rows in a descriptor
            # declared non-trainable. Partial freezing preserves training mode.
            mode = any(parameter.requires_grad for parameter in self.parameters())
        super().train(mode)
        return self

    def bind_calibration_parameters(self, source: "BaseDescriptor") -> None:
        """Environment statistics use the input geometry alone by default."""


class EnvironmentDescriptor(BaseDescriptor):
    """Share SE and attention weights with pooled environment statistics."""

    def element_tables(self) -> Iterator[torch.Tensor]:
        """Yield state with one row per atom type in the descriptor's order."""
        for table, _, _ in self.table_dependencies():
            yield table
        for block in self._environment_blocks():
            yield from block.get_stat_mean_and_stddev()

    def _shared_modules(
        self, source: "EnvironmentDescriptor", level: int
    ) -> tuple[torch.nn.Module, torch.nn.Module]:
        """Identify the target and source weights for sampling and binding."""
        if type(self) is not type(source):
            raise TypeError("Only descriptors of the same type can share parameters.")
        if level == 0:
            return self, source
        if level == 1 and 1 in self.shared_levels:
            return self.type_embedding, source.type_embedding
        raise NotImplementedError(
            f"{type(self).__name__} does not support shared_level={level}."
        )

    def validate_sharing(self, source: "EnvironmentDescriptor", level: int) -> None:
        """Verify the shared slots without attaching the source buffers."""
        matching_weights(*self._shared_modules(source, level))

    def share_params(
        self,
        base_class: "EnvironmentDescriptor",
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Bind weights and normalization while keeping each task's exclusions.

        Level zero shares all weights. Level one shares only the type embedding
        when present. Each compatible block shares its owner's buffers. The
        task group pools raw moments once, except during restart.
        """
        share_parameters(*self._shared_modules(base_class, shared_level))
        if shared_level != 0:
            return
        for block, base in zip(
            self._environment_blocks(), base_class._environment_blocks(), strict=True
        ):
            # Independently selected quotas have distinct slot layouts.
            if block.get_sel() != base.get_sel():
                continue
            block.set_stat_mean_and_stddev(*base.get_stat_mean_and_stddev())


class ProjectedTypeDescriptor(EnvironmentDescriptor):
    """Descriptor with a learned projection of the species rows."""

    def table_dependencies(self) -> list[tuple[Any, tuple[float, ...], float | None]]:
        """One-hot inputs select first-layer rows. Electronic inputs mix them."""
        if self.type_embedding.use_econf_tebd:
            return []
        # Ranked projections use the selected response layers rather than radii.
        return [(self.type_embedding.embedding_net[0].w, (), None)]

    def type_inputs(self) -> tuple[bool, tuple[DescriptorOp, ...]]:
        """Return direct node reads and the initial mixed-slot embeddings."""
        return False, self._environment_blocks()

    def response_layers(self, graph: NeighborGraph, atype: Array) -> tuple[Array, ...]:
        """Mixed SE embeddings combine neighbors only within one center."""
        (block,) = self._environment_blocks()
        return self._response_masks(graph, atype, block.emask, (self.get_rcut(),))

    def type_embeddings(
        self, type_map: tuple[str, ...], path: str
    ) -> dict[str, TypeEmbedding]:
        """Expose the species projection independently of frame conditions."""
        network = self.type_embedding
        table = TypeEmbedding(
            network(),
            type_map,
            padding_row=len(type_map) if network.padding else None,
            prior=network.econf_tebd if network.use_econf_tebd else None,
        )
        return {path: table}


class SelectableDescriptor(ProjectedTypeDescriptor):
    """Attention descriptors with a choice of full or ranked neighborhoods."""

    _ranked_neighbors = False
    _state_key = "graph_lower_disabled"

    def __init__(self) -> None:
        super().__init__()
        # Tracing uses the plain flag even when this persistent value is a fake tensor.
        self.register_buffer(
            self._state_key,
            torch.tensor(False, device=parameter_device(), dtype=torch.bool),
        )

    @abstractmethod
    def supports_full_neighbors(self) -> bool:
        """Whether the configured weights can evaluate the full neighborhood."""

    def supports_ranked_neighbors(self) -> bool:
        """Evaluate the same descriptor with explicit neighbor ranks."""
        return True

    def uses_full_neighbors(self) -> bool:
        """Select all neighbors unless finite ranks are required or requested."""
        return not self._ranked_neighbors and super().uses_full_neighbors()

    def select_ranked_neighbors(self) -> None:
        """Retain bounded neighbor ranks across serialization."""
        self._ranked_neighbors = True
        self.graph_lower_disabled.fill_(True)

    def supports_graph_vacuum(self) -> bool:
        """Only a ranked graph retains the normalized rows of vacant slots."""
        return self.uses_ranked_neighbors()

    def graph_type_embedding_table(self) -> Array:
        """Return the type embeddings including the final padding row."""
        return self.type_embedding()

    def _cast_graph_edges(self, graph: NeighborGraph, xp: Any) -> NeighborGraph:
        """Evaluate displacements at descriptor precision before applying cutoffs."""
        dtype = get_xp_precision(xp, self.precision)
        if graph.edge_vec.dtype == dtype:
            return graph
        return dataclasses.replace(graph, edge_vec=xp.astype(graph.edge_vec, dtype))

    def _graph_features(
        self, graph: NeighborGraph, invariant: Array, rotation: Array, edge_dtype: Any
    ) -> GraphFeatures:
        """Ranked features follow the fitting precision, full graphs the output policy."""
        if graph.selection is not None:
            return GraphFeatures.for_fitting(invariant, rotation)
        xp = array_api_compat.array_namespace(invariant)
        dtype = self.graph_output_dtype(xp, edge_dtype)
        if dtype != graph.edge_vec.dtype:
            invariant = xp.astype(invariant, dtype)
            rotation = xp.astype(rotation, dtype)
        return GraphFeatures(invariant, rotation)

    @staticmethod
    def ranked_paths(state_dict: Mapping[str, Any], task: str) -> set[str]:
        """Return task-relative descriptor paths using ranked neighbors."""
        prefix = f"model.{task}."
        suffix = "." + SelectableDescriptor._state_key
        return {
            name.removeprefix(prefix).removesuffix(suffix)
            for name, value in state_dict.items()
            if name.startswith(prefix) and name.endswith(suffix) and value
        }

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        key = prefix + self._state_key
        if key not in state_dict:
            state_dict[key] = getattr(self, self._state_key).detach().clone()
        self._ranked_neighbors = bool(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
