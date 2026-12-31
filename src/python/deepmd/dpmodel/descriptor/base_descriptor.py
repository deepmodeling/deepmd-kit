# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import dataclasses
from abc import (
    abstractmethod,
)
from collections.abc import (
    Iterable,
    Iterator,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Self,
)

import array_api_compat
import numpy as np

from deepmd.components import (
    DESCRIPTOR_TYPE_ALIASES,
    check_graph_implementation,
    j_get_type,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.binding import (
    AtomicComponent,
)
from deepmd.dpmodel.descriptor.descriptor import (
    DescriptorOp,
)
from deepmd.dpmodel.descriptor.features import (
    GraphFeatures,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.nn.type_embed import (
    validate_econf_types,
)
from deepmd.dpmodel.precision import (
    PRECISION_DICT,
    RESERVED_PRECISION_DICT,
    get_xp_precision,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.update_sel import (
        UpdateSel,
    )
    from deepmd.dpmodel.nn.expert_route import (
        ExpertScenario,
    )


def common_default(
    defaults: Iterable[Array | list[float] | None], *, continuous: bool = False
) -> Array | list[float] | None:
    """Return the shared default of the selected consumers, if any.

    Integer conditions must agree exactly. Continuous values can differ
    within floating-point tolerance. Keep the first consumer's layout.
    """
    compare = np.allclose if continuous else np.array_equal
    values = iter(defaults)
    first = next(values, None)
    if first is None:
        return None
    reference = np.asarray(first, dtype=float).reshape(-1)
    for value in values:
        if value is None:
            return None
        row = np.asarray(value, dtype=float).reshape(-1)
        if row.shape != reference.shape or not compare(row, reference):
            return None
    return first


class BaseDescriptor(DescriptorOp, AtomicComponent, registry="descriptor"):
    """Define the geometric inputs and features of an atomic descriptor."""

    _aliases = DESCRIPTOR_TYPE_ALIASES

    # Slot-based descriptors consume a ranked neighborhood with a finite
    # capacity. This is independent of the default execution protocol.
    uses_neighbor_slots: bool = False
    # The constructor accepts native spin options. An instance reports
    # whether those options are active through supports_native_spin().
    accepts_native_spin: ClassVar[bool] = False
    manages_amp: ClassVar[bool] = False
    requires_global_count: bool = False
    use_econf_tebd: bool = False

    @staticmethod
    def _validate_plugin(cls: type) -> None:
        check_graph_implementation(
            cls, "call_graph", ("call", "forward"), delegate=DescriptorOp.__call__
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

    def supports_native_spin(self) -> bool:
        """Whether ``call_graph`` accepts a per-node ``spin`` keyword."""
        return False

    def has_additive_spin_energy(self) -> bool:
        """Whether the descriptor contributes a separate magnetic site energy."""
        return False

    @property
    def has_direct_soc(self) -> bool:
        """Whether the site energy couples spin orientation directly to geometry.

        This flag is independent of the descriptor's ``spin_mode``.
        """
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
        comm_dict: dict | None = None,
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
        """Whether the atomic model may pass ``charge_spin`` to ``call_graph``."""
        return False

    def iter_leaf_descriptors(self) -> Iterator["BaseDescriptor"]:
        """Yield the constituent descriptors, or this descriptor if it is a leaf."""
        yield self

    def uses_graph_lower(self) -> bool:
        """Whether the descriptor selects the full cutoff neighborhood.

        A bounded descriptor evaluates the selected graph with its
        configured neighbor counts and slot statistics.
        """
        return False

    def supports_graph_lower(self) -> bool:
        """Whether the descriptor can evaluate a full neighbor graph.

        Descriptors with a selectable neighbor limit report the capability
        of their weights independently of the current selection.
        """
        return self.uses_graph_lower()

    def disable_graph_lower(self) -> None:
        """Select bounded neighbor ranks when the descriptor supports them."""
        if self.requires_full_neighbor_list():
            raise NotImplementedError(
                "A descriptor requiring a full neighbor list cannot use "
                "a bounded neighborhood."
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

    def requires_full_neighbor_list(self) -> bool:
        """Whether every neighbor inside the cutoff must be retained.

        This requirement is independent of graph-lower availability and
        spin conditioning. Selection counts cannot bound the neighborhood
        of a descriptor that requires every neighbor.
        """
        return False

    def supports_ranked_graph(self) -> bool:
        """Whether the descriptor can evaluate a graph with neighbor slots."""
        return self.uses_neighbor_slots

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

    def validate_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Check all sources of element rows before changing descriptor state."""
        current = self.get_type_map()
        if current is None:
            raise ValueError("A type_map is required to remap descriptor types.")
        if self.use_econf_tebd:
            validate_econf_types(type_map)
        source = model_with_new_type_stat
        if source is None or not set(type_map).difference(current):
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

    def validate_compression(self) -> None:
        """Check tabulation support before building any tables in a composition."""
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
            Interval between table overflow checks.
        """
        self.validate_compression()

    def compression_needs_min_nbor_dist(self) -> bool:
        """Whether :meth:`enable_compression` consumes ``min_nbor_dist``.

        Returns
        -------
        bool
            Concrete default ``True``: a tabulated embedding starts its
            table at the shortest distance the training data contains, so
            the caller must measure it first. ``False`` for descriptors
            whose table domain is fixed analytically; the caller may then
            skip the neighbor-statistics pass, which is a dense all-pairs
            computation over the training data.
        """
        return True

    @abstractmethod
    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        *,
        fparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[Array, Array | None, Array | None, Array | None, Array | None]:
        """Evaluate explicitly supplied neighbor slots.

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


class SelectableDescriptor(BaseDescriptor):
    """Attention descriptors with a choice of full or ranked neighborhoods."""

    _graph_lower_disabled = False

    @abstractmethod
    def supports_graph_lower(self) -> bool:
        """Whether the configured weights can evaluate the full neighborhood."""

    def uses_graph_lower(self) -> bool:
        """Select all neighbors unless finite ranks are required or requested."""
        return not self._graph_lower_disabled and self.supports_graph_lower()

    def disable_graph_lower(self) -> None:
        """Retain bounded neighbor ranks across serialization."""
        self._graph_lower_disabled = True

    @property
    def uses_neighbor_slots(self) -> bool:
        """Whether the model uses a finite set of ranked neighbor slots."""
        return not self.uses_graph_lower()

    def supports_ranked_graph(self) -> bool:
        """Evaluate the same descriptor with explicit neighbor ranks."""
        return True

    def supports_graph_vacuum(self) -> bool:
        """Only a ranked graph retains the normalized rows of vacant slots."""
        return self.uses_neighbor_slots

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
