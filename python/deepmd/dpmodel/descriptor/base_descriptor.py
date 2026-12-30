# SPDX-License-Identifier: LGPL-3.0-or-later
from abc import (
    abstractmethod,
)
from collections.abc import (
    Iterator,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

from deepmd.common import (
    j_get_type,
)
from deepmd.config.model import (
    DESCRIPTOR_TYPE_ALIASES,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.binding import (
    AtomicComponent,
)
from deepmd.dpmodel.common import (
    PRECISION_DICT,
    RESERVED_PRECISION_DICT,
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
from deepmd.utils.plugin import (
    check_graph_implementation,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.update_sel import (
        UpdateSel,
    )


class BaseDescriptor(DescriptorOp, AtomicComponent, registry="descriptor"):
    """Define the geometric inputs and features of an atomic descriptor."""

    _aliases = DESCRIPTOR_TYPE_ALIASES

    # Slot-based descriptors consume a ranked neighborhood with a finite
    # capacity. This is independent of the default execution protocol.
    uses_neighbor_slots: ClassVar[bool] = False
    manages_amp: ClassVar[bool] = False
    requires_global_count: bool = False

    @staticmethod
    def _validate_plugin(cls: type) -> None:
        check_graph_implementation(
            cls, "call_graph", ("call", "forward"), delegate=DescriptorOp.__call__
        )

    @abstractmethod
    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        pass

    def get_nsel(self) -> int:
        """Returns the total number of selected neighboring atoms in the cut-off radius."""
        return sum(self.get_sel())

    def get_nnei(self) -> int:
        """Returns the total number of selected neighboring atoms in the cut-off radius."""
        return self.get_nsel()

    @abstractmethod
    def get_type_map(self) -> list[str]:
        """Get the name to each type of atoms."""
        pass

    def get_dim_chg_spin(self) -> int:
        """Returns the dimension of charge_spin input (0 if not supported)."""
        return 0

    def get_default_chg_spin(self) -> Any:
        """Returns the default charge_spin value, or None."""
        return None

    def has_chg_spin_ebd(self) -> bool:
        """Returns whether the descriptor carries a charge/spin condition.

        This asks whether the condition is part of the model at all, which
        :meth:`get_dim_chg_spin` does not: that reports the width of the
        conditioning input a compiled forward reads, and a compressed
        descriptor folds the condition into frozen tables and so reads
        none. The two agree everywhere else.
        """
        return False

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
        """Returns if the descriptor requires a neighbor list that distinguish different
        atomic types or not.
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
        """Returns whether the descriptor's message passing extends across rank
        boundaries — i.e. whether it requires cross-rank exchange of intermediate
        atomic features (per-layer node embeddings) during the forward pass.

        Distinct from generic ghost-coord/force exchange that every LAMMPS
        pair_style does. This question gates whether the exporter
        compiles a second "with-comm" AOTI artifact for multi-rank deployment.

        Descriptors that exchange ghost features, such as DPA2 and DPA3
        with ``use_loc_mapping=False``, override this method.
        """
        return False

    def supports_edge_parallel(self) -> bool:
        """Whether this descriptor can run under MPI domain decomposition.

        Distinct from :meth:`has_message_passing_across_ranks` (whether
        multi-rank inference NEEDS a per-block ghost exchange): this asks
        whether any part of the computation folds state that a single
        rank cannot observe. Default ``True``: an ordinary descriptor
        reads only rank-local neighbourhoods.
        """
        return True

    def supports_native_spin(self) -> bool:
        """Returns whether the descriptor natively conditions on per-atom spin.

        Declaring ``True`` obliges the descriptor's ``call_graph`` to
        accept a per-node ``spin`` keyword; the atomic model only
        forwards the keyword to descriptors that declare the capability,
        since an unconditional ``spin=`` kwarg would be a ``TypeError``
        on a ``call_graph`` signature that does not declare it.
        """
        return False

    def has_additive_spin_energy(self) -> bool:
        """Whether the descriptor contributes a separate magnetic site energy."""
        return False

    @property
    def has_direct_soc(self) -> bool:
        """Whether the site energy couples spin orientation to local geometry."""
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
        """Returns whether the descriptor conditions on a frame-level ``charge_spin`` input.

        Declaring ``True`` obliges the descriptor's ``call_graph`` to
        accept a frame-level ``charge_spin`` keyword; the atomic model
        only forwards the keyword to descriptors that declare the
        capability. Concrete default ``False`` (see
        ``supports_native_spin``); descriptors that condition on this
        input override this method to return ``True``.
        """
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

    def uses_compact_edge_pairs(self) -> bool:
        """Whether tracing enumerates edge pairs with data-dependent sizes."""
        return False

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
        """Whether the graph lower evaluates the compact canonical graph.

        A compact canonical lower that runs the graph forward of a model
        views its graph, whose bond vectors are single precision, as a
        destination-major ``NeighborGraph`` and passes the border plan of
        a decomposed node set as ``comm_dict``, through which a descriptor
        that reads features of ghost nodes refreshes them. Concrete
        default ``False``.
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

    @abstractmethod
    def share_params(
        self, base_class: Any, shared_level: Any, resume: bool = False
    ) -> None:
        """
        Share the parameters of self to the base_class with shared_level during multitask training.
        If not start from checkpoint (resume is False),
        some separated parameters (e.g. mean and stddev) will be re-calculated across different classes.
        """
        pass

    @abstractmethod
    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        pass

    @abstractmethod
    def set_stat_mean_and_stddev(self, mean: Any, stddev: Any) -> None:
        """Update mean and stddev for descriptor."""
        pass

    @abstractmethod
    def get_stat_mean_and_stddev(self) -> Any:
        """Get mean and stddev for descriptor."""
        pass

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Receive the statistics (distance, max_nbor_size and env_mat_range) of the training data.

        Parameters
        ----------
        min_nbor_dist
            The nearest distance between atoms
        table_extrapolate
            The scale of model extrapolation
        table_stride_1
            The uniform stride of the first table
        table_stride_2
            The uniform stride of the second table
        check_frequency
            The overflow check frequency
        """
        raise NotImplementedError("This descriptor doesn't support compression!")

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
        descriptor = cls.get_class_by_type(j_get_type(config, cls.__name__))
        return descriptor.update_sel(config, selector)

    @classmethod
    def update_sel(cls, config: dict, selector: "UpdateSel") -> dict:
        """Request only the neighbor measurements needed before construction.

        Descriptors with a fixed computation domain need no dataset survey.
        A component that estimates or checks a capacity overrides this method
        and requests counts from the task's shared selector.
        """
        return config
