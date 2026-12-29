# SPDX-License-Identifier: LGPL-3.0-or-later
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Callable,
    Iterator,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    NamedTuple,
    NoReturn,
)

import array_api_compat

from deepmd.common import (
    j_get_type,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.common import (
    get_xp_precision,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.plugin import (
    PluginVariant,
    make_plugin_registry,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.nn.expert_route import (
        ExpertScenario,
    )


class GraphFeatures(NamedTuple):
    """Node features on a common graph axis before vacuum subtraction.

    The optional Cartesian vectors have shape (N, 3, C1). The rotation
    matrix belongs to the fitting and is independent of the vector channels.
    The optional site energy has shape (N, 1) and excludes any separate
    on-site spin energy supplied by ``onsite_spin_energy``.
    """

    invariant: Array
    rot_mat: Array | None = None
    site_energy: Array | None = None
    l1: Array | None = None

    @classmethod
    def for_fitting(
        cls, invariant: Array, rot_mat: Array | None = None
    ) -> "GraphFeatures":
        """Return features in the interface precision after descriptor evaluation."""
        xp = array_api_compat.array_namespace(invariant)
        dtype = get_xp_precision(xp, "global")
        return cls(
            xp.astype(invariant, dtype, copy=False),
            xp.astype(rot_mat, dtype, copy=False) if rot_mat is not None else None,
        )


def make_base_descriptor(
    t_tensor: type,
    fwd_method_name: str = "forward",
) -> type:
    """Make the base class for the descriptor.

    Parameters
    ----------
    t_tensor
        The type of the tensor. used in the type hint.
    fwd_method_name
        Name of the forward method. For dpmodels, it should be "call".
        For torch models, it should be "forward".

    """

    class BD(ABC, PluginVariant, make_plugin_registry("descriptor")):
        """Base descriptor provides the interfaces of descriptor."""

        # Stat-behavior flags with concrete defaults so stat machinery (e.g.
        # ``merge_env_stat``, which accepts either a ``Descriptor`` or a
        # ``DescriptorBlock``) can read them on any descriptor without
        # getattr probes; descriptors that configure them assign instance
        # attributes in __init__ (issue #5897). Mirrors the same defaults on
        # ``DescriptorBlock``.
        # Slot-based descriptors consume a ranked neighborhood with a finite
        # capacity. This is independent of the default execution protocol.
        uses_neighbor_slots: ClassVar[bool] = False
        manages_amp: ClassVar[bool] = False
        requires_global_count: bool = False
        set_davg_zero: bool = False
        set_stddev_constant: bool = False

        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            if cls is BD:
                cls = cls.get_class_by_type(j_get_type(kwargs, cls.__name__))
            return object.__new__(cls)

        @abstractmethod
        def get_rcut(self) -> float:
            """Returns the cut-off radius."""
            pass

        @abstractmethod
        def get_rcut_smth(self) -> float:
            """Returns the radius where the neighbor information starts to smoothly decay to 0."""
            pass

        @abstractmethod
        def get_sel(self) -> list[int]:
            """Returns the number of selected neighboring atoms for each type."""
            pass

        def get_nsel(self) -> int:
            """Returns the total number of selected neighboring atoms in the cut-off radius."""
            return sum(self.get_sel())

        def get_nnei(self) -> int:
            """Returns the total number of selected neighboring atoms in the cut-off radius."""
            return self.get_nsel()

        @abstractmethod
        def get_ntypes(self) -> int:
            """Returns the number of element types."""
            pass

        @abstractmethod
        def get_type_map(self) -> list[str]:
            """Get the name to each type of atoms."""
            pass

        @abstractmethod
        def get_dim_out(self) -> int:
            """Returns the output descriptor dimension."""
            pass

        @abstractmethod
        def get_dim_emb(self) -> int:
            """Returns the embedding dimension of g2."""
            pass

        def adam_route_patterns(self) -> list[str]:
            """Return descriptor-relative parameter name patterns for HybridMuon's AdamW path."""
            return []

        def adamw_route_patterns(self) -> list[str]:
            """Return descriptor-relative explicit AdamW override patterns for HybridMuon."""
            return []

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

        def get_geo_compress(self) -> bool:
            """Return whether geometric tabulated compression is active.

            Concrete default ``False``; descriptor families with a
            geometric compression path override from their own state.
            """
            return False

        @abstractmethod
        def mixed_types(self) -> bool:
            """Returns if the descriptor requires a neighbor list that distinguish different
            atomic types or not.
            """
            pass

        @abstractmethod
        def has_message_passing(self) -> bool:
            """Returns whether the descriptor has message passing."""

        def get_rotation_dim(self) -> int:
            """Number of vector rows available for a tensor fitting."""
            return self.get_dim_emb()

        def supports_ranked_export(self) -> bool:
            """Whether the selected-edge implementation supports dynamic tracing."""
            return False

        def ranked_edge_precision(self) -> str | None:
            """Precision of both endpoints before subtraction, or None for mixed consumers."""
            return self.precision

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
            pair_style does. This question gates whether the pt_expt backend
            compiles a second "with-comm" AOTI artifact for multi-rank deployment.

            Concrete default ``False`` (non-GNN behavior) so pt and pd backend
            descriptors that subclass ``BaseDescriptor`` directly do not have
            to implement this method until they grow a multi-rank GNN path of
            their own. GNN descriptors that need MPI ghost-feature exchange
            (DPA2, DPA3 with ``use_loc_mapping=False``, hybrids wrapping such
            children) override to return ``True``.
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

            Concrete default ``False`` so descriptors across all backends
            (pt/pd/tf subclass this same base) need no change until they grow
            a native spin mechanism of their own; such descriptors override
            this method to return ``True``.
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

        def call_with_energy(
            self,
            coord_ext: Any,
            atype_ext: Any,
            nlist: Any,
            mapping: Any = None,
            comm_dict: dict | None = None,
            **kwargs: Any,
        ) -> tuple[Any, Any, Any, Any, Any, Any]:
            """Evaluate ``call`` and return ``(descriptor, rot_mat, g2, h2, sw, site_energy)``."""
            if self.has_additive_energy():
                raise NotImplementedError(
                    "A descriptor with additive energy on the dense path must implement call_with_energy"
                )
            return (
                *self(
                    coord_ext,
                    atype_ext,
                    nlist,
                    mapping=mapping,
                    comm_dict=comm_dict,
                    **kwargs,
                ),
                None,
            )

        def get_l1_channels(self) -> int:
            """Return the number of Cartesian vector channels in the final state."""
            return 0

        def supports_compressed_l1(self) -> bool:
            """Whether compression preserves all vectors requested by ``return_l1``."""
            return False

        def call_graph(
            self,
            graph: Any,
            atype: Array,
            type_embedding: Array | None = None,
            comm_dict: dict | None = None,
            **kwargs: Any,
        ) -> GraphFeatures:
            """Return node features for a descriptor with a graph lower.

            Descriptors with nonzero ``get_l1_channels()`` accept the
            keyword ``return_l1=True`` to include Cartesian vectors.
            """
            raise NotImplementedError("This descriptor has no graph lower")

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

        def has_experts(self) -> bool:
            """Returns whether the descriptor has a mixture of experts (MoE).

            MoE makes the weights of a linear map depend on the
            task of the model, on the element of the atom and on the
            conditions of the frame (see
            :mod:`deepmd.dpmodel.nn.expert_linear`). Declaring ``True``
            obliges ``call_graph`` to accept a ``condition`` keyword carrying
            the :class:`~deepmd.dpmodel.nn.expert_route.ExpertCondition`
            of the nodes, which the atomic model builds, and obliges the
            descriptor to implement :meth:`merge_experts` and
            :meth:`expert_options`. The reference of an isolated atom then
            follows its frame, so the descriptor also declares
            ``supports_graph_vacuum``. Concrete default ``False``.
            """
            return False

        def has_expert_router(self) -> bool:
            """Returns whether a router mixes experts by the conditions of the frames.

            Such a descriptor is merged for a scenario before it is exported
            (:meth:`merge_experts`). Concrete default ``False``.
            """
            return False

        def merge_experts(self, scenario: "ExpertScenario") -> "BD":
            """Returns the descriptor this descriptor is in one scenario.

            The merge adds the increments of the task and the experts at the
            coefficients of the scenario to the shared weights, and keeps the
            increments of the elements the scenario names. The merged
            descriptor has no router and no task of its own; without kept
            elements it has no MoE at all. A descriptor with a
            charge/spin condition takes that of the scenario as its default
            (:meth:`get_default_chg_spin`). A descriptor without MoE is
            its own merge, the concrete default.
            """
            return self

        def expert_options(self) -> dict[str, Any]:
            """Returns the input options that configure the MoE.

            The keys are options of the input of the descriptor and the
            values their present state, so that the input of a merged model
            follows from its descriptor. Concrete default ``{}``.
            """
            return {}

        def branch_local_parameters(self) -> list[Any]:
            """Returns the parameters that a shared replica keeps per branch.

            Branches of a multi-task model that share this descriptor hold
            their own copies of these parameters (see :meth:`share_params`),
            so what a branch computes is specific to the branch. They are
            trained only when several branches share the remaining
            parameters. Concrete default ``[]``.
            """
            return []

        def element_banks(self) -> tuple[list[Any], list[int]]:
            """Returns the parameters with one row per element slot, and the slot of every type.

            Row ``z - 1`` of a bank belongs to the element slot ``z``, which
            the atom types listed with that slot select; slot 0 has no row.
            The descriptor reads the row of a slot only for the atoms of its
            types, so the gradient of the rows of the types absent from a
            batch is zero, which data-parallel training uses to reduce the
            rows of the present types alone. Concrete default ``([], [])``.
            """
            return [], []

        def iter_leaf_descriptors(self) -> Iterator["BD"]:
            """Yield the constituent descriptors, or this descriptor if it is a leaf."""
            yield self

        def uses_graph_lower(self) -> bool:
            """Whether the descriptor selects graph evaluation by default.

            Graph export additionally requires :meth:`supports_graph_export`.
            A bounded list is an alternative only when the descriptor does
            not require every neighbor in the cutoff.
            """
            return False

        def supports_graph_lower(self) -> bool:
            """Whether the descriptor can evaluate a full neighbor graph.

            Descriptors with a selectable neighbor limit report the capability
            of their weights independently of the current selection.
            """
            return self.uses_graph_lower()

        def disable_graph_lower(self) -> None:
            """Select the bounded neighbor-list lower when available.

            Descriptors with both lowers override this method to disable
            graph evaluation. A full neighborhood cannot be represented by
            a list truncated to the configured selection counts.
            """
            if self.requires_full_neighbor_list():
                raise NotImplementedError(
                    "A descriptor requiring a full neighbor list has no dense "
                    "lower. The graph lower cannot be disabled."
                )

        def uses_compact_edge_pairs(self) -> bool:
            """Returns whether the descriptor's graph lower traces compact edge pairs.

            The compact ``center_edge_pairs`` realization uses
            unbacked-SymInt ``nonzero``/``repeat`` sizes when traced for
            export; ``check_graph_trace_torch_version`` keys its
            torch >= 2.6 requirement on this capability. Concrete default
            ``False``; only meaningful for descriptors whose
            :meth:`uses_graph_lower` can return ``True``.
            """
            return False

        def dense_lower_supports_comm(self) -> bool:
            """Whether the DENSE (nlist) lower implements comm_dict exchange.

            Default ``True`` — dense comm is the production multi-rank path
            for dpa2/dpa3 (previously this was probed by method absence in
            the freeze machinery); a descriptor whose dense adapter raises
            on ``comm_dict`` (DPA4) overrides to ``False``.
            """
            return True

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

            A compressed descriptor without its fused opaque operator cannot
            be traced through the reference tabulation kernel.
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

            Opting in requires ``call_graph`` to produce the same isolated
            reference as the dense compatibility path, when one exists;
            graph-only descriptors may also opt in. This is distinct from
            ``uses_graph_lower``: some legacy descriptors retain different
            padding semantics on their dense and graph paths, so switching
            their reference would change the model's energy zero.
            """
            return False

        @abstractmethod
        def need_sorted_nlist_for_lower(self) -> bool:
            """Returns whether the descriptor needs sorted nlist when using `forward_lower`."""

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

        def compute_input_stats(
            self,
            merged: Callable[[], list[dict]] | list[dict],
            path: DPPath | None = None,
        ) -> NoReturn:
            """Update mean and stddev for descriptor elements."""
            raise NotImplementedError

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
        def fwd(
            self,
            extended_coord: Array,
            extended_atype: Array,
            nlist: Array,
            mapping: Array | None = None,
            fparam: Array | None = None,
            charge_spin: Array | None = None,
        ) -> Array:
            """Calculate descriptor."""
            pass

        @abstractmethod
        def serialize(self) -> dict:
            """Serialize the obj to dict."""
            pass

        @staticmethod
        def validate_config(config: dict[str, Any]) -> None:
            """Validate constraints between descriptor options before construction."""

        @classmethod
        def property_head_defaults(
            cls, descriptor_cfg: dict[str, Any]
        ) -> dict[str, Any] | None:
            """Return default property fitting options when this descriptor enables graph property normalization."""
            return None

        @classmethod
        def deserialize(cls, data: dict) -> "BD":
            """Deserialize the model.

            Parameters
            ----------
            data : dict
                The serialized data

            Returns
            -------
            BD
                The deserialized descriptor
            """
            if cls is BD:
                return BD.get_class_by_type(data["type"]).deserialize(data)
            raise NotImplementedError(f"Not implemented in class {cls.__name__}")

        @classmethod
        @abstractmethod
        def update_sel(
            cls,
            train_data: DeepmdDataSystem,
            type_map: list[str] | None,
            local_jdata: dict,
        ) -> tuple[dict, float | None]:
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
            # call subprocess
            cls = cls.get_class_by_type(j_get_type(local_jdata, cls.__name__))
            return cls.update_sel(train_data, type_map, local_jdata)

    setattr(BD, fwd_method_name, BD.fwd)
    delattr(BD, "fwd")

    return BD
