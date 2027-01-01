# SPDX-License-Identifier: LGPL-3.0-or-later
import dataclasses
from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )

import array_api_compat
import numpy as np
import torch

from deepmd.atomistic.charge_state import (
    CHARGE_STATE_WIDTH,
)
from deepmd.dpmodel.composition.evaluation.computation import (
    FeatureOutputs,
    sample_mat,
)
from deepmd.dpmodel.composition.terms.site import (
    BaseAtomicModel,
)
from deepmd.dpmodel.composition.terms.vacuum import (
    check_folded_reference,
    frame_reference_indices,
    reference_rows,
    requires_fp64_reference,
    static_vacuum_bias,
)
from deepmd.dpmodel.conditions.charge_state import (
    bind_model_charge_spin,
    canonicalize_charge_spin,
)
from deepmd.dpmodel.definition.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
    PRECISION_DICT,
    get_xp_precision,
    numpy_dtype,
)
from deepmd.dpmodel.definition.registry import (
    BUILTIN_DESCRIPTORS,
    BUILTIN_FITTINGS,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
    CompressionSettings,
    prepare_descriptor_tables,
)
from deepmd.dpmodel.descriptor.representation.features import (
    GraphFeatures,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.elements.output_bias import (
    preset_assigns,
)
from deepmd.dpmodel.elements.vacuum_reference import (
    reference_charge_spin,
    reference_spin,
)
from deepmd.dpmodel.fitting.projection.readout import (
    BaseFitting,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
)
from deepmd.dpmodel.long_range import (
    BaseLongRange,
)
from deepmd.dpmodel.neighbor.local.graph import (
    isolated_graph,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    extend_graph_aparam,
)
from deepmd.dpmodel.neighbor.local.ownership import (
    has_local_mapping,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
    DomainPairs,
)
from deepmd.dpmodel.nn.experts.routing import (
    ExpertCondition,
)
from deepmd.dpmodel.nn.state.module import (
    set_buffer,
)
from deepmd.dpmodel.stats.env_mat import (
    compute_group_env_stats,
    pair_exclusion_stat_path,
)
from deepmd.dpmodel.stats.moments import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.dpmodel.stats.samples import (
    StatCache,
    StatSampler,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_take_first_n,
)


def compress_learned_models(
    models: list["DPAtomicModel"],
    settings: CompressionSettings,
    *,
    descriptors: list[BaseDescriptor] | None = None,
) -> None:
    """Specialize the learned terms of one model to their deployment state."""
    if descriptors is None:
        descriptors = [model.descriptor for model in models]
    bindings = prepare_descriptor_tables(descriptors, settings)
    # Isolated atoms can have electronic states different from the frame.
    # Evaluate them with the live networks before any shared table is bound.
    for model in models:
        if model.has_chg_spin_ebd():
            model.fold_vacuum_reference()
    for bind in bindings:
        bind()
    for model in models:
        model.fold_compressed_charge_state()


@BaseAtomicModel.register("standard")
class DPAtomicModel(BaseAtomicModel):
    r"""Predict atomic properties from local descriptors.

    The atomic model computes atomic properties by first extracting a descriptor
    from the atomic environment, then passing it through a fitting network:

    .. math::
        \mathcal{D}^i = \mathcal{D}(\mathbf{R}^i, \mathbf{R}_j, \alpha_j),

    .. math::
        \mathbf{y}^i = \mathcal{F}(\mathcal{D}^i),

    where :math:`\mathcal{D}^i` is the descriptor for atom :math:`i`,
    :math:`\alpha_j` is the atom type of neighbor :math:`j`,
    :math:`\mathcal{F}` is the fitting network, and
    :math:`\mathbf{y}^i` is the predicted atomic property (energy, dipole, etc.).

    An energy model may carry a long-range module beside its fitting: it reads
    the same descriptor and adds its own atomic energy to the fitting output,
    so the atomic energy :math:`E^i` is the complete potential, including the
    interactions without a cutoff. The module is evaluated on the
    NeighborGraph route.

    Parameters
    ----------
    descriptor
        Encodes the local environment of each atom.
    fitting
        Maps descriptor features to per-atom outputs.
    type_map
        Element names in type order.
    long_range
        Optional interaction added to the atomic energy on a neighbor graph.
    recorded_vacuum_ref
        Effective isolated-atom subtraction saved with the fitting. A fresh
        fitting enables the requested subtraction only with an assigned preset.
    """

    descriptor: BaseDescriptor
    fitting_net: BaseFitting
    long_range: BaseLongRange | None
    vacuum_charge_spin: Array | None
    vacuum_spin: Array | None
    _folded_vacuum_site_energy: Array | None
    _folded_vacuum_onsite_energy: Array | None

    def __init__(
        self,
        descriptor: BaseDescriptor,
        fitting: BaseFitting,
        type_map: list[str],
        long_range: BaseLongRange | None = None,
        *,
        recorded_vacuum_ref: bool | None = None,
        **kwargs: Any,
    ) -> None:
        descriptor_types = descriptor.get_type_map()
        if descriptor_types and descriptor_types != type_map:
            raise ValueError(
                f"Descriptor type_map {descriptor_types} must match the atomic "
                f"model type_map {type_map}."
            )
        ntypes = descriptor.get_ntypes()
        if ntypes != len(type_map):
            raise ValueError(
                f"Expected {len(type_map)} descriptor types, got {ntypes}."
            )
        fitting_types = fitting.get_type_map()
        if fitting_types and fitting_types != type_map:
            raise ValueError(
                f"Fitting type_map {fitting_types} must match the atomic "
                f"model type_map {type_map}."
            )
        ntypes = getattr(fitting, "ntypes", len(type_map))
        if ntypes != len(type_map):
            raise ValueError(f"Expected {len(type_map)} fitting types, got {ntypes}.")
        super().__init__(type_map, **kwargs)
        self.add_module("descriptor", descriptor)
        self.add_module("fitting_net", fitting)
        outputs = self.fitting_output_def()
        self._has_energy_output = outputs.is_energy()
        self._has_query_output = any(field.query for field in outputs.values())
        self._check_experts()
        self.add_module("long_range", long_range)
        self.uses_output_scale = fitting.uses_output_scale
        super().init_out_stat(uses_output_statistics=fitting.uses_output_statistics)
        # The fitting records the effective subtraction even if a
        # subset of the elements retains none of the original assignments.
        if recorded_vacuum_ref is not None:
            fitting.vacuum_ref = recorded_vacuum_ref
        elif fitting.vacuum_ref:
            fitting.vacuum_ref = preset_assigns(self.preset_out_bias, fitting.var_name)
        if self.long_range is not None:
            self._check_long_range()
        self.fitting_net.reinit_exclude(self.atom_exclude_types)
        self.init_vacuum_conditions()

    def _check_output_bias(
        self, preset: dict | None, distinguish_types: bool | None = None
    ) -> None:
        super()._check_output_bias(preset, distinguish_types)
        fitting = self.fitting_net
        if not fitting.allows_preset_bias and set(self.bias_keys).intersection(
            preset or {}
        ):
            raise ValueError(
                f"{fitting.output_kind.capitalize()} models do not apply an output bias "
                "and cannot use assigned preset_out_bias values."
            )

    def _check_experts(self) -> None:
        """Validate what an MoE descriptor requires of the model."""
        # The reference of an isolated atom takes the weights of the atom it
        # references, which may follow its frame, so the references are
        # appended to the graph rather than tabulated by type.
        if (
            self.descriptor.has_experts()
            and not self.descriptor.supports_graph_vacuum()
        ):
            raise ValueError(
                "An MoE descriptor must support isolated reference atoms on the graph."
            )

    def has_builtin_components(self) -> bool:
        """Check that reconstructing the learned term preserves every equation.

        Extensions can override the equations of a built-in component while
        inheriting its serialization, including inside nested hybrids.
        """
        from deepmd.dpmodel.composition.evaluation.selection import (
            BUILTIN_ATOMIC_MODELS,
        )

        def builtin(descriptor: BaseDescriptor) -> bool:
            return type(descriptor) in BUILTIN_DESCRIPTORS and (
                not isinstance(descriptor, DescrptHybrid)
                or all(builtin(child) for child in descriptor.descrpt_list)
            )

        return (
            type(self) in BUILTIN_ATOMIC_MODELS
            and type(self.fitting_net) in BUILTIN_FITTINGS
            and builtin(self.descriptor)
        )

    def has_experts(self) -> bool:
        """Whether the descriptor or the fitting has MoE."""
        return self.descriptor.has_experts() or self.fitting_net.has_experts()

    def samples_mat(self) -> bool:
        """Only training components participate in merge-aware sampling."""
        return any(
            getattr(component, "training", False) and component.has_experts()
            for component in (self.descriptor, self.fitting_net)
        )

    def has_expert_router(self) -> bool:
        """Whether a router mixes experts in the descriptor or in the fitting."""
        return (
            self.descriptor.has_expert_router() or self.fitting_net.has_expert_router()
        )

    def _check_long_range(self) -> None:
        """Validate public descriptor support and every component contract."""
        if (
            not self._has_energy_output
            or self.get_intensive()
            or not self.do_grad_c("energy")
        ):
            raise ValueError(
                "A long-range module requires an extensive, differentiable "
                "scalar energy output."
            )
        self._check_long_range_support()
        self._check_long_range_contract()

    def _check_long_range_support(self) -> None:
        """Enforce the public support boundary on descriptor families.

        Feature declarations such as ``get_l1_channels()`` are checked
        separately and do not widen this support boundary on their own.
        """
        if not self.descriptor.supports_long_range():
            raise NotImplementedError(
                "Long-range modules support only DPA4 and DPA4C descriptors. "
                f"Got {type(self.descriptor).__name__}."
            )

    def _check_long_range_contract(self) -> None:
        """Verify graph domain, topologies, l=1, conditions, ownership and vacuum."""
        self._check_long_range_geometry(
            self.atom_exclude_types, self.pair_exclude_types
        )
        if (
            self.uses_ranked_neighbors()
            or not self.mixed_types()
            or self.requires_complete_frames()
        ):
            raise NotImplementedError(
                "A model with a long-range module requires a full mixed-type "
                "NeighborGraph without neighbor slots or complete-frame inputs."
            )
        topologies = self.required_topologies()
        if not topologies:
            raise ValueError(
                f"{type(self.long_range).__name__} must declare at least one "
                "required topology."
            )
        if len(set(topologies)) != len(topologies):
            raise ValueError(
                f"{type(self.long_range).__name__} declared duplicate required "
                f"topologies: {topologies}."
            )
        self._required_l1_channels()
        self._check_long_range_conditions()
        if self.fitting_net.vacuum_ref and not self.descriptor.supports_graph_vacuum():
            raise ValueError(
                "A vacuum-referenced model with a long-range module requires a "
                "descriptor that supports isolated reference atoms on the graph."
            )

    def _check_long_range_conditions(self) -> None:
        """Validate frame-level charge/spin conditioning for the long-range module."""
        if not self.long_range.uses_charge_spin():
            return
        if not self.add_chg_spin_ebd or not self.supports_charge_spin:
            raise ValueError(
                "Enable add_chg_spin_ebd to supply the total charge to the "
                "long-range module."
            )
        if self.get_dim_chg_spin() == 0:
            raise ValueError(
                "The descriptor folds the charge/spin condition into a fixed "
                "state, but the long-range constraint still reads charge_spin. "
                "Compress the atomic model to fix both terms to the same state."
            )

    def _prepare_long_range_topologies(
        self,
        topologies: dict[str, Any] | None,
        node_mask: Array | None,
        *,
        distributed: bool,
    ) -> dict[str, Any]:
        """Validate ownership mask and declared topologies before evaluation."""
        required = self.required_topologies()
        if distributed:
            if topologies is None or not isinstance(
                topologies.get(ALL_PAIRS), DomainPairs
            ):
                raise NotImplementedError(
                    "Explicit pair lists and reciprocal grids require a single domain. "
                    "Supply remote sources for a partitioned open frame."
                )
            required = (ALL_PAIRS,)
        missing_topologies = (
            required
            if topologies is None
            else tuple(name for name in required if name not in topologies)
        )
        if missing_topologies or node_mask is None:
            missing = []
            if missing_topologies:
                missing.append(f"topologies {missing_topologies}")
            if node_mask is None:
                missing.append("node_mask")
            raise ValueError(f"Long-range energy requires {' and '.join(missing)}.")
        return {name: topologies[name] for name in required}

    def init_vacuum_conditions(self) -> None:
        """Build the conditioning inputs of the reference atoms for the type map.

        A table exists for every condition the descriptor takes when the
        fitting references the isolated atoms (see
        :mod:`deepmd.dpmodel.elements.vacuum_reference`). With the native spin, a type
        whose spin moment the preset does not name must be named by its
        element symbol. The preset stores explicit charge and multiplicity
        values and the resolved default for each assigned reference energy.
        Unassigned types without a recorded condition use the current
        default, or [0, 1] if none is set.
        """
        set_buffer(self, "_folded_vacuum_site_energy", None, persistent=False)
        set_buffer(self, "_folded_vacuum_onsite_energy", None, persistent=False)
        vacuum_ref = self.fitting_net.vacuum_ref
        charge_spin = (
            reference_charge_spin(
                self.type_map,
                self.preset_out_bias,
                self.get_default_chg_spin(),
                self.fitting_net.var_name,
            )
            if vacuum_ref and self.add_chg_spin_ebd
            else None
        )
        set_buffer(self, "vacuum_charge_spin", charge_spin, persistent=False)
        if self.vacuum_charge_spin is not None:
            # A descriptor that measures a learned quantity from the reference
            # state of an element needs the same table the reference atoms
            # take, so that the quantity vanishes at the reference exactly.
            self.descriptor.set_reference_charge_spin(self.vacuum_charge_spin)
        spin = (
            reference_spin(self.type_map, self.preset_out_bias)
            if vacuum_ref and self.add_spin_ebd
            else None
        )
        set_buffer(self, "vacuum_spin", spin, persistent=False)

    def vacuum_conditions(self) -> dict[str, Array]:
        """Conditioning inputs of the isolated reference atom of every type.

        Returns
        -------
        dict[str, Array]
            The charge/spin conditions with shape (ntypes, 2) under
            ``charge_spin`` and the spin vectors with shape (ntypes, 3) under
            ``spin``, for the conditions the descriptor takes.
        """
        conditions = {}
        if self.vacuum_charge_spin is not None:
            conditions["charge_spin"] = self.vacuum_charge_spin
        if self.vacuum_spin is not None:
            conditions["spin"] = self.vacuum_spin
        return conditions

    @property
    def add_chg_spin_ebd(self) -> bool:
        """Whether the current descriptor is configured for charge and multiplicity."""
        return self.descriptor.has_chg_spin_ebd()

    @property
    def supports_charge_spin(self) -> bool:
        """Whether the descriptor accepts charge and multiplicity on the graph."""
        return self.descriptor.supports_charge_spin()

    @property
    def add_spin_ebd(self) -> bool:
        """Whether native spin inputs are enabled on the descriptor."""
        return self.supports_native_spin()

    def has_chg_spin_ebd(self) -> bool:
        """Check if the model has charge spin embedding."""
        return self.add_chg_spin_ebd

    def get_dim_chg_spin(self) -> int:
        """Get the dimension of charge_spin input."""
        if self.add_chg_spin_ebd:
            return self.descriptor.get_dim_chg_spin()
        return 0

    def get_default_chg_spin(self) -> list[float] | None:
        """Get the default charge_spin values."""
        if self.add_chg_spin_ebd:
            return self.descriptor.get_default_chg_spin()
        return None

    def calibration_uses_charge_spin(self) -> bool:
        """Whether descriptor calibration reads the frame charge/spin condition."""
        return self.descriptor.calibration_uses_charge_spin()

    def folded_charge_states(self) -> tuple[tuple[float, ...] | None, ...]:
        """Return distinct electronic states baked into compressed descriptor tables."""
        return self.descriptor.folded_charge_states()

    def requires_full_neighbors(self) -> bool:
        """Require the full neighborhood whenever the descriptor or long-range term does."""
        return self.long_range is not None or self.descriptor.requires_full_neighbors()

    def uses_ranked_neighbors(self) -> bool:
        """Read the effective neighborhood after loading or sharing the descriptor."""
        return self.descriptor.uses_ranked_neighbors()

    def uses_full_neighbors(self) -> bool:
        """Whether the selected descriptor uses a full neighbor graph."""
        return self.descriptor.uses_full_neighbors() and self.mixed_types()

    def supports_full_neighbors(self) -> bool:
        """Query the descriptor independently of the selected neighborhood."""
        return self.descriptor.supports_full_neighbors()

    def supports_ranked_neighbors(self) -> bool:
        """Require a selected neighborhood, a flat fitting interface and no long-range term."""
        return (
            self.long_range is None
            and self.descriptor.supports_ranked_neighbors()
            and callable(getattr(type(self.fitting_net), "call_graph", None))
        )

    def ranked_edge_precision(self) -> str | None:
        """Return the endpoint precision of the descriptor."""
        return self.descriptor.ranked_edge_precision()

    def uses_multihop_geometry(self) -> bool:
        """Report the spatial reach of an atomic prediction."""
        return self.descriptor.uses_multihop_geometry()

    def min_frame_size(self) -> int:
        """Minimum number of valid atoms per frame."""
        return self.descriptor.min_frame_size()

    def requires_complete_frames(self) -> bool:
        """Delegate the molecular geometry requirement to the descriptor."""
        return self.descriptor.requires_complete_frames()

    def observe_contacts(
        self, graph: Any, atype: Array, *, record: Callable | None = None
    ) -> None:
        """Record the batch's pair distances before evaluating the contact clamp."""
        clamp = getattr(self.descriptor, "contact_clamp", None)
        if clamp is not None:
            from deepmd.dpmodel.neighbor.local.graph import (
                frame_id_from_n_node,
            )

            clamp.observe_edges(
                graph.edge_vec,
                graph.edge_index,
                atype,
                graph.edge_mask,
                frame_id_from_n_node(graph.n_node, n_total=atype.shape[0]),
                nframes=graph.n_node.shape[0],
                record=record,
            )

    def fused_decomposition(self) -> "tuple[DPAtomicModel, None]":
        """A descriptor-fitting model is its own learned part.

        The learned part carries the long-range module of the model, if any;
        a fused pipeline that does not evaluate long-range modules declines a
        learned part with one.
        """
        return self, None

    @property
    def requires_global_count(self) -> bool:
        """Return the descriptor's frame normalization requirement."""
        return self.descriptor.requires_global_count

    @property
    def neutral_requires_global_count(self) -> bool:
        """Whether the descriptor needs global counts for neutral frames."""
        return self.descriptor.neutral_requires_global_count

    def has_long_range(self) -> bool:
        """Whether this model carries a long-range module."""
        return self.long_range is not None

    def requires_l1(self) -> bool:
        """Whether the long-range module needs the descriptor's vector channels."""
        return self.long_range is not None and self.long_range.requires_l1()

    def _required_l1_channels(self) -> int:
        """Resolve the vector width for a live or restored descriptor."""
        if not self.requires_l1():
            return 0
        channels = self.descriptor.get_l1_channels()
        if not channels:
            raise ValueError("The long-range module requires degree-one node features")
        if getattr(self.descriptor, "compress", False):
            self.check_compression_features()
        return channels

    def compression_feature_error(self) -> str | None:
        """Check the compressed descriptor against its long-range consumer."""
        if self.requires_l1() and not self.descriptor.supports_compressed_l1():
            return "Descriptor compression does not provide degree-one node features."
        return None

    def required_topologies(self) -> tuple[str, ...]:
        """The topologies of the long-range module."""
        if self.long_range is None:
            return ()
        return self.long_range.required_topologies()

    def topology_params(self) -> dict[str, dict[str, Any]]:
        """The build parameters of the topologies of the long-range module."""
        if self.long_range is None:
            return {}
        return self.long_range.topology_params()

    def has_message_passing_across_ranks(self) -> bool:
        """Whether messages must cross rank boundaries."""
        return self.descriptor.has_message_passing_across_ranks()

    def supports_edge_parallel(self) -> bool:
        """Long-range interactions require complete systems on each rank."""
        return self.long_range is None and self.descriptor.supports_edge_parallel()

    def graph_edge_dtype(self) -> str:
        """Return the descriptor's edge geometry precision for deployment."""
        return self.descriptor.graph_edge_dtype()

    def supports_graph_export(self) -> bool:
        """Whether the descriptor can be exported on a graph."""
        return self.descriptor.supports_graph_export()

    def supports_canonical_graph(self) -> bool:
        """Compact canonical graphs require all pairs inside the cutoff."""
        return self.pair_excl is None and self.descriptor.supports_canonical_graph()

    def compression_needs_min_nbor_dist(self) -> bool:
        """Whether tabulation requires a measured minimum neighbor distance."""
        return self.descriptor.compression_needs_min_nbor_dist()

    def supports_native_spin(self) -> bool:
        """Whether the descriptor accepts a native spin vector per atom."""
        return self.descriptor.supports_native_spin()

    def fitting_output_def(self) -> FittingOutputDef:
        """Describe the fitting outputs before atomic masking."""
        return self.fitting_net.output_def()

    def get_compute_stats_distinguish_types(self) -> bool:
        """Return whether the fitted output statistics are element-specific."""
        return self.fitting_net.get_distinguish_types()

    def get_intensive(self) -> bool:
        """Whether fitting statistics use a mean over contributing atoms."""
        return any(field.intensive for field in self.fitting_output_def().values())

    @property
    def output_calibration(
        self,
    ) -> Callable[[Array, Array, Array, Array], Array] | None:
        """Use the fitting head's transformation for every calibrated output."""
        fitting = self.fitting_net
        if not fitting.allows_preset_bias and not fitting.uses_output_scale:
            return None
        return fitting.calibrate_output

    def get_rcut(self) -> float:
        """Get the cut-off radius."""
        return self.descriptor.get_rcut()

    def get_sel(self) -> list[int]:
        """Get the neighbor selection."""
        return self.descriptor.get_sel()

    def set_case_embd(self, case_idx: int) -> None:
        """
        Set the case embedding of this atomic model by the given case_idx,
        typically concatenated with the output of the descriptor and fed into the fitting net.
        """
        self.fitting_net.set_case_embd(case_idx)
        if self.long_range is not None:
            self.long_range.set_case_embd(case_idx)

    def mixed_types(self) -> bool:
        """Whether all neighbor types share a single capacity."""
        return self.descriptor.mixed_types()

    def has_message_passing(self) -> bool:
        """Whether the descriptor exchanges messages between atoms."""
        return self.descriptor.has_message_passing()

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether the descriptor requires distance-ordered neighbor rows."""
        return self.descriptor.need_sorted_nlist_for_lower()

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Tabulate the descriptor and bind the matching electronic state.

        Compression must preserve all features read by the long-range
        module, whose own networks remain unchanged. A compressed
        descriptor folds the charge/spin condition into its tables, so a
        constraint that reads the total charge from the condition is folded
        to the same state, the default condition of the descriptor.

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
            Check frequency recorded in the table metadata.
        """
        self.check_compression_features()
        settings = CompressionSettings(
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
        )
        compress_learned_models([self], settings)

    def fold_compressed_charge_state(self) -> None:
        """Apply the descriptor's fixed electronic state to this term's charges."""
        if self.long_range is not None and self.long_range.uses_charge_spin():
            self.long_range.fold_charge_state(self.descriptor.get_default_chg_spin())

    def forward_atomic(
        self,
        extended_coord: Array,
        extended_atype: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
    ) -> dict[str, Array]:
        """Predict local properties on a preselected neighbor list.

        Parameters
        ----------
        extended_coord
            coordinates in extended region
        extended_atype
            atomic type in extended region
        nlist
            neighbor list. nf x nloc x nsel
        mapping
            mapping of extended indices to local indices. nf x nall
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. nf x nloc x nda
        comm_dict
            MPI communication metadata for parallel inference. ``None`` for
            non-parallel inference (default). Forwarded to the descriptor.
        charge_spin
            charge and spin parameter for descriptor. nf x 2

        Returns
        -------
        result_dict
            the result dict, defined by the `FittingOutputDef`.

        """
        self.check_bounded_neighbors()
        if self.long_range is not None or self.descriptor.has_additive_energy():
            raise NotImplementedError(
                "Long-range and additive site energies require a NeighborGraph."
            )
        with self.descriptor.autocast(self.descriptor.training):
            descriptor, rot_mat, g2, h2, _ = self.descriptor(
                extended_coord,
                extended_atype,
                nlist,
                mapping=mapping,
                comm_dict=comm_dict,
                charge_spin=self.frame_charge_spin(
                    charge_spin, nlist.shape[0], extended_coord
                ),
            )

        # Fitting tables require valid indices even at padded molecular sites.
        atype = xp_take_first_n(extended_atype, 1, nlist.shape[1])
        if self.requires_complete_frames():
            xp = array_api_compat.array_namespace(atype)
            atype = xp.where(self.make_atom_mask(atype), atype, 0)

        # The vacuum descriptor of every type is handed to a fitting that
        # references its atoms; other fittings do not take the keyword.
        fitting_kwargs: dict[str, Any] = {}
        if self.fitting_net.needs_vacuum_descriptor():
            fitting_kwargs["vacuum_descriptor"] = self.vacuum_descriptor()
        return self.fitting_net(
            descriptor,
            atype,
            gr=rot_mat,
            g2=g2,
            h2=h2,
            fparam=fparam,
            aparam=aparam,
            **fitting_kwargs,
        )

    def _live_atom_mask(self, atype: Array, dtype: Any) -> Array:
        """Return the real, non-excluded atom mask with a trailing singleton axis."""
        xp = array_api_compat.array_namespace(atype)
        ntypes = self.get_ntypes()
        valid = (atype >= 0) & (atype < ntypes)
        mask = xp.astype(valid, dtype)[..., None]
        if self.atom_excl is not None or self.fitting_net.exclude_types:
            safe_atype = xp.where(valid, atype, xp.zeros_like(atype))
            if self.atom_excl is not None:
                mask = mask * xp.astype(
                    self.atom_excl(safe_atype)[..., None],
                    dtype,
                )
            if self.fitting_net.exclude_types:
                mask = mask * xp.astype(
                    self.fitting_net.emask(safe_atype)[..., None],
                    dtype,
                )
        return mask

    def _apply_additive_energy(
        self,
        ret: dict[str, Array],
        energy: Array,
        atype: Array,
        reference: Array | None = None,
    ) -> None:
        """Add the masked site energy after subtracting a node-aligned reference."""
        xp = array_api_compat.array_namespace(energy)
        if reference is not None:
            energy = energy - xp.astype(reference, energy.dtype, copy=False)
        if energy.ndim == 2:
            count = ret["energy"].shape[0]
            atype = atype[:count]
            energy = energy[:count]
        live_mask = self._live_atom_mask(atype, energy.dtype)
        ret["energy"] = ret["energy"] + xp.astype(
            energy * live_mask, ret["energy"].dtype
        )

    def _with_query_vacancies(self, graph: "NeighborGraph") -> "NeighborGraph":
        """Use the reserved query type for vacant slots on physical and isolated grids."""
        if not self._has_query_output or graph.selection is None:
            return graph
        selection = dataclasses.replace(
            graph.selection, vacant_type=self.get_ntypes() - 1
        )
        return dataclasses.replace(graph, selection=selection)

    def _vacuum_descriptor_and_energy(self) -> tuple[Array, Array | None]:
        """Evaluate vacuum descriptor and optional additive site energy for every type."""
        if self.requires_complete_frames():
            raise ValueError(
                "A molecular descriptor cannot evaluate isolated reference atoms."
            )
        bias = self.fitting_net.bias_atom_e
        xp = array_api_compat.array_namespace(bias)
        device = array_api_compat.device(bias)
        ntypes = self.get_ntypes()
        atype = xp.arange(ntypes, dtype=xp.int64, device=device)
        conditions = {
            name: xp.asarray(table, dtype=bias.dtype, device=device)
            for name, table in self.vacuum_conditions().items()
        }
        ranked = self.descriptor.supports_ranked_neighbors()
        if not ranked and not (
            self.uses_full_neighbors() and self.descriptor.supports_graph_vacuum()
        ):
            raise NotImplementedError(
                "Isolated references require either ranked slots or a "
                "descriptor that can evaluate a full neighbor list on the graph."
            )
        # Each reference is a separate frame. The physical neighborhood
        # may be unbounded even when the reference uses vacant slots.
        graph = isolated_graph(
            ntypes,
            reference=bias,
            limit=self.descriptor.get_nsel() if ranked else None,
            precision=self.ranked_edge_precision() if ranked else None,
        )
        graph = self._with_query_vacancies(graph)
        with self.descriptor.autocast(self.descriptor.training):
            features = self.descriptor(
                graph,
                atype,
                type_embedding=self.descriptor.graph_type_embedding_table(),
                **conditions,
            )
            return features.invariant, features.site_energy

    def vacuum_descriptor(self) -> Array:
        """Descriptor of an isolated atom of every type.

        Every type is evaluated as a single-atom frame without neighbors,
        conditioned as its reference atom: the charge/spin condition of
        :meth:`vacuum_conditions` when the descriptor takes it, and the spin
        vector of its reference atom when it takes the native spin (see
        :func:`~deepmd.dpmodel.elements.vacuum_reference.reference_spin`).

        A descriptor with a reference defined by vacant slots keeps those
        slots even when it uses the full cutoff for the physical environment.

        Returns
        -------
        Array
            The vacuum descriptor with shape (ntypes, dim_descrpt), in the
            array namespace, precision and device of the fitting bias.
        """
        return self._vacuum_descriptor_and_energy()[0]

    def _vacuum_onsite_spin_energy(
        self,
        dtype: Any,
        device: Any,
        xp: Any | None = None,
    ) -> Array | None:
        """Evaluate the descriptor's additive on-site spin energy on vacuum reference atoms."""
        if not self.descriptor.has_onsite_spin_energy():
            return None
        if xp is None:
            xp = array_api_compat.array_namespace(self.fitting_net.bias_atom_e)
        ntypes = self.get_ntypes()
        atype = xp.arange(ntypes, dtype=xp.int64, device=device)
        vac_spin = self.vacuum_conditions().get("spin")
        if vac_spin is None:
            vac_spin = xp.zeros((ntypes, 3), dtype=dtype, device=device)
        else:
            vac_spin = xp.asarray(vac_spin, dtype=dtype, device=device)
        return self.descriptor.onsite_spin_energy(vac_spin, atype)

    def require_zero_additive_at_reference(
        self,
        orig_bias: np.ndarray,
        vac_desc: Array,
        vac_site_e: Array | None,
        vac_onsite: Array | None,
    ) -> None:
        """Check the folded energy at every active isolated reference atom."""
        fitting = self.fitting_net
        bias = fitting.bias_atom_e
        xp = array_api_compat.array_namespace(vac_desc)
        device = array_api_compat.device(vac_desc)
        ntypes = self.get_ntypes()
        atype = xp.reshape(
            xp.arange(ntypes, dtype=xp.int64, device=device), (ntypes, 1)
        )
        ret = fitting(
            xp.reshape(vac_desc, (ntypes, 1, vac_desc.shape[-1])),
            atype,
        )
        fit_out = ret["energy"]
        for energy in (vac_site_e, vac_onsite):
            if energy is not None:
                self._apply_additive_energy(
                    ret, xp.reshape(energy, (ntypes, 1, -1)), atype
                )
        total = to_numpy_array(xp.reshape(ret["energy"], (ntypes, -1))).astype(
            np.float64
        )
        active = to_numpy_array(
            xp.reshape(self._live_atom_mask(atype, vac_desc.dtype), (ntypes, 1))
        ).astype(np.float64)
        # Direct fitting evaluation applies fitting exclusions but bypasses
        # the atomic model's final mask.
        if self.atom_excl is not None:
            total *= to_numpy_array(self.atom_excl(atype))
        # The descriptor and fitting can compute at lower precision than
        # the arrays used to exchange their inputs and outputs.
        dtypes = {
            numpy_dtype(arr)
            for arr in (vac_desc, bias, fit_out, vac_site_e, vac_onsite)
            if arr is not None
        }
        for module in (fitting, self.descriptor):
            prec = getattr(module, "precision", None)
            if isinstance(prec, str) and prec.lower() in PRECISION_DICT:
                dtypes.add(np.dtype(PRECISION_DICT[prec.lower()]))
        check_folded_reference(
            orig_bias * active,
            total,
            to_numpy_array(bias) * active,
            min(dtype.itemsize for dtype in dtypes),
        )

    @torch.no_grad()
    def fold_vacuum_reference(self) -> None:
        """Fold the vacuum reference so deployment carries no isolated reference atoms.

        Under uniform conditioning, both the fitting reference and any static
        additive descriptor energies are folded into ``fitting.bias_atom_e``.
        With ``fparam`` / ``aparam``, the fitting caches ``vacuum_table`` and
        the static additive vacuum energies are cached once on the atomic model
        so inference never re-evaluates the descriptor on isolated reference
        atoms.
        """
        fitting = self.fitting_net
        if not fitting.needs_vacuum_descriptor():
            return
        if requires_fp64_reference(self):
            fitting.bias_atom_e = static_vacuum_bias(self)
            fitting.vacuum_ref = False
            return
        self._fold_reference_at_model_precision()

    def _fold_reference_at_model_precision(self) -> None:
        """Evaluate isolated atoms and store fixed contributions on this model."""
        fitting = self.fitting_net
        fold_energy = self._has_energy_output and fitting.vacuum_ref
        orig_bias = (
            to_numpy_array(fitting.bias_atom_e).astype(np.float64, copy=True)
            if fold_energy
            else None
        )
        vac_desc, vac_site_e = self._vacuum_descriptor_and_energy()
        vac_onsite = (
            self._vacuum_onsite_spin_energy(
                fitting.bias_atom_e.dtype,
                array_api_compat.device(fitting.bias_atom_e),
            )
            if fold_energy
            else None
        )
        fitting.fold_vacuum_reference(vac_desc)
        if not fold_energy:
            return
        if not fitting.vacuum_ref:
            xp_b = array_api_compat.array_namespace(fitting.bias_atom_e)
            dev_b = array_api_compat.device(fitting.bias_atom_e)
            active = to_numpy_array(
                self._live_atom_mask(
                    xp_b.arange(self.get_ntypes(), dtype=xp_b.int64, device=dev_b),
                    fitting.bias_atom_e.dtype,
                )
            ).astype(GLOBAL_NP_FLOAT_PRECISION)
            delta_bias = np.zeros_like(to_numpy_array(fitting.bias_atom_e))
            for energy in (vac_site_e, vac_onsite):
                if energy is not None:
                    delta_bias = delta_bias + to_numpy_array(energy).astype(
                        GLOBAL_NP_FLOAT_PRECISION
                    )
            delta_bias = delta_bias * active
            if np.any(delta_bias):
                fitting["bias_atom_e"] = (
                    to_numpy_array(fitting.bias_atom_e) - delta_bias
                )
            assert orig_bias is not None
            self.require_zero_additive_at_reference(
                orig_bias, vac_desc, vac_site_e, vac_onsite
            )
        else:
            for name, energy in (
                ("_folded_vacuum_site_energy", vac_site_e),
                ("_folded_vacuum_onsite_energy", vac_onsite),
            ):
                table = (
                    None
                    if energy is None
                    else to_numpy_array(energy).astype(
                        GLOBAL_NP_FLOAT_PRECISION, copy=True
                    )
                )
                set_buffer(self, name, table, persistent=False)

    def append_vacuum_frames(
        self,
        graph: "NeighborGraph",
        atype: Array,
        charge_spin: Array | None,
        spin: Array | None,
        reference_type: Array | None = None,
    ) -> tuple["NeighborGraph", Array, Array | None, Array | None]:
        """Append isolated reference atoms as single-node frames.

        The isolated nodes follow the physical node axis, including its
        padding. Each uses the conditions stored for its reference type.
        No edge connects a reference node to a physical atom.

        Parameters
        ----------
        graph : NeighborGraph
            Neighbor graph of the real frames.
        atype : Array
            Flat node types with shape (N,).
        charge_spin : Array, optional
            Charge/spin condition of the real frames with shape (nf, 2) or
            (1, 2); None takes the descriptor default.
        spin : Array, optional
            Per-node spin vectors with shape (N, 3), or None.
        reference_type : Array, optional
            Types of the reference atoms with shape (R,); None appends one
            atom of every type in type order.

        Returns
        -------
        tuple
            The extended graph, node types, charge/spin conditions and spin
            vectors, each with the reference entries appended.
        """
        from deepmd.dpmodel.neighbor.local.graph import (
            append_isolated_frames,
        )

        xp = array_api_compat.array_namespace(atype, graph.edge_vec)
        device = array_api_compat.device(atype)
        dtype = graph.edge_vec.dtype
        nf = graph.n_node.shape[0]
        conditions = self.vacuum_conditions()
        if reference_type is None:
            reference_type = xp.arange(
                self.get_ntypes(), dtype=atype.dtype, device=device
            )
        graph = append_isolated_frames(graph, atype.shape[0], reference_type.shape[0])
        atype = xp.concat([atype, xp.astype(reference_type, atype.dtype)], axis=0)
        if self.add_chg_spin_ebd:
            charge_spin = self.frame_charge_spin(charge_spin, nf, graph.edge_vec)
            if charge_spin is None:
                raise ValueError("`charge_spin` is required for this descriptor.")
            # one row per real frame, one for the padding frame, one per reference
            charge_spin = xp.concat(
                [
                    xp.astype(charge_spin, dtype, copy=False),
                    xp.zeros((1, CHARGE_STATE_WIDTH), dtype=dtype, device=device),
                    xp.take(
                        xp.asarray(
                            conditions["charge_spin"], dtype=dtype, device=device
                        ),
                        reference_type,
                        axis=0,
                    ),
                ],
                axis=0,
            )
        if self.add_spin_ebd and spin is not None:
            spin = xp.concat(
                [
                    xp.reshape(spin, (-1, 3)),
                    xp.take(
                        xp.asarray(conditions["spin"], dtype=spin.dtype, device=device),
                        reference_type,
                        axis=0,
                    ),
                ],
                axis=0,
            )
        return graph, atype, charge_spin, spin

    def bind_functions(self, choose: Callable) -> Callable:
        """Bind the descriptor and readout independently to their live weights."""
        if type(self).forward_atomic_graph is not DPAtomicModel.forward_atomic_graph:
            return self
        evaluate = partial(
            self.forward_atomic_graph,
            descriptor=choose(self.descriptor, self.descriptor),
            fitting=choose(self.fitting_net, self.fitting_net.call_graph),
        )
        return partial(self, evaluate=evaluate)

    def forward_atomic_graph(
        self,
        graph: "NeighborGraph",
        atype: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        comm_dict: dict | None = None,
        topologies: dict[str, Any] | None = None,
        node_mask: Array | None = None,
        feature_outputs: FeatureOutputs | None = None,
        mat_draws: tuple[Array | None, ...] | None = None,
        descriptor: Callable | None = None,
        fitting: Callable | None = None,
    ) -> dict[str, Array]:
        """Evaluate the descriptor and fitting on the flat node axis.

        Gather frame parameters by node and add long-range energy on physical
        nodes. The enclosing model applies the final mask and reduction.
        Inputs follow :meth:`forward_common_atomic_graph`. When ``graph.n_local``
        is available, ``aparam`` may also have shape (nf, local_capacity, nda).
        Only descriptors that support ``charge_spin`` receive this argument.

        The descriptor and the hidden fitting activation can also be
        returned to a caller. A feature-only request omits the final
        projection, references and interaction energies.
        """
        from deepmd.dpmodel.neighbor.local.graph import (
            frame_id_from_n_node,
        )
        from deepmd.tensors.segments import (
            segment_sum,
        )

        xp = array_api_compat.array_namespace(graph.edge_vec)
        self.check_graph_selection(graph)
        if graph.selection is not None:
            graph = self._with_query_vacancies(graph)
            precision = self.ranked_edge_precision()
            dtype = get_xp_precision(xp, precision) if precision is not None else None
            if dtype is not None and graph.edge_vec.dtype != dtype:
                raise ValueError(
                    f"Ranked displacements require endpoints in descriptor precision "
                    f"{dtype}, got {graph.edge_vec.dtype}."
                )
            if (
                comm_dict is not None
                and graph.n_node.shape[0] != 1
                and not has_local_mapping(comm_dict)
            ):
                raise ValueError(
                    "A domain-decomposed neighborhood requires a single frame."
                )
        # === Step 1. Resolve conditions on the physical node axis ===
        # The long-range module reads the frame conditions of the real frames,
        # with the defaults the descriptor and fitting fall back on.
        n_node = graph.n_node
        l1_channels = 0
        long_range_topologies: dict[str, Any] | None = None
        only_features = feature_outputs is not None and feature_outputs.only
        hidden = feature_outputs is not None and feature_outputs.needs_fitting
        if self.long_range is not None and not only_features:
            long_range_topologies = self._prepare_long_range_topologies(
                topologies, node_mask, distributed=comm_dict is not None
            )
            l1_channels = self._required_l1_channels()
            self._check_long_range_conditions()
            fparam_frame, charge_spin_frame = self.frame_conditions(
                fparam, charge_spin, n_node.shape[0], graph.edge_vec
            )
        # === Step 2. Evaluate the physical and reference features ===
        descriptor_training = getattr(self.descriptor, "training", False)
        frame_weights = self.descriptor.has_expert_router() or (
            descriptor_training and self.descriptor.has_experts()
        )
        condition = None
        if frame_weights or (
            (not only_features or hidden)
            and getattr(self.fitting_net, "training", False)
            and self.fitting_net.has_experts()
        ):
            if mat_draws is None:
                mat_draws = sample_mat(
                    (self.samples_mat(),), graph.edge_vec, graph.n_node.shape[0]
                )
            (draw,) = mat_draws
            condition = self.expert_condition(graph, atype, charge_spin, draw)
        descriptor_condition = condition if frame_weights else None
        if descriptor_condition is not None and not descriptor_training:
            # A fixed router still reads electronic state, while a trainable
            # fitting network may apply MAT to the same physical frames.
            descriptor_condition = dataclasses.replace(
                descriptor_condition, mat_draw=None
            )
        features, vacuum, site_ref = self._descriptor_features(
            graph,
            atype,
            charge_spin,
            spin,
            comm_dict,
            node_mask,
            descriptor_condition,
            l1_channels=l1_channels,
            vacuum=not only_features and self.fitting_net.needs_vacuum_descriptor(),
            descriptor=descriptor,
        )
        if feature_outputs is not None and "descriptor" in feature_outputs.names:
            feature_outputs.values["descriptor"] = features.invariant
        if only_features and not hidden:
            return feature_outputs.values

        # === Step 3. Fit physical nodes under their original frame conditions ===
        frame_id = None
        if fparam is not None or (
            hidden and "structural_feature" in feature_outputs.names
        ):
            frame_id = frame_id_from_n_node(graph.n_node, n_total=atype.shape[0])
        fparam_node = None if fparam is None else xp.take(fparam, frame_id, axis=0)
        aparam_node = extend_graph_aparam(
            aparam, graph.n_node, graph.n_local, atype.shape[0]
        )
        fitting_kwargs = {}
        if condition is not None and self.fitting_net.has_experts():
            fitting_kwargs["condition"] = condition
        if only_features:
            activation = self.fitting_net.graph_features(
                features.invariant,
                atype,
                fparam=fparam_node,
                aparam=aparam_node,
                **fitting_kwargs,
            )
        else:
            if vacuum is not None:
                fitting_kwargs["vacuum_descriptor"] = vacuum
            if hidden:
                fitting_kwargs["feature_outputs"] = feature_outputs.values
            elif aparam_node is not None:
                fitting_kwargs["node_mask"] = node_mask
            if fitting is None:
                fitting = self.fitting_net.call_graph
            ret = fitting(
                features.invariant,
                atype,
                gr=features.rot_mat,
                g2=None,
                h2=None,
                fparam=fparam_node,
                aparam=aparam_node,
                **fitting_kwargs,
            )
            if hidden:
                activation = feature_outputs.values.pop("atomic_feature")
        if hidden:
            if "atomic_feature" in feature_outputs.names:
                feature_outputs.values["atomic_feature"] = activation
            if "structural_feature" in feature_outputs.names:
                feature_outputs.contributors = node_mask
                feature_outputs.values["structural_feature"] = segment_sum(
                    xp.where(node_mask[:, None], activation, xp.zeros_like(activation)),
                    frame_id,
                    graph.n_node.shape[0],
                )
        if only_features:
            return feature_outputs.values

        # === Step 4. Add physical site and interaction energies ===
        if self._has_energy_output and features.site_energy is not None:
            self._apply_additive_energy(ret, features.site_energy, atype, site_ref)
        if (
            self._has_energy_output
            and spin is not None
            and self.descriptor.has_onsite_spin_energy()
        ):
            count = ret["energy"].shape[0]
            types = atype[:count]
            energy = self.descriptor.onsite_spin_energy(spin[:count], types)
            if energy is not None:
                reference = None
                if self.fitting_net.vacuum_ref:
                    table = self._folded_vacuum_onsite_energy
                    if table is None:
                        table = self._vacuum_onsite_spin_energy(
                            energy.dtype, array_api_compat.device(energy), xp=xp
                        )
                    if table is not None:
                        reference = reference_rows(table, types)
                self._apply_additive_energy(ret, energy, types, reference)
        if self.long_range is not None:
            assert long_range_topologies is not None
            lr_energy = self.long_range(
                features.invariant,
                atype,
                node_mask,
                n_node,
                long_range_topologies,
                fparam=fparam_frame,
                aparam=aparam_node,
                charge_spin=charge_spin_frame,
                l1=features.l1,
            )
            if lr_energy.shape != ret["energy"].shape:
                raise ValueError(
                    "Expected long-range energy with shape "
                    f"{tuple(ret['energy'].shape)}, got {tuple(lr_energy.shape)}."
                )
            ret["energy"] = ret["energy"] + lr_energy
        return ret

    def _descriptor_features(
        self,
        graph: "NeighborGraph",
        atype: Array,
        charge_spin: Array | None,
        spin: Array | None,
        comm_dict: dict | None,
        node_mask: Array | None,
        condition: ExpertCondition | None,
        *,
        l1_channels: int,
        vacuum: bool,
        descriptor: Callable | None = None,
    ) -> tuple[GraphFeatures, Array | None, Array | None]:
        """Separate physical features, fitting references and site-energy offsets.

        References share the physical graph only when the descriptor supports
        isolated frames. With frame-dependent weights, an isolated atom is
        shared by nodes of the same frame and type.
        """
        types = atype
        reference_start = None
        reference_index = None
        if vacuum and self.descriptor.supports_graph_vacuum():
            reference_start = atype.shape[0]
            if condition is None:
                graph, types, charge_spin, spin = self.append_vacuum_frames(
                    graph, atype, charge_spin, spin
                )
            else:
                graph, types, charge_spin, spin, condition, reference_index = (
                    self.append_frame_vacuum_frames(
                        graph, atype, spin, condition, node_mask
                    )
                )

        kwargs = {}
        if condition is not None:
            kwargs["condition"] = condition
        if self.supports_native_spin():
            kwargs["spin"] = spin
        if self.supports_charge_spin:
            kwargs["charge_spin"] = charge_spin
        if l1_channels:
            kwargs["return_l1"] = True
        type_embedding = self.descriptor.graph_type_embedding_table()
        if descriptor is None:
            descriptor = self.descriptor
        with self.descriptor.autocast(self.descriptor.training):
            features = descriptor(
                graph,
                types,
                type_embedding=type_embedding,
                comm_dict=comm_dict,
                **kwargs,
            )
        if l1_channels:
            expected = (types.shape[0], 3, l1_channels)
            if features.l1 is None or features.l1.shape != expected:
                raise ValueError(
                    f"Expected degree-one node features with shape {expected}, "
                    f"got {None if features.l1 is None else features.l1.shape}."
                )

        descriptor = None
        site = self._folded_vacuum_site_energy
        if reference_start is not None:
            descriptor = features.invariant[reference_start:]
            if features.site_energy is not None:
                site = features.site_energy[reference_start:]
            if reference_index is not None:
                descriptor = reference_rows(descriptor, atype, reference_index)
                descriptor = descriptor[:, None, :]
            features = GraphFeatures(
                *(
                    None if field is None else field[:reference_start]
                    for field in features
                )
            )
        elif vacuum:
            descriptor, site = self._vacuum_descriptor_and_energy()

        site_ref = None
        if self._has_energy_output and self.fitting_net.vacuum_ref and site is not None:
            site_ref = reference_rows(site, atype, reference_index)
        return features, descriptor, site_ref

    def expert_condition(
        self,
        graph: "NeighborGraph",
        atype: Array,
        charge_spin: Array | None,
        mat_draw: Array | None,
    ) -> ExpertCondition:
        """
        Conditions of the frames of the real nodes, which the MoE reads.

        The descriptor and fitting share one draw per frame so equal
        probabilities select the same frames for merge-aware training.

        Parameters
        ----------
        graph
            Neighbor graph of the real frames.
        atype
            Flat node types with shape (N,).
        charge_spin
            Charge/spin condition with shape (nf, 2) or (1, 2), or None for
            the default.
        mat_draw
            Shared uniform samples with shape (nf,), or None to retain
            element-specific weights on every frame.

        Returns
        -------
        ExpertCondition
            The conditions of the real nodes.
        """
        from deepmd.dpmodel.neighbor.local.graph import (
            frame_id_from_n_node,
        )

        nf = graph.n_node.shape[0]
        return ExpertCondition(
            node_frame=frame_id_from_n_node(graph.n_node, n_total=atype.shape[0]),
            charge_spin=self.frame_charge_spin(charge_spin, nf, graph.edge_vec),
            mat_draw=mat_draw,
        )

    def append_frame_vacuum_frames(
        self,
        graph: "NeighborGraph",
        atype: Array,
        spin: Array | None,
        condition: ExpertCondition,
        node_mask: Array | None,
    ) -> tuple[
        "NeighborGraph", Array, Array | None, Array | None, ExpertCondition, Array
    ]:
        """
        Append the reference of every atom of an MoE descriptor.

        The reference of an atom is an isolated atom of its type with the
        MoE weights of the frame of the atom, so one single-node frame is
        appended per (frame, type) pair present. Its features take the
        reference state of the type (see :meth:`append_vacuum_frames`).

        Parameters
        ----------
        graph
            Neighbor graph of the real frames.
        atype
            Flat node types with shape (N,).
        spin
            Per-node spin vectors with shape (N, 3), or None.
        condition
            Conditions of the real nodes; its charge/spin conditions are
            those of the real frames.
        node_mask
            Mask of the nodes whose types are referenced, with shape (N,);
            None references the types of all nodes.

        Returns
        -------
        tuple
            The extended graph, node types, charge/spin conditions, spin
            vectors and conditions, and the reference index of each physical
            node with shape (N,). Masked nodes have no reference requirement.
        """
        xp = array_api_compat.array_namespace(atype, graph.edge_vec)
        ntypes = self.get_ntypes()
        keys, reference_index = frame_reference_indices(
            atype, condition.node_frame, node_mask, graph.n_node.shape[0], ntypes
        )
        graph, atype, charge_spin, spin = self.append_vacuum_frames(
            graph, atype, condition.charge_spin, spin, reference_type=keys % ntypes
        )
        condition = dataclasses.replace(
            condition,
            node_frame=xp.concat([condition.node_frame, keys // ntypes], axis=0),
        )
        return graph, atype, charge_spin, spin, condition, reference_index

    def get_embedding_spec(
        self, xp: Any, edge_dtype: Any, *, ranked: bool | None = None
    ) -> tuple[int, Any]:
        """Return the width and output dtype of the graph's node descriptors.

        A composition can supply ranked edges to a child that uses a full
        neighborhood on its own. Ranked features use the fitting interface
        precision regardless of the descriptor's working precision.
        """
        if ranked is None:
            ranked = self.uses_ranked_neighbors()
        dtype = (
            get_xp_precision(xp, "global")
            if ranked
            else self.descriptor.graph_output_dtype(xp, edge_dtype)
        )
        return self.descriptor.get_dim_out(), dtype

    def frame_conditions(
        self,
        fparam: Array | None,
        charge_spin: Array | None,
        nf: int,
        reference: Array,
    ) -> tuple[Array | None, Array | None]:
        """Frame parameters and charge/spin condition with their defaults resolved.

        Parameters
        ----------
        fparam
            Frame parameters with shape (nf, numb_fparam), or None.
        charge_spin
            Charge/spin condition with shape (nf, 2) or (1, 2), or None.
        nf
            The number of frames.
        reference
            An array giving the namespace, dtype and device of the defaults.

        Returns
        -------
        tuple
            The frame parameters with shape (nf, numb_fparam) and the
            charge/spin condition with shape (nf, 2), each None when the model
            takes no such input or it has no default.
        """
        xp = array_api_compat.array_namespace(reference)
        device = array_api_compat.device(reference)
        if fparam is None and self.has_default_fparam():
            default_fparam = xp.asarray(
                self.get_default_fparam(), dtype=reference.dtype, device=device
            )
            fparam = xp.tile(xp.reshape(default_fparam, (1, -1)), (nf, 1))
        return fparam, self.frame_charge_spin(charge_spin, nf, reference)

    def frame_charge_spin(
        self, charge_spin: Array | None, nf: int, reference: Array
    ) -> Array | None:
        """Charge/spin condition of every frame with its default resolved.

        Parameters
        ----------
        charge_spin
            Charge/spin condition with shape (nf, 2) or (1, 2), or None.
        nf
            The number of frames.
        reference
            An array giving the namespace, dtype and device of the default.

        Returns
        -------
        Array or None
            The condition with shape (nf, 2), or None when the model takes no
            charge/spin condition or it has no default.
        """
        if not self.get_dim_chg_spin():
            return bind_model_charge_spin(self, nf, charge_spin)
        default = None
        if charge_spin is None:
            default = self.descriptor.get_default_chg_spin()
            if default is None:
                return None
        return canonicalize_charge_spin(
            charge_spin, default, nf=nf, ref=reference, cast=False
        )

    def _compute_input_stats(
        self, sampler: StatSampler, *, root: StatCache | None, path: StatCache | None
    ) -> None:
        selection = sampler.selection
        if (
            selection is not None
            and (targets := self.descriptor._env_stat_targets(selection)) is not None
        ):
            compute_group_env_stats(targets, sampler, path)
        else:
            desc_path = (
                path
                if selection is not None
                else pair_exclusion_stat_path(
                    path,
                    (*sampler.pair_exclude_types, *self.get_pair_exclude_types()),
                )
            )
            self.descriptor.compute_input_stats(sampler, desc_path)
        self.compute_fitting_input_stats(sampler, path)

    def _set_atom_exclude(self, exclude_types: list[int] | None) -> None:
        """Replace both masks after the fitting accepts the exclusions."""
        self.fitting_net.reinit_exclude(exclude_types)
        super()._set_atom_exclude(exclude_types)

    def validate_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Check every consumer of the element numbering before reordering rows."""
        super().validate_type_map(type_map)
        source = model_with_new_type_stat
        self.descriptor.validate_type_map(
            type_map, None if source is None else source.descriptor
        )
        self.fitting_net.validate_type_map(type_map)
        if self.long_range is not None:
            self.long_range.validate_type_map(type_map)

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Reorder model components, using reference statistics for the descriptor."""
        self.validate_type_map(type_map, model_with_new_type_stat)
        self.descriptor.change_type_map(
            type_map=type_map,
            model_with_new_type_stat=model_with_new_type_stat.descriptor
            if model_with_new_type_stat is not None
            else None,
        )
        self.fitting_net.change_type_map(type_map=type_map)
        if self.long_range is not None:
            self.long_range.change_type_map(type_map=type_map)
        super().change_type_map(type_map, model_with_new_type_stat)
        self.init_vacuum_conditions()

    def compute_fitting_input_stats(
        self,
        sampled_func: Callable[[], list[dict]] | list[dict],
        stat_file_path: StatCache | None = None,
    ) -> None:
        """Calibrate fitting and long-range networks from the same samples."""
        self.fitting_net.compute_input_stats(
            sampled_func,
            protection=self.data_stat_protect,
            stat_file_path=stat_file_path,
        )
        if self.long_range is not None:
            self.long_range.compute_input_stats(
                sampled_func,
                protection=self.data_stat_protect,
                stat_file_path=stat_file_path,
            )

    def compute_long_range_network_stat(
        self, sampled_func: Callable[[], list[dict]]
    ) -> None:
        """Collect long-range network moments before sharing the task's kernel."""
        self.long_range.compute_network_input_stats(
            self.prepare_stat_sampler(sampled_func),
            protection=self.data_stat_protect,
        )

    def serialize(self) -> dict:
        dd = super().serialize()
        dd.update(
            {
                "@class": "Model",
                "type": "standard",
                "@version": 2,
                "descriptor": self.descriptor.serialize(),
                "fitting": self.fitting_net.serialize(),
            }
        )
        if self.data_stat_protect != DEFAULT_STAT_PROTECT:
            dd["data_stat_protect"] = self.data_stat_protect
        # Version 3 requires a reader that can evaluate long-range interactions.
        if self.long_range is not None:
            dd["@version"] = 3
            dd["long_range"] = self.long_range.serialize()
        return dd

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "DPAtomicModel":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 3, 2)
        data.pop("@class")
        data.pop("type")
        data["descriptor"] = BaseDescriptor.deserialize(data["descriptor"])
        if isinstance(data["fitting"], dict):
            data["fitting"] = BaseFitting.deserialize(data["fitting"])
        if not data["fitting"].allows_preset_bias:
            # Raw outputs have no calibration offset. Historical records
            # may carry inactive assignments alongside the learned weights.
            data.pop("preset_out_bias", None)
        data["recorded_vacuum_ref"] = data["fitting"].vacuum_ref
        long_range = data.pop("long_range", None)
        if long_range is not None:
            data["long_range"] = BaseLongRange.deserialize(long_range)
        return super().deserialize(data)

    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this atomic model."""
        return self.fitting_net.get_dim_fparam()

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this atomic model."""
        return self.fitting_net.get_dim_aparam()

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        return self.fitting_net.has_default_fparam()

    def get_default_fparam(self) -> list[float] | None:
        """Get the default frame parameters."""
        return self.fitting_net.get_default_fparam()

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return self.fitting_net.get_sel_type()
