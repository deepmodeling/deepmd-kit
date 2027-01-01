# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import dataclasses
import math
from abc import (
    abstractmethod,
)
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.composition.evaluation.computation import (
    FeatureOutputs,
)
from deepmd.dpmodel.conditions.charge_state import (
    require_calibration_charge_spin,
)
from deepmd.dpmodel.conditions.inputs import (
    folded_charge_state,
)
from deepmd.dpmodel.definition.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.dpmodel.definition.registry import (
    PluginRegistry,
    PluginVariant,
    check_graph_implementation,
)
from deepmd.dpmodel.elements.output_bias import (
    add_type_bias,
    canonical_bias,
    check_preset_out_bias,
    missing_preset_types,
    preset_out_bias_rows,
    preset_type_check,
    recover_nonfinite_preset_bias,
    remap_preset_out_bias,
)
from deepmd.dpmodel.elements.type_map import (
    map_atom_exclude_types,
    map_pair_exclude_types,
    source_rows_for_target_types,
)
from deepmd.dpmodel.fitting.projection.readout import (
    BaseFitting,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
    do_mask,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    AtomExclusions,
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    count_frame_nodes,
    node_ownership_mask,
    node_validity_mask,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    build_batch_graph,
    mask_graph_spin,
    prepare_graph_fields,
    restore_model_output,
)
from deepmd.dpmodel.neighbor.topology.requirements import (
    has_periodic_topology,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
)
from deepmd.dpmodel.stats.moments import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.dpmodel.stats.samples import (
    StatCache,
    StatSampler,
    map_stat_sampler,
)
from deepmd.execution.geometry.topology import (
    build_topologies,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_asarray_nodetach,
    xp_take_first_n,
    xp_type_indices,
)


class BaseAtomicModel(Module, PluginVariant, PluginRegistry, registry="atomic model"):
    """Base interface mapping local atomic environments to per-atom outputs.

    The local environment includes the selected neighbor indices and the
    corresponding coordinates and atom types, together with optional frame,
    atomic, or descriptor-specific conditioning inputs.  Concrete subclasses
    may learn a descriptor-plus-fitting map, interpolate a fixed pair table, or
    combine outputs from existing atomic models. Compositions report the
    capabilities of their components for the selected neighborhood.

    The atomic model that fits an output owns the regression cutoff
    ``rcond``, including for an output shared by a composition. It stores the
    fitted bias and standard deviation in fitting-output order.
    """

    fixed_charge_spin: tuple[float, float] | None = None
    uses_output_scale = False
    calibration_buffers = ("out_bias", "out_std")
    out_bias: Array
    out_std: Array

    @staticmethod
    def _validate_plugin(cls: type) -> None:
        """Require graph equations for each overridden atomic prediction."""
        check_graph_implementation(cls, "forward_atomic_graph", ("forward_atomic",))
        check_graph_implementation(
            cls, "forward_common_atomic_graph", ("forward_common_atomic",)
        )

    def __init__(
        self,
        type_map: list[str],
        atom_exclude_types: list[int] | None = None,
        pair_exclude_types: list[tuple[int, int]] | None = None,
        rcond: float | None = None,
        preset_out_bias: dict | None = None,
        data_stat_protect: float = DEFAULT_STAT_PROTECT,
    ) -> None:
        super().__init__()
        self.type_map = type_map
        BaseAtomicModel._set_atom_exclude(self, atom_exclude_types)
        self._set_pair_exclude(pair_exclude_types)
        self.rcond = rcond
        self.preset_out_bias = canonical_bias(preset_out_bias, type_map)
        self.data_stat_protect = data_stat_protect
        self._observed_type: list[str] | None = None

    @abstractmethod
    def fitting_output_def(self) -> FittingOutputDef:
        """Describe the raw atomic outputs."""

    @abstractmethod
    def get_rcut(self) -> float:
        """Return the cutoff radius."""

    def get_ntypes(self) -> int:
        """Return the number of atom types."""
        return len(self.get_type_map())

    @abstractmethod
    def get_sel(self) -> list[int]:
        """Return the neighbor capacities by type."""

    @abstractmethod
    def set_case_embd(self, case_idx: int) -> None:
        """Set the task embedding used by the model."""

    def get_nsel(self) -> int:
        """Return the total neighbor capacity."""
        return sum(self.get_sel())

    def get_nnei(self) -> int:
        """Return the total neighbor capacity."""
        return self.get_nsel()

    @property
    def atom_exclude_types(self) -> list[int]:
        """Return the excluded atom types in the order of the input."""
        return [] if self.atom_excl is None else self.atom_excl.get_exclude_types()

    @property
    def pair_exclude_types(self) -> list[tuple[int, int]]:
        """Return the excluded atom-type pairs in the order of the input."""
        return [] if self.pair_excl is None else self.pair_excl.input_pairs

    def get_pair_exclude_types(self) -> list[tuple[int, int]]:
        """Return the excluded atom-type pairs."""
        return self.pair_exclude_types

    @abstractmethod
    def get_dim_fparam(self) -> int:
        """Return the dimension of the frame parameters."""

    @abstractmethod
    def get_dim_aparam(self) -> int:
        """Return the dimension of the atomic parameters."""

    def get_sel_type(self) -> list[int]:
        """Return the contributing atom types, or an empty list for all types."""
        excluded = set(self.atom_exclude_types)
        if not excluded:
            return []
        return [i for i in range(self.get_ntypes()) if i not in excluded]

    def contributing_types(self) -> set[int] | None:
        """Keep the all-types shorthand distinct from an empty contribution.

        Only ``None`` denotes an unrestricted selection. A set retains explicit
        type IDs even when it covers every type or contains no types.
        """
        selected = self.get_sel_type()
        if not selected and not self.atom_exclude_types:
            return None
        return set(selected or range(self.get_ntypes())).difference(
            self.atom_exclude_types
        )

    def is_aparam_nall(self) -> bool:
        """Whether atomic parameters include halo sites in addition to owned atoms."""
        return False

    @abstractmethod
    def mixed_types(self) -> bool:
        """Whether each neighbor row mixes atom types."""

    @abstractmethod
    def has_message_passing(self) -> bool:
        """Whether the model exchanges messages between sites."""

    @abstractmethod
    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether bounded neighbor rows must be sorted by distance."""

    @abstractmethod
    def forward_atomic_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        comm_dict: dict | None = None,
        topologies: dict[str, Any] | None = None,
        node_mask: Array | None = None,
    ) -> dict[str, Array]:
        """Compute raw atomic outputs on the flat graph node axis."""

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
        """Compute raw outputs from preselected neighbor rows when supported."""
        raise NotImplementedError(
            f"{type(self).__name__} requires a NeighborGraph. "
            "Use forward_common_atomic_graph for atomic predictions."
        )

    def make_atom_mask(self, atype: Array) -> Array:
        """Identify real atoms, excluding negative-type padding sites."""
        return atype >= 0

    def do_grad_r(self, var_name: str | None = None) -> bool:
        """Whether the named output or any output admits coordinate derivatives."""
        outputs = self.fitting_output_def()
        if var_name is None:
            return any(outputs[key].r_differentiable for key in outputs.keys())
        return outputs[var_name].r_differentiable

    def do_grad_c(self, var_name: str | None = None) -> bool:
        """Whether the named output or any output admits cell derivatives."""
        outputs = self.fitting_output_def()
        if var_name is None:
            return any(outputs[key].c_differentiable for key in outputs.keys())
        return outputs[var_name].c_differentiable

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Tabulate the model's geometric functions."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support compression."
        )

    def compression_needs_min_nbor_dist(self) -> bool:
        """Whether compression requires the minimum neighbor distance."""
        return True

    @property
    def observed_type(self) -> list[str] | None:
        """Return the declared model elements or those found during statistics."""
        return self._observed_type

    @observed_type.setter
    def observed_type(self, elements: list[str] | None) -> None:
        self._observed_type = None if elements is None else list(elements)

    def _collect_and_set_observed_type(
        self,
        sampled_func: Callable[[], list[dict]],
        stat_file_path: StatCache | None,
        preset_observed_type: list[str] | None,
        compute_or_load_out_stat: bool,
    ) -> list[str] | None:
        """Set the displayed elements and return the current sample's bias coverage."""
        from deepmd.dpmodel.stats.bias import (
            collect_observed_types,
        )

        # A composition passes its metadata to input-only children. Only the
        # model assigning the bias needs independent evidence of its coverage.
        self._observed_type = preset_observed_type
        if preset_observed_type is not None and not (
            compute_or_load_out_stat and self.preset_out_bias
        ):
            return None
        observed = (
            None if stat_file_path is None else stat_file_path.load_observed_types()
        )
        if observed is not None:
            # Cached metadata describes a previous sample. A later batch
            # supplies its own elements and original frame identities.
            if preset_observed_type is None:
                self._observed_type = observed
            return []
        preset = self.preset_out_bias if compute_or_load_out_stat else None
        observed = collect_observed_types(
            sampled_func(),
            self.type_map,
            check_preset=preset_type_check(
                self.missing_preset_types(preset), self.type_map
            ),
        )
        if stat_file_path is not None:
            stat_file_path.save_observed_types(observed)
        if preset_observed_type is None:
            self._observed_type = observed
        return observed

    def missing_preset_types(self, preset: dict | None) -> dict[str, list[int]]:
        """Return unresolved assignments in the component's element order."""
        return missing_preset_types(preset, self.bias_keys, self.contributing_types())

    def init_out_stat(self, *, uses_output_statistics: bool = True) -> None:
        """Allocate padded tables in the order declared by the fitting head."""
        self.uses_output_statistics = uses_output_statistics
        outputs = self.fitting_output_def()
        self.bias_keys = list(outputs)
        self._frame_outputs = frozenset(
            name for name, field in outputs.items() if not field.atomic
        )
        self._check_output_bias(self.preset_out_bias)
        width = max(field.size for field in outputs.values())
        shape = (len(outputs), self.get_ntypes(), width)
        set_buffer(self, "out_bias", np.zeros(shape, dtype=GLOBAL_NP_FLOAT_PRECISION))
        set_buffer(self, "out_std", np.ones(shape, dtype=GLOBAL_NP_FLOAT_PRECISION))

    def _check_output_bias(
        self, preset: dict | None, distinguish_types: bool | None = None
    ) -> None:
        """Validate both the output names and the calibration policy."""
        check_preset_out_bias(preset, self.bias_keys, distinguish_types)
        if not self.uses_output_statistics and set(self.bias_keys).intersection(
            preset or {}
        ):
            raise ValueError(
                f"Outputs {self.bias_keys} do not support preset_out_bias values."
            )

    def get_out_bias(self) -> Array:
        """Get the output bias."""
        return self.out_bias

    def set_out_bias(self, out_bias: Array) -> None:
        """Keep compatible storage live for borrowers of the calibrated bias."""
        from deepmd.dpmodel.nn.state.parameters import (
            state_tensor,
        )

        bias = state_tensor(self, out_bias, "out_bias")
        current = self.out_bias
        if (
            current.shape == bias.shape
            and current.dtype == bias.dtype
            and current.device == bias.device
        ):
            current.copy_(bias.detach())
        else:
            set_buffer(self, "out_bias", bias)

    def __setitem__(self, key: str, value: Array) -> None:
        if key not in self.calibration_buffers:
            raise KeyError(key)
        set_buffer(self, key, value)

    def __getitem__(self, key: str) -> Array:
        if key not in self.calibration_buffers:
            raise KeyError(key)
        return getattr(self, key)

    def get_type_map(self) -> list[str]:
        """Get the type map."""
        return self.type_map

    def fold_vacuum_reference(self) -> None:
        """Fold isolated reference contributions into the fitting bias if present."""

    def compression_feature_error(self) -> str | None:
        """Return the first feature requirement that compression cannot satisfy."""
        return None

    def check_compression_features(self) -> None:
        """Check the feature requirements of every term before building tables."""
        if (reason := self.compression_feature_error()) is not None:
            raise NotImplementedError(reason)

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        return False

    def supports_full_neighbors(self) -> bool:
        """Whether the model can evaluate every neighbor inside the cutoff."""
        return False

    def supports_ranked_neighbors(self) -> bool:
        """Whether the atomic model can consume selected neighbor ranks."""
        return False

    def uses_full_neighbors(self) -> bool:
        """Whether this atomic model currently selects the full neighbor graph.

        A descriptor-fitting model delegates the choice to its descriptor.
        A composition selects the shared graph only if all its children do.
        """
        return self.supports_full_neighbors() and self.mixed_types()

    def requires_full_neighbors(self) -> bool:
        """Whether evaluation requires every neighbor inside the cutoff."""
        return self.supports_full_neighbors() and not self.supports_ranked_neighbors()

    def uses_ranked_neighbors(self) -> bool:
        """Whether this atomic model currently evaluates a ranked neighbor selection."""
        return not self.uses_full_neighbors() and self.supports_ranked_neighbors()

    def check_bounded_neighbors(self) -> None:
        """Reject bounded neighbor lists before constructing or consuming one."""
        if self.requires_full_neighbors():
            raise NotImplementedError(
                "This model requires a full neighbor list on the NeighborGraph. "
                "An external neighbor_list can truncate neighbors inside the cutoff."
            )

    def fused_decomposition(self) -> "tuple[Any, Any] | None":
        """Return the additive pair ``(learned, pair_potential)`` or None.

        Either component of a supported sum may be absent.
        """
        return None

    @property
    def requires_global_count(self) -> bool:
        """Whether an intensive term consumes the physical frame size."""
        return False

    @property
    def neutral_requires_global_count(self) -> bool:
        """Whether neutral frames need the global count for normalization."""
        return False

    def has_long_range(self) -> bool:
        """Whether the atomic energy includes long-range interactions."""
        return False

    def required_topologies(self) -> tuple[str, ...]:
        """Return the names of topologies needed in addition to the neighbor graph."""
        return ()

    def topology_params(self) -> dict[str, dict[str, Any]]:
        """Return topology parameters by name, using the current interaction kernel."""
        return {}

    def _check_long_range_geometry(
        self,
        atom_exclude_types: list[int],
        pair_exclude_types: list[tuple[int, int]],
    ) -> None:
        """Check the common geometry of local and long-range energy terms."""
        if not self.uses_full_neighbors():
            raise NotImplementedError(
                "Every term of a model with a long-range module must support "
                "the full NeighborGraph."
            )
        if atom_exclude_types:
            raise NotImplementedError(
                "`atom_exclude_types` is not supported with a long-range module, "
                "which attributes each pair energy to both atoms of the pair."
            )
        periodic = has_periodic_topology(self.required_topologies())
        if periodic and pair_exclude_types:
            raise NotImplementedError(
                "`pair_exclude_types` is not supported with a long-range module "
                "that serves periodic systems. The reciprocal-space sum is global."
            )

    def build_topologies(
        self,
        coord: Any,
        n_node: Any,
        box: Any,
        *,
        atype: Any,
        node_mask: Any = None,
    ) -> dict[str, Any]:
        """Build the declared topologies of a batch for the graph lower.

        Without cells the model's pair exclusions apply to the active pairs.
        With cells the same keys hold masked pairs and reciprocal grids built
        from the current model parameters. A cell-free batch never needs the
        grid parameters, even before a fixed grid has been sized.
        """
        return build_topologies(
            self.required_topologies(),
            coord,
            n_node,
            box,
            node_mask,
            atype=atype,
            pair_excl=self.pair_excl,
            topology_params=self.topology_params() if box is not None else None,
        )

    def supports_native_spin(self) -> bool:
        """Whether this model consumes a spin vector per atom."""
        return False

    def observe_contacts(
        self, graph: Any, atype: Array, *, record: Callable | None = None
    ) -> None:
        """Record the batch's pair distances before evaluating the contact clamp."""

    def has_message_passing_across_ranks(self) -> bool:
        """Whether multi-rank inference needs a cross-rank halo exchange."""
        return False

    def supports_edge_parallel(self) -> bool:
        """Whether this model can run under MPI domain decomposition."""
        return True

    def check_graph_selection(self, graph: NeighborGraph) -> None:
        """Validate the graph neighborhood against the physical model before using edges."""
        if graph.selection is None:
            if self.uses_full_neighbors() or (
                self.requires_complete_frames() and not self.uses_ranked_neighbors()
            ):
                return
            limit = self.get_nsel()
            raise ValueError(
                f"Expected a distance-ranked graph with a mixed neighbor limit of {limit}."
            )
        if not self.supports_ranked_neighbors():
            raise ValueError("The model requires a full neighborhood.")
        limit = self.get_nsel()
        if graph.selection.limit != limit:
            raise ValueError(
                f"Expected a distance-ranked graph with a mixed neighbor limit of {limit}."
            )

    def ranked_edge_precision(self) -> str | None:
        """Endpoint precision shared by ranked consumers, if any."""
        return None

    def uses_multihop_geometry(self) -> bool:
        """Whether one site's prediction can depend on edges of another center."""
        return False

    def min_frame_size(self) -> int:
        """Minimum number of valid atoms per frame."""
        return 0

    def max_frame_size(self) -> int | None:
        """Maximum capacity of a fixed-width molecular head."""
        return None

    def supports_partial_pbc(self) -> bool:
        """Whether external images alone specify the model's boundary conditions."""
        return not self.required_topologies() and not self.requires_complete_frames()

    def requires_complete_frames(self) -> bool:
        """Whether the model consumes coordinates of complete molecules."""
        return False

    def graph_edge_dtype(self) -> str:
        """Edge-geometry dtype the graph deployment artifact accepts.

        ``"float64"`` is the model-agnostic ABI; geometrically compressed
        float32 descriptors override to ``"float32"``.
        """
        return "float64"

    def supports_graph_export(self) -> bool:
        """Whether an exportable graph-lower implementation exists.

        A compressed descriptor without its fused opaque operator cannot be
        traced through the reference tabulation kernel.
        """
        return True

    def supports_canonical_graph(self) -> bool:
        """Whether the graph lower evaluates the compact canonical graph.

        See the descriptor capability of the same name. The compact canonical
        graph carries every pair within the cutoff, so a model-level pair
        exclusion, which the graph build applies, rules it out; an atomic
        model without the capability serves no compact canonical graph.
        """
        return False

    def get_default_fparam(self) -> list[float] | None:
        """Get the default frame parameters."""
        return None

    def has_chg_spin_ebd(self) -> bool:
        """Check if the model has charge spin embedding."""
        return False

    def get_dim_chg_spin(self) -> int:
        """Get the dimension of charge_spin input."""
        return 0

    def get_default_chg_spin(self) -> list[float] | None:
        """Get the default charge_spin values."""
        return None

    def calibration_uses_charge_spin(self) -> bool:
        """Whether input calibration reads the frame charge/spin condition."""
        return False

    def folded_charge_states(self) -> tuple[tuple[float, ...] | None, ...]:
        """Return distinct electronic states baked into compressed tables."""
        return folded_charge_state(self)

    def reinit_atom_exclude(
        self,
        exclude_types: list[int] | None = None,
    ) -> None:
        """Check the candidate before replacing any atomic or fitting masks."""
        if self.has_long_range():
            self._check_long_range_geometry(
                exclude_types or [], self.pair_exclude_types
            )
        self._set_atom_exclude(exclude_types)

    def _set_atom_exclude(self, exclude_types: list[int] | None) -> None:
        if not exclude_types:
            self.atom_excl = None
        elif getattr(self, "atom_excl", None) is None:
            self.atom_excl = AtomExclusions(
                self.get_ntypes(), exclude_types, like=getattr(self, "out_bias", None)
            )
        else:
            self.atom_excl.reinit(self.get_ntypes(), exclude_types)

    def reinit_pair_exclude(
        self,
        exclude_types: list[tuple[int, int]] | None = None,
    ) -> None:
        """Validate the candidate against every consumer of the pair list."""
        if self.has_long_range():
            self._check_long_range_geometry(
                self.atom_exclude_types, exclude_types or []
            )
        self._set_pair_exclude(exclude_types)

    def _set_pair_exclude(self, exclude_types: list[tuple[int, int]] | None) -> None:
        if not exclude_types:
            self.pair_excl = None
        elif getattr(self, "pair_excl", None) is None:
            self.pair_excl = PairExclusions(
                self.get_ntypes(), exclude_types, like=getattr(self, "out_bias", None)
            )
        else:
            self.pair_excl.reinit(self.get_ntypes(), exclude_types)

    def atomic_output_def(self) -> FittingOutputDef:
        """Attach the validity mask on the same axis as the fitted outputs."""
        outputs = self.fitting_output_def()
        return FittingOutputDef([*outputs.values(), do_mask(outputs)["mask"]])

    def validate_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Check the target element set before a composition modifies any child."""
        source_rows_for_target_types(self.type_map, type_map)

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Reorder exclusions and output statistics by element.

        A shared calibration applies to every element. For element-specific
        statistics, unseen rows inherit the target calibration when supplied
        and otherwise start with zero bias and unit standard deviation.
        """
        remap_index = source_rows_for_target_types(self.type_map, type_map)
        self.type_map = list(type_map)
        if self._observed_type is not None:
            self._observed_type = [x for x in self._observed_type if x in type_map]
        # Each component remaps its own exclusions from its original type order.
        BaseAtomicModel._set_atom_exclude(
            self, map_atom_exclude_types(self.atom_exclude_types, remap_index)
        )
        self._set_pair_exclude(
            map_pair_exclude_types(self.pair_exclude_types, remap_index)
        )
        self.preset_out_bias = remap_preset_out_bias(self.preset_out_bias, remap_index)
        target = model_with_new_type_stat
        if target is not None and target.get_type_map() != type_map:
            target = None
        bias, std = self.remapped_output_stats(remap_index, target)
        set_buffer(self, "out_bias", bias)
        set_buffer(self, "out_std", std)

    def remapped_output_stats(
        self, remap_index: list[int], target: Any | None
    ) -> tuple[Array, Array]:
        """Gather output moments, filling unseen rows from the aligned target."""
        bias, std = self.out_bias, self.out_std
        if not self.get_compute_stats_distinguish_types():
            remap_index = [0] * len(remap_index)
        elif any(index < 0 for index in remap_index):
            xp = array_api_compat.array_namespace(bias)
            shape = (bias.shape[0], len(remap_index), *bias.shape[2:])
            device = array_api_compat.device(bias)
            if (
                target is not None
                and target.bias_keys == self.bias_keys
                and target.out_bias.shape == shape
            ):
                extend_bias = xp.asarray(
                    target.out_bias, dtype=bias.dtype, device=device
                )
                extend_std = xp.asarray(target.out_std, dtype=std.dtype, device=device)
            else:
                extend_bias = xp.zeros(shape, dtype=bias.dtype, device=device)
                extend_std = xp.ones(shape, dtype=std.dtype, device=device)
            bias = xp.concat([bias, extend_bias], axis=1)
            std = xp.concat([std, extend_std], axis=1)
        return bias[:, remap_index, :], std[:, remap_index, :]

    def forward_common_atomic(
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
        """Evaluate site predictions on a preselected neighbor list.

        Parameters
        ----------
        extended_coord
            extended coordinates, shape: nf x (nall x 3)
        extended_atype
            Extended atom types with shape (nf, nall). Negative types are
            padded sites.
        nlist
            Neighbor list with shape (nf, nloc, nsel). The neighbor builder
            marks model-level excluded pairs and unused slots with -1.
        mapping
            extended to local index mapping, shape: nf x nall
        fparam
            frame parameters, shape: nf x dim_fparam
        aparam
            atomic parameter, shape: nf x nloc x dim_aparam
        comm_dict
            MPI communication metadata for parallel inference. ``None`` for
            non-parallel inference (default).
        charge_spin
            Frame-level charge and spin conditions.

        Returns
        -------
        ret_dict
            Atomic predictions and a validity mask with shape (nf, nloc).

        """
        xp = array_api_compat.array_namespace(extended_coord, extended_atype, nlist)
        _, nloc, _ = nlist.shape
        self._assert_nlist_pair_excluded(nlist, extended_atype)

        ext_atom_mask = self.make_atom_mask(extended_atype)
        safe_atype = xp.where(ext_atom_mask, extended_atype, 0)
        atype = xp_take_first_n(safe_atype, 1, nloc)
        atom_mask = xp_take_first_n(ext_atom_mask, 1, nloc)
        # Complete frames retain negative types until tokenization. A real
        # atom can have no neighbors after pair exclusions.
        ret_dict = self.forward_atomic(
            extended_coord,
            extended_atype if self.requires_complete_frames() else safe_atype,
            nlist,
            mapping=mapping,
            fparam=fparam,
            aparam=aparam,
            comm_dict=comm_dict,
            charge_spin=charge_spin,
        )
        return self._finalize_atomic_ret(
            ret_dict, self._exclude_atoms(atom_mask, atype), atype
        )

    def _exclude_atoms(self, mask: Array, safe_atype: Array) -> Array:
        """Count only non-excluded sites among the real, owned atoms."""
        if self.atom_excl is None:
            return mask
        xp = array_api_compat.array_namespace(mask)
        keep = self.atom_excl(safe_atype)
        return xp.logical_and(mask, xp.astype(keep, xp.bool, copy=False))

    def _prepare_graph_nodes(
        self,
        n_node: Array,
        n_local: Array | None,
        atype: Array,
        reference: Array,
    ) -> tuple[Array, Array, Array]:
        """Return safe type indices, real sites and contributing sites.

        Rows beyond the frame blocks are padding regardless of their stored
        type. Halo and excluded atoms retain their features but do not
        contribute to local outputs or charge constraints.
        """
        xp = array_api_compat.array_namespace(reference)
        atype = xp_type_indices(
            xp.asarray(atype, device=array_api_compat.device(reference))
        )
        real = node_validity_mask(n_node, atype.shape[0]) & self.make_atom_mask(atype)
        safe = xp.where(real, atype, 0)
        owned = real
        if n_local is not None:
            owned = real & node_ownership_mask(n_node, n_local, atype.shape[0])
        return safe, real, self._exclude_atoms(owned, safe)

    def _bind_frame_counts(self, graph: NeighborGraph, real: Array) -> NeighborGraph:
        """Resolve intensive counts from the real sites of the outer graph.

        A positive global count takes precedence. Otherwise the denominator
        counts nonnegative types on the owned interval, excluding padding
        and halos. A frame with no owned atoms contributes zero. Output
        exclusions do not change the population of the physical frame.
        """
        if not self.requires_global_count:
            return graph
        xp = array_api_compat.array_namespace(real)
        count = count_frame_nodes(graph.n_node, real, graph.n_local)
        if graph.n_global is not None:
            count = xp.where(graph.n_global > 0, graph.n_global, count)
        return dataclasses.replace(graph, n_global=count)

    def _prepare_graph_inputs(
        self,
        graph: NeighborGraph,
        atype: Array,
        node_mask: Array | None = None,
    ) -> tuple[NeighborGraph, Array, Array, Array]:
        """Apply graph masks shared by the standard, fused and embedding forwards.

        ``node_mask`` is the flat mask of the nodes an enclosing model counts;
        it is combined with the output mask of this model, and ``None``
        imposes nothing further.
        """
        atype_clamped, real, output_mask = self._prepare_graph_nodes(
            graph.n_node,
            graph.n_local,
            atype,
            graph.edge_vec,
        )
        if node_mask is None:
            graph = self._bind_frame_counts(graph, real)
        else:
            output_mask = output_mask & node_mask
        self._assert_graph_pair_excluded(graph, atype_clamped)
        return graph, atype_clamped, real, output_mask

    def bind_functions(self, choose: Callable) -> Callable:
        """Return the site calculation with eligible operations selected."""
        return self

    def forward_common_atomic_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        comm_dict: dict | None = None,
        topologies: dict[str, Any] | None = None,
        node_mask: Array | None = None,
        *,
        feature_outputs: FeatureOutputs | None = None,
        mat_draws: tuple[Array | None, ...] | None = None,
        evaluate: Callable | None = None,
    ) -> dict:
        """Predict calibrated atomic outputs on the flat node axis.

        The graph builder records model-level pair exclusions in
        ``graph.edge_mask``. Each descriptor applies its own exclusions.
        N counts all graph nodes, including halo nodes when present. Only real,
        owned, non-excluded nodes contribute to the physical outputs.

        Parameters
        ----------
        graph
            Neighbor graph of the batch.
        atype
            Node types with shape (N,). Negative types denote padding.
        fparam
            Frame parameters with shape (nf, ndf).
        aparam
            Atomic parameters with shape (N, nda).
        charge_spin
            Charge and spin multiplicity per frame.
        spin
            Spin vectors with shape (N, 3).
        comm_dict
            Communication metadata for parallel inference.
        topologies
            Additional topologies indexed by :meth:`required_topologies`.
        node_mask
            Optional mask of nodes counted by an enclosing model.
        feature_outputs
            Read the requested features on real rows and retain the actual
            contributing rows of their frame sum.
        mat_draws
            Merge-aware training draws in learned-term order. Each expert
            term receives one value per physical frame. Other terms use None.
        evaluate
            Bound site equation with its component functions selected.

        Returns
        -------
        dict
            Calibrated atomic outputs and their validity mask on the node axis.
        """
        graph, atype_clamped, real, output_mask = self._prepare_graph_inputs(
            graph, atype, node_mask
        )
        if spin is not None and node_mask is None:
            spin = mask_graph_spin(spin, real)
        if evaluate is None:
            evaluate = self.forward_atomic_graph
        ret_dict = evaluate(
            graph,
            atype_clamped,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
            comm_dict=comm_dict,
            topologies=topologies,
            node_mask=output_mask,
            **({"mat_draws": mat_draws} if mat_draws else {}),
            **(
                {"feature_outputs": feature_outputs}
                if feature_outputs is not None
                else {}
            ),
        )
        if feature_outputs is not None:
            self._mask_embeddings(feature_outputs.values, real)
            if feature_outputs.only:
                return feature_outputs.values
        return self._finalize_atomic_ret(ret_dict, output_mask, atype_clamped)

    def forward_common_embedding_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        node_mask: Array | None = None,
        *,
        output: str = "all",
    ) -> dict[str, Array]:
        """Return embeddings on the graph of :meth:`forward_common_atomic_graph`.

        Choose ``descriptor`` for node features with shape (N, d) or
        ``atomic_feature`` for the last hidden fitting activation with shape
        (N, h). Where supported, ``all`` returns both fields and
        ``structural_feature``, the per-frame sum of atomic features over
        counted nodes with shape (nf, h).

        Virtual atoms have zero node features. Excluded atoms retain their
        features but do not contribute to the frame sum.
        """
        names = (
            ("descriptor", "atomic_feature", "structural_feature")
            if output == "all"
            else (output,)
        )
        return self.forward_common_atomic_graph(
            graph,
            atype,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            node_mask=node_mask,
            feature_outputs=FeatureOutputs(names, only=True),
        )

    @staticmethod
    def _mask_embeddings(ret: dict[str, Array], real: Array) -> dict[str, Array]:
        """Zero padded sites while retaining the features of excluded atoms."""
        xp = array_api_compat.array_namespace(real)
        for key in ("descriptor", "atomic_feature"):
            if key in ret:
                ret[key] = xp.where(real[..., None], ret[key], xp.zeros_like(ret[key]))
        return ret

    def get_embedding_spec(self, xp: Any, edge_dtype: Any) -> tuple[int, Any]:
        """Return the width and output dtype of the graph's node descriptors."""
        raise NotImplementedError(
            f"{type(self).__name__} provides no descriptor embeddings."
        )

    def _assert_nlist_pair_excluded(self, nlist: Array, extended_atype: Array) -> None:
        """Verify pair exclusions on NumPy neighbor lists outside traced programs."""
        if self.pair_excl is None or not array_api_compat.is_numpy_array(nlist):
            return
        keep = self.pair_excl(nlist, extended_atype)
        excluded = np.count_nonzero((nlist != -1) & (keep == 0))
        if excluded:
            raise AssertionError(
                f"Found {excluded} excluded entries in the neighbor list. "
                "Apply pair_exclude_types when building the list."
            )

    def _assert_graph_pair_excluded(self, graph: NeighborGraph, atype: Array) -> None:
        """Verify that no active edge of a NumPy graph has an excluded type pair."""
        if self.pair_excl is None or not array_api_compat.is_numpy_array(
            graph.edge_mask
        ):
            return
        keep = self.pair_excl.edge_keep_mask(graph.edge_index, atype)
        excluded = np.count_nonzero(graph.edge_mask.astype(bool) & (keep == 0))
        if excluded:
            raise AssertionError(
                f"Found {excluded} active excluded edges. "
                "Apply pair_exclude_types when building the graph."
            )

    def _finalize_atomic_ret(
        self, ret_dict: dict, atom_mask: Array, atype: Array
    ) -> dict:
        """Calibrate outputs and zero every inactive row.

        Parameters
        ----------
        ret_dict
            the raw per-atom result dict from ``forward_atomic``/``forward_atomic_graph``
        atom_mask
            Mask of real, owned and non-excluded nodes with shape (N,) or
            (nf, nloc).
        atype
            Valid type indices on the same axes, including padded nodes.

        Returns
        -------
        result_dict
            ``ret_dict`` with out-stat applied, virtual and excluded atoms zeroed,
            and the integer ``mask`` key set.

        """
        xp = array_api_compat.array_namespace(atype)
        ret_dict = self.apply_out_stat(ret_dict, atype)
        lead = atom_mask.shape
        for kk in ret_dict.keys():
            if kk in self._frame_outputs:
                continue
            out = ret_dict[kk]
            # An explicit width keeps the reshape defined on empty domains.
            trail = math.prod(out.shape[len(lead) :])
            flat = xp.reshape(out, (*lead, trail))
            flat = xp.where(atom_mask[..., None], flat, xp.zeros_like(flat))
            ret_dict[kk] = xp.reshape(flat, out.shape)
        ret_dict["mask"] = xp.astype(atom_mask, xp.int32)
        return ret_dict

    forward = forward_common_atomic_graph

    def get_intensive(self) -> bool:
        """Whether the fitting property is intensive."""
        return False

    def get_compute_stats_distinguish_types(self) -> bool:
        """Whether output statistics are computed separately for each atom type."""
        return True

    def compute_fitting_input_stats(
        self, sampled_func: Callable[[], list[dict]] | list[dict]
    ) -> None:
        """Calibrate learned input features. Fixed pair potentials have none."""

    def compute_or_load_stat(
        self,
        sampled_func: Callable[[], list[dict]] | list[dict],
        stat_file_path: StatCache | None = None,
        compute_or_load_out_stat: bool = True,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """Use one sample and type order for input and output statistics.

        A composition calibrates the combined output. Each component computes
        its own input statistics under its own type map and pair exclusions.
        """
        sampler = self.prepare_stat_sampler(sampled_func)
        path = (
            None if stat_file_path is None else stat_file_path / " ".join(self.type_map)
        )
        observed = self._collect_and_set_observed_type(
            sampler, path, preset_observed_type, compute_or_load_out_stat
        )
        self._compute_input_stats(sampler, root=stat_file_path, path=path)
        if compute_or_load_out_stat:
            self.compute_or_load_out_stat(sampler, path, data_types=observed)

    def _compute_input_stats(
        self, sampler: StatSampler, *, root: StatCache | None, path: StatCache | None
    ) -> None:
        """Calibrate model inputs. Fixed pair tables have no input statistics."""

    def compute_or_load_out_stat(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        stat_file_path: StatCache | None = None,
        *,
        data_types: list[str] | None = None,
    ) -> None:
        """Fit or load output statistics as in :meth:`change_out_bias`.

        The sample contains a dictionary per system. An optional sampler
        defers reading until required. ``data_types`` supplies the observed
        elements for validating assigned presets.
        """
        self.change_out_bias(
            merged,
            stat_file_path=stat_file_path,
            bias_adjust_mode="set-by-statistic",
            observed_type=data_types,
        )

    def prepare_stat_sampler(
        self,
        sampled_func: Callable[[], list[dict]] | list[dict],
        target: "BaseAtomicModel | None" = None,
    ) -> StatSampler:
        """Prepare cached samples for this model or a component of a composition.

        Each level adds its exclusions and default frame parameters in its
        own type order. Child transformations leave sibling samples intact.
        """
        if target is not None and target is not self:
            raise ValueError("The requested component is not part of this model.")

        def prepare(sample: dict) -> dict:
            # Child samplers inherit the composition's exclusions. Keep the
            # shared rows unchanged so siblings can use independent masks.
            row = sample.copy()
            if self.pair_excl is not None:
                row["pair_exclude_types"] = [
                    *sample.get("pair_exclude_types", ()),
                    *self.pair_excl.get_exclude_types(),
                ]
            if self.atom_excl is not None:
                row["atom_exclude_types"] = [
                    *sample.get("atom_exclude_types", ()),
                    *self.atom_excl.get_exclude_types(),
                ]
            if self.has_default_fparam() and not row.get("find_fparam", True):
                default = self.get_default_fparam()
                if default is not None:
                    frames = row["atype"] if "atype" in row else row["fparam"]
                    xp = array_api_compat.array_namespace(frames)
                    values = xp.asarray(
                        default,
                        dtype=xp.float64,
                        device=array_api_compat.device(frames),
                    )
                    row["fparam"] = xp.broadcast_to(
                        values, (frames.shape[0], len(default))
                    )
                    row["find_fparam"] = np.bool_(True)
            return row

        return map_stat_sampler(sampled_func, prepare)

    def change_out_bias(
        self,
        sample_merged: Callable[[], list[dict]] | list[dict],
        stat_file_path: StatCache | None = None,
        bias_adjust_mode: str = "change-by-statistic",
        observed_type: list[str] | None = None,
        preset_out_bias: dict | None = None,
        *,
        atomic_forward: Callable[..., dict[str, Array]] | None = None,
        batch_forward: Callable[[Callable], Callable] | None = None,
    ) -> None:
        """Fit output biases from labels or residuals, retaining assigned presets.

        Parameters
        ----------
        sample_merged
            One sample dictionary per system, or a function returning that
            list. :meth:`prepare_stat_sampler` caches the first sample.
        bias_adjust_mode
            ``set-by-statistic`` fits labels. ``change-by-statistic`` fits
            prediction residuals and adds the resulting shifts to the stored
            bias. For models whose output calibration scales predictions by
            ``out_std``, constant targets receive a unit scale on initial
            calibration. Residual fitting preserves the learned scale.
            An assigned output
            must specify all observed elements and skips regression and
            caching. Unassigned elements of that output start at zero in the
            first mode and retain their values in the second. Its stored
            standard deviation is unchanged.
        preset_out_bias : dict, optional
            An explicit downstream preset. Assigned outputs use this bias and
            skip fitting; other outputs fit residuals against the stored bias.
            The model preset is used when omitted, preserving training and
            fine-tuning behavior. Pass an empty dict to fit from the data
            without reapplying the model's stored preset.
            Before residual fitting, non-finite stored cells covered by the
            checkpoint preset are recovered; finite adjusted cells are retained.
        stat_file_path : Optional[StatCache]
            The path to the stat file.
        observed_type : list[str], optional
            The elements that occur in the data; derived from the sample when
            not given.
        atomic_forward
            The enclosing model's predictor on the label axis. A standalone
            atomic model uses its own neighborhood by default.
        batch_forward
            Optional execution policy for bounded residual predictions.
        """
        from deepmd.dpmodel.stats.bias import (
            collect_observed_types,
            compute_output_stats,
        )
        from deepmd.dpmodel.stats.output import (
            output_scale,
        )

        if bias_adjust_mode not in ("change-by-statistic", "set-by-statistic"):
            raise RuntimeError(
                "Expected bias_adjust_mode 'set-by-statistic' or "
                f"'change-by-statistic', got {bias_adjust_mode!r}."
            )
        change = bias_adjust_mode == "change-by-statistic"
        preset = (
            canonical_bias(preset_out_bias, self.type_map)
            if preset_out_bias is not None
            else self.preset_out_bias
        )
        distinguish_types = self.get_compute_stats_distinguish_types()
        self._check_output_bias(preset, distinguish_types)
        if not self.uses_output_statistics:
            return
        sampled = sample_merged
        outputs = self.fitting_output_def()
        sizes = [outputs[key].size for key in self.bias_keys]
        # A per-call override must not propagate a corrupt checkpoint baseline.
        if change and preset_out_bias is not None and self.preset_out_bias:
            recovered = recover_nonfinite_preset_bias(
                self.preset_out_bias,
                self.type_map,
                to_numpy_array(self.out_bias),
                self.bias_keys,
                sizes,
            )
            self._store_out_stat(recovered)
        # === Step 1. Outputs fixed by the preset ===
        fitted_keys = self.bias_keys
        if preset:
            if observed_type is None:
                # Preserve label declarations when fitting the remaining outputs.
                if callable(sampled) and not isinstance(sampled, StatSampler):
                    sampled = StatSampler(sampled)
                rows = sampled() if callable(sampled) else sampled
                observed_type = collect_observed_types(
                    rows,
                    self.type_map,
                    check_preset=preset_type_check(
                        self.missing_preset_types(preset), self.type_map
                    ),
                )
            rows = preset_out_bias_rows(
                preset,
                self.type_map,
                observed_type,
                to_numpy_array(self.out_bias),
                self.bias_keys,
                sizes,
                keep_unassigned=change,
                contributing_types=self.contributing_types(),
            )
            self._store_out_stat(rows)
            fitted_keys = [kk for kk in self.bias_keys if kk not in rows]
        if not fitted_keys:
            return
        # === Step 2. Outputs fitted from the data ===
        # The fitted statistics are absolute biases in 'set-by-statistic' mode and
        # shifts of the stored bias in 'change-by-statistic' mode.
        forward = (
            self._get_forward_wrapper_func(atomic_forward=atomic_forward)
            if change
            else None
        )
        if forward is not None and batch_forward is not None:
            forward = batch_forward(forward)
        if change and self.has_chg_spin_ebd():
            sampled = require_calibration_charge_spin(self, sampled)
        out_bias, out_std = compute_output_stats(
            sampled,
            self.get_ntypes(),
            keys=fitted_keys,
            stat_file_path=stat_file_path,
            model_forward=forward,
            rcond=self.rcond,
            stats_distinguish_types=distinguish_types,
            intensive=self.get_intensive(),
            atom_exclude_types=self.atom_exclude_types,
        )
        scales = out_std
        if self.uses_output_scale:
            scales = (
                None
                if change
                else {key: output_scale(std) for key, std in out_std.items()}
            )
        self._store_out_stat(out_bias, scales, add=change)

    def _store_out_stat(
        self,
        out_bias: dict[str, np.ndarray],
        out_std: dict[str, np.ndarray] | None = None,
        add: bool = False,
    ) -> None:
        """Store the output bias, and the output std when given, into the model."""
        ntypes = self.get_ntypes()
        outputs = self.fitting_output_def()
        bias = np.array(to_numpy_array(self.out_bias))
        std = np.array(to_numpy_array(self.out_std)) if out_std is not None else None
        for key, values in out_bias.items():
            index = self.bias_keys.index(key)
            size = outputs[key].size
            row = bias[index, :, :size]
            if add:
                row += values.reshape(ntypes, size)
            else:
                row[...] = values.reshape(ntypes, size)
            if std is not None and out_std is not None:
                std[index, :, :size] = out_std[key].reshape(ntypes, size)
        self.set_out_bias(bias)
        if std is not None:
            set_buffer(self, "out_std", std)

    def _predict_for_bias(
        self,
        coord: Array,
        atype: Array,
        box: Array | None,
        fparam: Array | None,
        aparam: Array | None,
        charge_spin: Array | None,
        spin: Array | None,
        *,
        bounded_neighbors: bool | None = None,
    ) -> dict[str, Array]:
        """Predict on the atomic graph at the precision of the bias sample."""
        # The enclosing model owns both the selection limit and the ordering
        # after exclusions. Direct atomic calls retain holes in the given rows.
        full_graph = (
            self.uses_full_neighbors()
            if bounded_neighbors is None
            else not bounded_neighbors
        )
        if spin is not None and not full_graph:
            raise NotImplementedError(
                "Native-spin output-bias calibration requires a "
                "NeighborGraph with the full neighborhood."
            )
        nframes, nloc = atype.shape
        graph, types, index = build_batch_graph(
            self,
            coord,
            atype,
            box,
            bounded_neighbors=not full_graph,
            preserve_holes=True if bounded_neighbors is None else None,
        )
        atom_params, moments, topologies = prepare_graph_fields(
            self, graph, types, index, coord, box, aparam, spin
        )
        result = self(
            graph,
            types,
            fparam=fparam,
            aparam=atom_params,
            charge_spin=charge_spin,
            spin=moments,
            topologies=topologies,
        )
        return restore_model_output(
            result, self.atomic_output_def(), index, nframes, nloc
        )

    def _get_forward_wrapper_func(
        self, *, atomic_forward: Callable[..., dict[str, Array]] | None = None
    ) -> Callable[..., dict[str, np.ndarray]]:
        """Evaluate bias samples on the model device and return NumPy arrays."""
        if atomic_forward is None:
            atomic_forward = self._predict_for_bias

        def model_forward(
            coord: np.ndarray,
            atype: np.ndarray,
            box: np.ndarray | None,
            fparam: np.ndarray | None = None,
            aparam: np.ndarray | None = None,
            charge_spin: np.ndarray | None = None,
            spin: np.ndarray | None = None,
        ) -> dict[str, np.ndarray]:
            xp = array_api_compat.array_namespace(self.out_bias)
            device = array_api_compat.device(self.out_bias)

            def as_array(value: np.ndarray | None) -> Array | None:
                return (
                    None
                    if value is None
                    else xp_asarray_nodetach(xp, value, device=device)
                )

            result = atomic_forward(
                xp_asarray_nodetach(xp, coord, device=device),
                xp_asarray_nodetach(xp, atype, device=device),
                box=None if box is None or np.allclose(box, 0.0) else as_array(box),
                fparam=as_array(fparam),
                aparam=as_array(aparam),
                charge_spin=as_array(charge_spin),
                spin=as_array(spin),
            )
            return {key: to_numpy_array(value) for key, value in result.items()}

        return model_forward

    def serialize(self) -> dict:
        return {
            "type_map": list(self.type_map),
            "atom_exclude_types": self.atom_exclude_types,
            "pair_exclude_types": self.get_pair_exclude_types(),
            "rcond": self.rcond,
            "preset_out_bias": copy.deepcopy(self.preset_out_bias),
            "@variables": {
                "out_bias": to_numpy_array(self.out_bias),
                "out_std": to_numpy_array(self.out_std),
            },
        }

    @classmethod
    def deserialize(cls, data: dict) -> "BaseAtomicModel":
        """Restore a portable record or bind the statistics of a concrete model."""
        if cls is cls._registry_owner:
            target = cls.get_class_by_type(data["type"])
            if data["type"] == "standard":
                fitting = BaseFitting.deserialize(data["fitting"])
                target = cls._plugins.get(fitting.output_kind) or target
                data = {**data, "fitting": fitting}
            return target.deserialize(data)
        # A shallow copy preserves the identity of the restored components.
        data = data.copy()
        variables = data.pop("@variables", {})
        obj = cls(**data)
        if obj.uses_output_statistics and obj.output_calibration is not None:
            required = (
                obj.calibration_buffers if obj.uses_output_scale else ("out_bias",)
            )
            for name in required:
                if name not in variables:
                    raise ValueError(
                        f"Missing {name} with shape {obj[name].shape} in the atomic model record."
                    )
        for name, value in variables.items():
            expected = obj[name].shape
            if np.shape(value) != expected:
                raise ValueError(
                    f"Expected {name} with shape {expected}, got {np.shape(value)}."
                )
            obj[name] = value
        return obj

    @property
    def output_calibration(
        self,
    ) -> Callable[[Array, Array, Array, Array], Array] | None:
        """Return the transformation from raw predictions to physical units."""
        return add_type_bias

    def apply_out_stat(
        self,
        ret: dict[str, Array],
        atype: Array,
    ) -> dict[str, Array]:
        """Calibrate rectangular or flat predictions before applying the node mask."""
        calibrate = self.output_calibration
        if not self.uses_output_statistics or calibrate is None:
            return ret
        outputs = self.fitting_output_def()
        ntypes = self.get_ntypes()
        for index, key in enumerate(self.bias_keys):
            field = outputs[key]
            shape = (ntypes, *field.shape)
            bias = self.out_bias[index, :, : field.size].reshape(shape)
            std = self.out_std[index, :, : field.size].reshape(shape)
            ret[key] = calibrate(ret[key], atype, bias, std)
        return ret
