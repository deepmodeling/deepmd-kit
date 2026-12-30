# SPDX-License-Identifier: LGPL-3.0-or-later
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

from deepmd.config.model import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.config.output_bias import (
    check_preset_out_bias,
    normalize_preset_out_bias,
    preset_assigns,
    preset_out_bias_rows,
    recover_nonfinite_preset_bias,
    remap_preset_out_bias,
)
from deepmd.config.type_map import (
    get_index_between_two_maps,
    map_atom_exclude_types,
    map_pair_exclude_types,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_take_first_n,
)
from deepmd.dpmodel.atomic_model.geometry import (
    build_batch_graph,
    prepare_graph_fields,
    restore_model_output,
)
from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.common import (
    NativeOP,
    to_numpy_array,
)
from deepmd.dpmodel.neighbor.exclusions import (
    AtomExcludeMask,
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_topologies,
    has_periodic_topology,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    do_mask,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.plugin import (
    PluginRegistry,
    PluginVariant,
    check_graph_implementation,
)


class BaseAtomicModel(NativeOP, PluginVariant, PluginRegistry, registry="atomic model"):
    """Base interface mapping local atomic environments to per-atom outputs.

    The local environment includes the selected neighbor indices and the
    corresponding coordinates and atom types, together with optional frame,
    atomic, or descriptor-specific conditioning inputs.  Concrete subclasses
    may learn a descriptor-plus-fitting map, interpolate a fixed pair table, or
    combine outputs from existing atomic models.
    """

    uses_neighbor_slots = False
    _atom_exclude_mask_cls = AtomExcludeMask
    _pair_exclude_mask_cls = PairExcludeMask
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
        atom_exclude_types: list[int] = [],
        pair_exclude_types: list[tuple[int, int]] = [],
        rcond: float | None = None,
        preset_out_bias: dict | None = None,
        data_stat_protect: float = DEFAULT_STAT_PROTECT,
    ) -> None:
        super().__init__()
        self.type_map = type_map
        self.reinit_atom_exclude(atom_exclude_types)
        self.reinit_pair_exclude(pair_exclude_types)
        self.rcond = rcond
        self.preset_out_bias = normalize_preset_out_bias(preset_out_bias, type_map)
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

    def get_pair_exclude_types(self) -> list[tuple[int, int]]:
        """Return the excluded atom-type pairs."""
        return self.pair_exclude_types

    @abstractmethod
    def get_dim_fparam(self) -> int:
        """Return the dimension of the frame parameters."""

    @abstractmethod
    def get_dim_aparam(self) -> int:
        """Return the dimension of the atomic parameters."""

    @abstractmethod
    def get_sel_type(self) -> list[int]:
        """Return the contributing atom types, or an empty list for all types."""

    @abstractmethod
    def is_aparam_nall(self) -> bool:
        """Whether atomic parameters include halo sites."""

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

    @abstractmethod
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
        """Compute raw outputs from preselected neighbor rows."""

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

    def _collect_and_set_observed_type(
        self,
        sampled_func: Callable[[], list[dict]],
        stat_file_path: DPPath | None,
        preset_observed_type: list[str] | None,
        compute_or_load_out_stat: bool,
    ) -> list[str] | None:
        """Set the displayed elements and return the current sample's bias coverage."""
        from deepmd.data.stat_file import (
            load_observed_types,
            save_observed_types,
        )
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
        observed = load_observed_types(stat_file_path)
        if observed is None:
            observed = collect_observed_types(sampled_func(), self.type_map)
            save_observed_types(stat_file_path, observed)
        if preset_observed_type is None:
            self._observed_type = observed
        return observed

    def init_out_stat(self, *, uses_output_statistics: bool = True) -> None:
        """Allocate the output tables and declare whether they calibrate predictions."""
        ntypes = self.get_ntypes()
        self.uses_output_statistics = uses_output_statistics
        self.bias_keys: list[str] = list(self.fitting_output_def().keys())
        self._check_output_bias(self.preset_out_bias)
        self.max_out_size = max(
            [self.atomic_output_def()[kk].size for kk in self.bias_keys]
        )
        self.n_out = len(self.bias_keys)
        out_bias_data = np.zeros(
            [self.n_out, ntypes, self.max_out_size], dtype=GLOBAL_NP_FLOAT_PRECISION
        )
        out_std_data = np.ones(
            [self.n_out, ntypes, self.max_out_size], dtype=GLOBAL_NP_FLOAT_PRECISION
        )
        set_buffer(self, "out_bias", out_bias_data)
        set_buffer(self, "out_std", out_std_data)

    def _check_output_bias(
        self, preset: dict | None, distinguish_types: bool | None = None
    ) -> None:
        """Validate both the output names and the calibration policy."""
        check_preset_out_bias(preset, self.bias_keys, distinguish_types)
        if not self.uses_output_statistics and any(
            preset_assigns(preset, key) for key in self.bias_keys
        ):
            raise ValueError(
                f"Outputs {self.bias_keys} do not support preset_out_bias values."
            )

    def get_out_bias(self) -> Array:
        """Get the output bias."""
        return self.out_bias

    def set_out_bias(self, out_bias: Array) -> None:
        """Set the output bias."""
        set_buffer(self, "out_bias", out_bias)

    def __setitem__(self, key: str, value: Array) -> None:
        if key not in ("out_bias", "out_std"):
            raise KeyError(key)
        set_buffer(self, key, value)

    def __getitem__(self, key: str) -> Array:
        if key in ["out_bias"]:
            return self.out_bias
        elif key in ["out_std"]:
            return self.out_std
        else:
            raise KeyError(key)

    def get_type_map(self) -> list[str]:
        """Get the type map."""
        return self.type_map

    def fold_vacuum_reference(self) -> None:
        """Fold the vacuum reference into the fitting bias; nothing to fold without a fitting network."""
        return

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

    def requires_full_neighbor_list(self) -> bool:
        """Whether evaluation requires every neighbor inside the cutoff."""
        return False

    def check_bounded_neighbors(self) -> None:
        """Reject bounded neighbor lists before constructing or consuming one."""
        if self.requires_full_neighbor_list():
            raise NotImplementedError(
                "This model requires a full neighbor list on the NeighborGraph. "
                "An external neighbor_list can truncate neighbors inside the cutoff."
            )

    def uses_graph_lower(self) -> bool:
        """Whether this atomic model selects the full neighbor graph.

        A descriptor-fitting model delegates the choice to its descriptor.
        A composition selects the shared graph only if all its children do.
        """
        return False

    def supports_graph_lower(self) -> bool:
        """Whether the model can use a full graph before neighbor selection."""
        return self.uses_graph_lower()

    def fused_decomposition(self) -> "tuple[Any, Any] | None":
        """Returns the parts a fused energy-force pipeline evaluates, if any.

        Such a pipeline computes one descriptor-fitting atomic model and,
        inside the same edge scan, one analytical pair potential. A model that
        is exactly their plain sum answers with ``(learned, pair_potential)``,
        either entry ``None`` when absent; every other model answers ``None``
        (the concrete default) and keeps the autograd lower.

        Generic capability in the sense of :meth:`uses_graph_lower`: the model
        layer asks instead of reaching into the atomic model for a descriptor,
        so the answer stays correct for compositions.

        Returns
        -------
        tuple[Any, Any] or None
            The learned descriptor-fitting atomic model and the analytical
            pair potential, either ``None`` when absent, or ``None`` for a
            model that is not such a sum.
        """
        return None

    @property
    def requires_global_count(self) -> bool:
        """Whether an intensive term consumes the physical frame size."""
        return False

    def has_long_range(self) -> bool:
        """Whether the atomic energy carries a long-range module beside a fitting.

        Generic capability (concrete default ``False``): a model wrapping the
        atomic model asks it whether the energy holds a long-range interaction,
        e.g. before combining it with a scheme defined for a learned local
        energy alone.
        """
        return False

    def required_topologies(self) -> tuple[str, ...]:
        """Names of the topologies the graph forward reads beside the neighbor graph.

        Generic capability (concrete default: none) in the sense of
        :meth:`uses_graph_lower`: a long-range module, whose interaction has no
        cutoff, declares the topology it is evaluated on (see
        :func:`~deepmd.dpmodel.neighbor.graph.build_topologies`), and
        every caller of the graph forward builds what is declared.
        """
        return ()

    def topology_params(self) -> dict[str, dict[str, Any]]:
        """The build parameters of the topologies of :meth:`required_topologies`.

        Generic capability (concrete default: none) in the sense of
        :meth:`required_topologies`: a module whose topology depends on its
        own state, such as the wave-number cutoff of a periodic long-range
        module, which follows its kernel, gives it here, by topology name.
        """
        return {}

    def _check_long_range_geometry(self) -> None:
        """Check the common geometry of local and long-range energy terms."""
        if not self.uses_graph_lower():
            raise NotImplementedError(
                "Every term of a model with a long-range module must support "
                "the full NeighborGraph."
            )
        if self.atom_exclude_types:
            raise NotImplementedError(
                "`atom_exclude_types` is not supported with a long-range module, "
                "which attributes each pair energy to both atoms of the pair."
            )
        if (
            has_periodic_topology(self.required_topologies())
            and self.pair_exclude_types
        ):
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
        """Returns whether this atomic model consumes a per-atom spin input.

        Generic capability (concrete default ``False``), the twin of
        :meth:`uses_graph_lower`: the model layer asks the atomic model
        directly instead of reaching into it for a descriptor, so the answer
        stays correct for architectures with no descriptor at all (analytical
        terms) and for compositions.
        """
        return False

    def observe_contacts(self, graph: Any, atype: Array) -> None:
        """Record the pair separations of a training graph.

        Generic capability (concrete default: nothing to record). A model
        whose learned part clamps the separations it reads below its data
        edges records them here, before the batch is evaluated, so that a
        batch is read with the edges that include its own contacts.

        Parameters
        ----------
        graph
            Neighbor graph of the training batch.
        atype
            Flat types of its nodes with shape (N,).
        """

    def has_message_passing_across_ranks(self) -> bool:
        """Whether multi-rank inference needs a cross-rank ghost exchange.

        Generic capability (concrete default ``False``): the export layer
        consults it instead of reaching for a descriptor, so the answer
        stays correct for descriptor-less models and compositions.
        """
        return False

    def supports_edge_parallel(self) -> bool:
        """Whether this atomic model can run under MPI domain decomposition.

        Default ``True``; a model folding state no single rank observes
        overrides to False.
        """
        return True

    def uses_compact_edge_pairs(self) -> bool:
        """Whether the graph lower emits compact ``center_edge_pairs``
        (drives the torch>=2.6 unbacked-SymInt export guard).
        """
        return False

    def check_graph_selection(self, graph: NeighborGraph) -> None:
        """Validate the selection against the physical model before using edges."""
        if graph.selection is None:
            if not self.uses_neighbor_slots:
                return
        elif not self.supports_ranked_graph():
            raise ValueError("The model requires a full neighborhood.")
        limit = self.get_nsel()
        if graph.selection is None or graph.selection.limit != limit:
            raise ValueError(
                f"Expected a distance-ranked graph with a mixed neighbor limit of {limit}."
            )

    def supports_ranked_graph(self) -> bool:
        """Whether the atomic model can consume selected edges."""
        return False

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

    def reinit_atom_exclude(
        self,
        exclude_types: list[int] = [],
    ) -> None:
        self.atom_exclude_types = exclude_types
        if not exclude_types:
            self.atom_excl = None
        elif getattr(self, "atom_excl", None) is None:
            self.atom_excl = self._atom_exclude_mask_cls(
                self.get_ntypes(), exclude_types, like=getattr(self, "out_bias", None)
            )
        else:
            self.atom_excl.reinit(self.get_ntypes(), exclude_types)

    def reinit_pair_exclude(
        self,
        exclude_types: list[tuple[int, int]] = [],
    ) -> None:
        self.pair_exclude_types = exclude_types
        if not exclude_types:
            self.pair_excl = None
        elif getattr(self, "pair_excl", None) is None:
            self.pair_excl = self._pair_exclude_mask_cls(
                self.get_ntypes(), exclude_types, like=getattr(self, "out_bias", None)
            )
        else:
            self.pair_excl.reinit(self.get_ntypes(), exclude_types)

    def atomic_output_def(self) -> FittingOutputDef:
        """Attach the validity mask on the same axis as the fitted outputs."""
        outputs = self.fitting_output_def().get_data()
        return FittingOutputDef([*outputs.values(), do_mask(outputs)["mask"]])

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        remap_index, has_new_type = get_index_between_two_maps(self.type_map, type_map)
        self.type_map = type_map
        self.reinit_atom_exclude(
            map_atom_exclude_types(self.atom_exclude_types, remap_index)
        )
        self.reinit_pair_exclude(
            map_pair_exclude_types(self.pair_exclude_types, remap_index)
        )
        self.preset_out_bias = remap_preset_out_bias(self.preset_out_bias, remap_index)
        bias, std = self.out_bias, self.out_std
        if has_new_type:
            xp = array_api_compat.array_namespace(bias)
            extend_shape = (bias.shape[0], len(type_map), *bias.shape[2:])
            device = array_api_compat.device(bias)
            extend_bias = xp.zeros(extend_shape, dtype=bias.dtype, device=device)
            extend_std = xp.ones(extend_shape, dtype=std.dtype, device=device)
            bias = xp.concat([bias, extend_bias], axis=1)
            std = xp.concat([std, extend_std], axis=1)
        set_buffer(self, "out_bias", bias[:, remap_index, :])
        set_buffer(self, "out_std", std[:, remap_index, :])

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
    ) -> tuple[Array, Array]:
        """Apply node masks shared by generic and compact graph forwards."""
        xp = array_api_compat.array_namespace(reference)
        atype = xp.asarray(atype, device=array_api_compat.device(reference))
        atom_mask = self.make_atom_mask(atype)
        atype_clamped = xp.where(atom_mask, atype, xp.zeros_like(atype))
        output_mask = atom_mask
        if n_local is not None:
            from deepmd.dpmodel.neighbor.graph import (
                node_ownership_mask,
            )

            output_mask = output_mask & node_ownership_mask(
                n_node,
                n_local,
                atype.shape[0],
            )
        return atype_clamped, self._exclude_atoms(output_mask, atype_clamped)

    def bind_frame_counts(self, graph: NeighborGraph, atype: Array) -> NeighborGraph:
        """Resolve intensive counts before clamping virtual types on the outer graph.

        A positive global count takes precedence. Prefix differences count
        real rows inside each owned interval, excluding padding and halos.
        """
        if not self.requires_global_count:
            return graph
        xp = array_api_compat.array_namespace(atype)
        nodes = graph.n_node
        owned = nodes if graph.n_local is None else graph.n_local
        start = xp.cumulative_sum(nodes) - nodes
        valid = xp.astype(atype >= 0, nodes.dtype)
        prefix = xp.concat((xp.zeros_like(nodes[:1]), xp.cumulative_sum(valid)))
        count = xp.take(prefix, start + owned, axis=0) - xp.take(prefix, start, axis=0)
        if graph.n_global is not None:
            count = xp.where(graph.n_global > 0, graph.n_global, count)
        return dataclasses.replace(graph, n_global=count)

    def _prepare_graph_inputs(
        self,
        graph: NeighborGraph,
        atype: Array,
        node_mask: Array | None = None,
    ) -> tuple[NeighborGraph, Array, Array]:
        """Apply graph masks shared by the standard, fused and embedding forwards.

        ``node_mask`` is the flat mask of the nodes an enclosing model counts;
        it is combined with the output mask of this model, and ``None``
        imposes nothing further.
        """
        atype_clamped, output_mask = self._prepare_graph_nodes(
            graph.n_node,
            graph.n_local,
            atype,
            graph.edge_vec,
        )
        if node_mask is None:
            graph = self.bind_frame_counts(graph, atype)
        else:
            output_mask = output_mask & node_mask
        self._assert_graph_pair_excluded(graph, atype_clamped)
        return graph, atype_clamped, output_mask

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
    ) -> dict:
        """Predict calibrated atomic outputs on the flat node axis.

        The graph builder records model-level pair exclusions in
        ``graph.edge_mask``. Each descriptor applies its own exclusions.
        Ownership, padding and atom exclusions define which nodes contribute
        to the physical outputs and any long-range interactions.

        Parameters
        ----------
        graph
            neighbor graph for the local atoms (ghost-free)
        atype
            flat local atom types. N
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. N x nda
        charge_spin
            frame-level charge/spin conditioning, forwarded unchanged to
            :meth:`forward_atomic_graph`, which only passes it on to the
            descriptor's ``call_graph`` for descriptors that declare
            ``supports_charge_spin``.
        spin
            flat (N, 3) per-node spin, forwarded unchanged to
            :meth:`forward_atomic_graph` (and, from there, the descriptor's
            ``call_graph``); None for spin-less models.
        comm_dict
            MPI communication metadata forwarded to :meth:`forward_atomic_graph`
            (and, from there, the descriptor's ``call_graph``). ``None`` for
            non-parallel inference (default).
        topologies
            the topologies of :meth:`required_topologies` by name, built on the
            node axis of ``graph``; ``None`` when none is required.
        node_mask
            flat mask of the nodes an enclosing model counts (real, owned and
            not excluded there), combined with this model's own; ``None``
            imposes nothing further.

        Returns
        -------
        result_dict
            the result dict on the flat node axis, defined by the `FittingOutputDef`.

        """
        graph, atype_clamped, output_mask = self._prepare_graph_inputs(
            graph, atype, node_mask
        )
        ret_dict = self.forward_atomic_graph(
            graph,
            atype_clamped,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
            comm_dict=comm_dict,
            topologies=topologies,
            node_mask=output_mask,
        )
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
        """Embeddings on the flat node axis, from a forward without derivatives.

        The embedding analogue of :meth:`forward_common_atomic_graph`: the
        same masks select the counted nodes, and
        :meth:`forward_embedding_graph` evaluates the embeddings. The per-node
        embeddings of a virtual atom (type < 0) read zero, while an excluded
        atom keeps them and is left out of the structural feature only.

        Parameters
        ----------
        graph
            neighbor graph for the local atoms (ghost-free)
        atype
            flat local atom types. N
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. N x nda
        charge_spin
            frame-level charge/spin conditioning, forwarded to the descriptor
            as on :meth:`forward_common_atomic_graph`.
        node_mask
            flat mask of the nodes an enclosing model counts (real, owned and
            not excluded there), combined with this model's own; ``None``
            imposes nothing further.
        output
            The node descriptor, the last hidden fitting activation
            (``"atomic_feature"``), or ``"all"`` including their frame sum.

        Returns
        -------
        dict[str, Array]
            ``descriptor`` with shape (N, d); ``atomic_feature``, the
            activation after the last hidden layer of the fitting network,
            with shape (N, h); and ``structural_feature``, the sum of
            ``atomic_feature`` over the counted nodes of every frame, with
            shape (nf, h).
        """
        graph, atype_clamped, output_mask = self._prepare_graph_inputs(
            graph, atype, node_mask
        )
        ret = self.forward_embedding_graph(
            graph,
            atype_clamped,
            output_mask,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            output=output,
        )
        return self._mask_embeddings(ret, self.make_atom_mask(atype))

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

    def forward_embedding_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        node_mask: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        *,
        output: str = "all",
    ) -> dict[str, Array]:
        """Evaluate the embeddings of :meth:`forward_common_embedding_graph`.

        Only an atomic model with a learned descriptor and fitting network has
        embeddings; such a model overrides this method.

        Parameters
        ----------
        graph
            neighbor graph for the local atoms (ghost-free)
        atype
            flat local atom types, clamped to valid types. N
        node_mask
            flat mask of the counted nodes, over which the structural feature
            sums. N
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. N x nda
        charge_spin
            frame-level charge/spin conditioning.
        output
            The node descriptor, the last hidden fitting activation
            (``"atomic_feature"``), or ``"all"`` including their frame sum.

        Returns
        -------
        dict[str, Array]
            The embeddings of :meth:`forward_common_embedding_graph`.

        Raises
        ------
        NotImplementedError
            For an atomic model without a learned descriptor and fitting
            network.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no learned descriptor and fitting "
            "network, so it provides no embedding."
        )

    def _assert_nlist_pair_excluded(self, nlist: Array, extended_atype: Array) -> None:
        """Check that the neighbor list omits all excluded type pairs.

        The builder applies model-level ``pair_exclude_types`` once. A caller
        that bypasses the builder may otherwise include forbidden pairs.
        This data-dependent check runs only on NumPy inputs, outside traced
        and compiled programs.

        Parameters
        ----------
        nlist
            neighbor list, shape: nf x nloc x nsel; ``-1`` marks empty slots.
        extended_atype
            extended atom types, shape: nf x nall.

        Raises
        ------
        AssertionError
            if a real (``>= 0``) neighbour carries an excluded type pair, i.e.
            the build seam was skipped. Only when ``self.pair_excl`` is set and
            ``nlist`` is a numpy array.
        """
        if self.pair_excl is None or not array_api_compat.is_numpy_array(nlist):
            return
        xp = array_api_compat.array_namespace(nlist)
        # keep == 0 marks an excluded type pair; a pre-excluded nlist has already
        # set those neighbours to -1, so any *real* (>= 0) neighbour with keep==0
        # is a leak (the build seam was skipped).
        keep = self.pair_excl(nlist, extended_atype)
        leaked = xp.astype(nlist != -1, xp.bool) & (keep == 0)
        if bool(xp.any(leaked)):
            n_leak = int(xp.sum(xp.astype(leaked, xp.int64)))
            raise AssertionError(
                f"forward_common_atomic received a nlist that is NOT "
                f"pair-excluded: {n_leak} excluded-type neighbour(s) still "
                "present. Apply pair_exclude_types when building the neighbor list."
            )

    def _assert_graph_pair_excluded(self, graph: NeighborGraph, atype: Array) -> None:
        """Fail-safe graph analogue of :meth:`_assert_nlist_pair_excluded`.

        A pre-excluded graph has ``edge_mask == False`` on every excluded edge,
        so any *active* edge whose type pair is excluded is a leak. Eager
        (numpy) only, for the same reasons.

        Parameters
        ----------
        graph
            neighbor graph reaching the graph seam; only ``edge_mask`` and
            ``edge_index`` are inspected.
        atype
            flat local node types, shape: N (clamped ``>= 0``).

        Raises
        ------
        AssertionError
            if an active edge (``edge_mask`` True) carries an excluded type
            pair. Only when ``self.pair_excl`` is set and ``graph.edge_mask``
            is a numpy array.
        """
        if self.pair_excl is None or not array_api_compat.is_numpy_array(
            graph.edge_mask
        ):
            return
        xp = array_api_compat.array_namespace(graph.edge_mask)
        keep = self.pair_excl.build_edge_exclude_mask(graph.edge_index, atype)
        leaked = xp.astype(graph.edge_mask, xp.bool) & (keep == 0)
        if bool(xp.any(leaked)):
            n_leak = int(xp.sum(xp.astype(leaked, xp.int64)))
            raise AssertionError(
                f"forward_common_atomic_graph received a graph that is NOT "
                f"pair-excluded: {n_leak} excluded-type edge(s) still active. "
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
            out = ret_dict[kk]
            # explicit trailing product (NOT -1): a zero-atom forward (nloc==0)
            # has size 0, and numpy cannot infer -1 for a size-0 array.
            trail = math.prod(out.shape[len(lead) :])
            flat = xp.reshape(out, (*lead, trail))
            flat = xp.where(atom_mask[..., None], flat, xp.zeros_like(flat))
            ret_dict[kk] = xp.reshape(flat, out.shape)
        ret_dict["mask"] = xp.astype(atom_mask, xp.int32)
        return ret_dict

    def call(self, *args: Any, **kwargs: Any) -> dict[str, Array]:
        """Evaluate a graph or preselected neighbor rows in the reference model."""
        graph = args[0] if args else kwargs.get("graph")
        if isinstance(graph, NeighborGraph):
            return self.forward_common_atomic_graph(*args, **kwargs)
        return self.forward_common_atomic(*args, **kwargs)

    def get_intensive(self) -> bool:
        """Whether the fitting property is intensive."""
        return False

    def get_compute_stats_distinguish_types(self) -> bool:
        """Get whether the fitting net computes stats which are not distinguished between different types of atoms."""
        return True

    def compute_fitting_input_stats(
        self, sampled_func: Callable[[], list[dict]] | list[dict]
    ) -> None:
        """Calibrate learned input features. Fixed pair potentials have none."""

    def compute_or_load_stat(
        self,
        sampled_func: Callable[[], list[dict]],
        stat_file_path: DPPath | None = None,
        compute_or_load_out_stat: bool = True,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """Compute or load the statistics parameters of the model,
        such as mean and standard deviation of descriptors or the energy bias of the fitting net.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different data systems.
        stat_file_path
            The path to the stat file.
        compute_or_load_out_stat : bool
            Whether to compute the output statistics.
            If False, it will only compute the input statistics
            (e.g. mean and standard deviation of descriptors).
        """
        raise NotImplementedError

    def compute_or_load_out_stat(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        stat_file_path: DPPath | None = None,
        *,
        data_types: list[str] | None = None,
    ) -> None:
        """
        Compute the output statistics (e.g. energy bias) for the fitting net from packed data.

        Parameters
        ----------
        merged : Union[Callable[[], list[dict]], list[dict]]
            - list[dict]: A list of data samples from various data systems.
                Each element, `merged[i]`, is a data dictionary containing `keys`: `np.ndarray`
                originating from the `i`-th data system.
            - Callable[[], list[dict]]: A lazy function that returns data samples in the above format
                only when needed. Since the sampling process can be slow and memory-intensive,
                the lazy function helps by only sampling once.
        stat_file_path : Optional[DPPath]
            The path to the stat file.
        data_types
            Elements measured for this sample. If omitted, a preset is checked
            against the elements of ``merged`` itself.
        """
        self.change_out_bias(
            merged,
            stat_file_path=stat_file_path,
            bias_adjust_mode="set-by-statistic",
            observed_type=data_types,
        )

    def _make_wrapped_sampler(
        self,
        sampled_func: Callable[[], list[dict]],
    ) -> Callable[[], list[dict]]:
        """Wrap the sampled function with exclusion types and default fparam.

        The returned callable is cached so that the sampling (which may be
        expensive) is performed at most once.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different data
            systems.

        Returns
        -------
        Callable[[], list[dict]]
            A cached wrapper around *sampled_func* that additionally sets
            ``pair_exclude_types``, ``atom_exclude_types`` and default
            ``fparam`` on every sample dict when applicable.
        """
        from deepmd.dpmodel.stats.samples import (
            map_stat_sampler,
        )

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
                    row["fparam"] = np.tile(
                        np.asarray(default).reshape(1, -1), (row["atype"].shape[0], 1)
                    )
                    row["find_fparam"] = np.bool_(True)
            return row

        return map_stat_sampler(sampled_func, prepare)

    def change_out_bias(
        self,
        sample_merged: Callable[[], list[dict]] | list[dict],
        stat_file_path: DPPath | None = None,
        bias_adjust_mode: str = "change-by-statistic",
        observed_type: list[str] | None = None,
        preset_out_bias: dict | None = None,
        *,
        atomic_forward: Callable[..., dict[str, Array]] | None = None,
    ) -> None:
        """Change the output bias according to the input data and the pretrained model.

        Parameters
        ----------
        sample_merged : Union[Callable[[], list[dict]], list[dict]]
            - list[dict]: A list of data samples from various data systems.
                Each element, `merged[i]`, is a data dictionary containing `keys`: `np.ndarray`
                originating from the `i`-th data system.
            - Callable[[], list[dict]]: A lazy function that returns data samples in the above format
                only when needed. Since the sampling process can be slow and memory-intensive,
                the lazy function helps by only sampling once.
        bias_adjust_mode : str
            The mode for changing output bias : ['change-by-statistic', 'set-by-statistic']
            'change-by-statistic' : perform predictions on labels of target dataset,
                    and do least square on the errors to obtain the target shift as bias.
            'set-by-statistic' : directly use the statistic output bias in the target dataset.
            An output assigned in `preset_out_bias` is fixed by the preset in both modes:
            every element in the data must be assigned, the assigned types take the
            preset value, and the types absent from the data keep zero
            ('set-by-statistic') or their stored bias ('change-by-statistic'); no
            statistics are computed, read or written for such an output, whose
            output std keeps its stored value.
        preset_out_bias : dict, optional
            An explicit downstream preset. Assigned outputs use this bias and
            skip fitting; other outputs fit residuals against the stored bias.
            The model preset is used when omitted, preserving training and
            fine-tuning behavior. Pass an empty dict to fit from the data
            without reapplying the model's stored preset.
            Before residual fitting, non-finite stored cells covered by the
            checkpoint preset are recovered; finite adjusted cells are retained.
        stat_file_path : Optional[DPPath]
            The path to the stat file.
        observed_type : list[str], optional
            The elements that occur in the data; derived from the sample when
            not given.
        atomic_forward
            The enclosing model's predictor on the label axis. A standalone
            atomic model uses its own neighborhood by default.
        """
        from deepmd.dpmodel.stats.bias import (
            collect_observed_types,
            compute_output_stats,
        )

        if bias_adjust_mode not in ("change-by-statistic", "set-by-statistic"):
            raise RuntimeError("Unknown bias_adjust_mode mode: " + bias_adjust_mode)
        change = bias_adjust_mode == "change-by-statistic"
        preset = (
            normalize_preset_out_bias(preset_out_bias, self.type_map)
            if preset_out_bias is not None
            else self.preset_out_bias
        )
        distinguish_types = self.get_compute_stats_distinguish_types()
        self._check_output_bias(preset, distinguish_types)
        if not self.uses_output_statistics:
            return
        sampled = sample_merged
        # A per-call override must not propagate a corrupt checkpoint baseline.
        if change and preset_out_bias is not None and self.preset_out_bias:
            recovered = recover_nonfinite_preset_bias(
                self.preset_out_bias,
                self.type_map,
                to_numpy_array(self.out_bias),
                self.bias_keys,
                [self.atomic_output_def()[kk].size for kk in self.bias_keys],
            )
            self._store_out_stat(recovered)
        # === Step 1. Outputs fixed by the preset ===
        fitted_keys = self.bias_keys
        if preset:
            if observed_type is None:
                sampled = sample_merged() if callable(sample_merged) else sample_merged
                observed_type = collect_observed_types(sampled, self.type_map)
            rows = preset_out_bias_rows(
                preset,
                self.type_map,
                observed_type,
                to_numpy_array(self.out_bias),
                self.bias_keys,
                [self.atomic_output_def()[kk].size for kk in self.bias_keys],
                keep_unassigned=change,
                excluded_types=self.atom_exclude_types,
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
        self._store_out_stat(out_bias, out_std, add=change)

    def _store_out_stat(
        self,
        out_bias: dict[str, np.ndarray],
        out_std: dict[str, np.ndarray] | None = None,
        add: bool = False,
    ) -> None:
        """Store the output bias, and the output std when given, into the model."""
        ntypes = self.get_ntypes()
        out_bias_data = np.array(to_numpy_array(self.out_bias))
        out_std_data = np.array(to_numpy_array(self.out_std))
        for kk in out_bias.keys():
            idx = self._get_bias_index(kk)
            size = self._varsize(self.atomic_output_def()[kk].shape)
            if not add:
                out_bias_data[idx, :, :size] = out_bias[kk].reshape(ntypes, size)
            else:
                out_bias_data[idx, :, :size] += out_bias[kk].reshape(ntypes, size)
            if out_std is not None:
                out_std_data[idx, :, :size] = out_std[kk].reshape(ntypes, size)
        set_buffer(self, "out_bias", out_bias_data)
        set_buffer(self, "out_std", out_std_data)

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
            self.uses_graph_lower()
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
            method="dense" if full_graph else None,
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
            result, self.atomic_output_def().get_data(), index, nframes, nloc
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
                return None if value is None else xp.asarray(value, device=device)

            result = atomic_forward(
                xp.asarray(coord, device=device),
                xp.asarray(atype, device=device),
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
            "type_map": self.type_map,
            "atom_exclude_types": self.atom_exclude_types,
            "pair_exclude_types": self.pair_exclude_types,
            "rcond": self.rcond,
            "preset_out_bias": self.preset_out_bias,
            "@variables": {
                "out_bias": to_numpy_array(self.out_bias),
                "out_std": to_numpy_array(self.out_std),
            },
        }

    @classmethod
    def deserialize(cls, data: dict) -> "BaseAtomicModel":
        """Restore a portable record or bind the statistics of a concrete model."""
        if cls is cls._registry_owner:
            return cls.get_class_by_type(data["type"]).deserialize(data)
        # A shallow copy preserves the identity of the restored components.
        data = data.copy()
        variables = data.pop("@variables")
        obj = cls(**data)
        for name, value in variables.items():
            obj[name] = value
        return obj

    def apply_out_stat(
        self,
        ret: dict[str, Array],
        atype: Array,
    ) -> dict[str, Array]:
        """Apply the stat to each atomic output.
        The developer may override the method to define how the bias is applied
        to the atomic output of the model.

        Parameters
        ----------
        ret
            The returned dict by the forward_atomic method
        atype
            The atom types. nf x nloc

        """
        if not self.uses_output_statistics:
            return ret
        out_bias, _ = self._fetch_out_stat(self.bias_keys)
        for kk in self.bias_keys:
            # nf x nloc x odims, out_bias: ntypes x odims
            ret[kk] = ret[kk] + out_bias[kk][atype]
        return ret

    def _varsize(
        self,
        shape: list[int],
    ) -> int:
        output_size = 1
        len_shape = len(shape)
        for i in range(len_shape):
            output_size *= shape[i]
        return output_size

    def _get_bias_index(
        self,
        kk: str,
    ) -> int:
        res: list[int] = []
        for i, e in enumerate(self.bias_keys):
            if e == kk:
                res.append(i)
        assert len(res) == 1
        return res[0]

    def _fetch_out_stat(
        self,
        keys: list[str],
    ) -> tuple[dict[str, Array], dict[str, Array]]:
        ret_bias = {}
        ret_std = {}
        ntypes = self.get_ntypes()
        for kk in keys:
            idx = self._get_bias_index(kk)
            isize = self._varsize(self.atomic_output_def()[kk].shape)
            ret_bias[kk] = self.out_bias[idx, :, :isize].reshape(
                [ntypes] + list(self.atomic_output_def()[kk].shape)  # noqa: RUF005
            )
            ret_std[kk] = self.out_std[idx, :, :isize].reshape(
                [ntypes] + list(self.atomic_output_def()[kk].shape)  # noqa: RUF005
            )
        return ret_bias, ret_std
