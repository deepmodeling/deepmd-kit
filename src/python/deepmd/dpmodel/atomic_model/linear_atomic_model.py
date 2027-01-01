# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
    Iterator,
    Sequence,
)
from dataclasses import (
    replace,
)
from functools import (
    partial,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np
from torch.nn import (
    ModuleList,
)

from deepmd.components import (
    check_version_compatibility,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_stop_gradient,
    xp_take_rows,
)
from deepmd.dpmodel.computation import (
    FeatureOutputs,
)
from deepmd.dpmodel.conditions import (
    collect_folded_charge_states,
    common_default,
    require_calibration_charge_spin,
    require_calibration_fparam,
    resolve_composition_charge_spin,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    CompressionSettings,
)
from deepmd.dpmodel.elements.type_map import (
    source_rows_for_target_types,
)
from deepmd.dpmodel.neighbor.env_mat import (
    compute_smooth_weight,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    apply_pair_exclusion,
    has_periodic_topology,
    segment_max,
    segment_sum,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    full_graph_views,
    needs_ranked_view,
    ranked_edge_precision,
    ranked_graph_view,
    supports_ranked_neighbors,
)
from deepmd.dpmodel.neighbor.nlist import (
    apply_pair_exclusion_nlist,
    build_multiple_neighbor_list,
)
from deepmd.dpmodel.neighbor.short_range import (
    DEFAULT_SMIN_ALPHA,
)
from deepmd.dpmodel.nn.module import (
    buffer_list,
)
from deepmd.dpmodel.options.composition import (
    resolve_linear_weights,
)
from deepmd.dpmodel.precision import (
    coordinate_dtype,
)
from deepmd.dpmodel.stats.env_mat import (
    ParentNeighborhood,
    canonical_pair_exclusions,
)
from deepmd.dpmodel.stats.samples import (
    StatSampler,
    map_stat_sampler,
)
from deepmd.files.paths import (
    DPPath,
)

from ..output_def import (
    FittingOutputDef,
    scalar_energy_output_def,
)
from .base_atomic_model import (
    BaseAtomicModel,
)
from .dp_atomic_model import (
    DPAtomicModel,
    compress_learned_models,
)
from .geometry import (
    extend_graph_aparam,
)
from .pairtab_atomic_model import (
    PairTabAtomicModel,
    neighbor_distances,
    pair_distances,
)


def _atomic_terms(model: BaseAtomicModel | None) -> Iterator[BaseAtomicModel]:
    """Visit all terms of a composition in record order."""
    if isinstance(model, LinearEnergyAtomicModel):
        for child in model.models:
            yield from _atomic_terms(child)
    elif model is not None:
        yield model


def learned_atomic_models(atomic_model: BaseAtomicModel | None) -> list[DPAtomicModel]:
    """List learned contributions in the order used by portable bias records."""
    return [
        term for term in _atomic_terms(atomic_model) if isinstance(term, DPAtomicModel)
    ]


def learned_neighborhoods(
    model: BaseAtomicModel, graph: NeighborGraph, types: Array
) -> Iterator[tuple[NeighborGraph, Array]]:
    """Project a selected neighborhood to learned terms in their evaluation order."""
    if isinstance(model, DPAtomicModel):
        yield graph, types
    elif isinstance(model, LinearEnergyAtomicModel):
        inputs = model._child_inputs(graph, types, range(len(model.models)))
        for child, (subgraph, nodes) in zip(model.models, inputs, strict=True):
            yield from learned_neighborhoods(child, subgraph, nodes)


def learned_contributors(
    model: BaseAtomicModel,
) -> Iterator[tuple[DPAtomicModel, set[str], bool]]:
    """Yield each learned term, its allowed elements and any variable coefficient."""
    names = model.get_type_map()
    selected = model.contributing_types()
    included = set(names) if selected is None else {names[i] for i in selected}
    if isinstance(model, DPAtomicModel):
        yield model, included, False
    elif isinstance(model, LinearEnergyAtomicModel):
        weights = model.constant_weights()
        for index, child in enumerate(model.models):
            allowed = included if weights is None or weights[index] else set()
            for term, elements, variable in learned_contributors(child):
                yield term, elements & allowed, variable or weights is None


def energy_parameter_types(
    model: BaseAtomicModel,
) -> Iterator[tuple[Array, set[str], set[str]]]:
    """Trace parameter dependencies through the atomic energy sum.

    Element names preserve the association across terms with different type
    orders. With a geometry-dependent coefficient, differentiating the
    product also requires the undifferentiated child energy.
    """
    terms = tuple(learned_contributors(model))
    elements = set(model.get_type_map())
    limited = any(not elements.issubset(centers) for _, centers, _ in terms)
    for term, included, variable in terms:
        if not term.fitting_output_def().is_energy():
            continue
        names = term.get_type_map()
        declared = set()
        for parameter, values, responses in term.fitting_net.parameter_types():
            declared.add(parameter)
            direct = {names[i] for i in values} & included
            response = {names[i] for i in responses} & included
            yield parameter, direct, response | direct if variable else response
        if limited:
            # The rest of the term, including its descriptor, can contribute
            # only through its own output centers. Include unrestricted terms
            # in this union to preserve parameters shared across references.
            for parameter in term.parameters():
                if parameter not in declared:
                    yield parameter, included, included


def _excluded_pair_names(
    type_map: Sequence[str], pairs: Sequence[Sequence[int]]
) -> set[frozenset[str]]:
    """Identify unordered pairs independently of the model's type numbering."""
    return {frozenset((type_map[i], type_map[j])) for i, j in pairs}


def _remap_types(atype: Array, lookup: Array) -> Array:
    """Translate real sites to a child's type order and retain padding sentinels."""
    xp = array_api_compat.array_namespace(atype)
    valid = atype >= 0
    indices = xp.reshape(xp.where(valid, atype, 0), (-1,))
    mapped = xp.reshape(xp_take_rows(lookup, indices), atype.shape)
    return xp.where(valid, mapped, atype)


def _remap_input_samples(sampler: StatSampler, type_ids: list[int]) -> StatSampler:
    """Translate the atom types and inherited masks read by input statistics."""

    def remap(sample: dict) -> dict:
        row = sample.copy()
        if "atype" in sample:
            atype = sample["atype"]
            xp = array_api_compat.array_namespace(atype)
            lookup = xp.asarray(
                type_ids, dtype=atype.dtype, device=array_api_compat.device(atype)
            )
            row["atype"] = _remap_types(atype, lookup)
        if "atom_exclude_types" in sample:
            row["atom_exclude_types"] = [
                type_ids[i] for i in sample["atom_exclude_types"]
            ]
        if "pair_exclude_types" in sample:
            row["pair_exclude_types"] = [
                (type_ids[i], type_ids[j]) for i, j in sample["pair_exclude_types"]
            ]
        return row

    return map_stat_sampler(sampler, remap)


@BaseAtomicModel.register("linear")
@BaseAtomicModel.register("linear_ener")  # accepted alias, never emitted
class LinearEnergyAtomicModel(BaseAtomicModel):
    r"""Combine per-atom energies from mixed-type models.

    For atom :math:`i`, the atomic energy is :math:`E_i=b_{t_i}+\sum_k w_k E_{ik}`.
    A child's exclusions apply only to its own term. The parent mask determines
    which atoms can contribute after the composition adds its output bias.

    Parameters
    ----------
    models
        Learned atomic energies, pair tables or analytical inner potentials.
        All terms must agree on whether the output is intensive.
    type_map
        Shared element order. Each component must cover all these elements
        but may use a different order or contain additional elements.
    weights
        Use ``"sum"``, ``"mean"`` or one numeric coefficient per component in
        model order. An analytical bridge uses ``"sum"``.
    """

    _resolve_weights = staticmethod(resolve_linear_weights)
    _record_version = 3
    _unversioned_record = 2

    def __init__(
        self,
        models: list[BaseAtomicModel],
        type_map: list[str],
        weights: str | list[float] = "mean",
        **kwargs: Any,
    ) -> None:
        super().__init__(type_map, **kwargs)
        super().init_out_stat()

        for index, model in enumerate(models):
            if not model.fitting_output_def().is_energy():
                raise ValueError(
                    f"linear_ener sub-model {index} requires an energy fitting "
                    "with a differentiable scalar energy output."
                )
            if not model.mixed_types():
                raise ValueError(
                    f"linear_ener sub-model {index} must support mixed types."
                )

        intensive_flags = {m.get_intensive() for m in models}
        if len(intensive_flags) > 1:
            raise ValueError(
                "LinearAtomicModel cannot combine intensive and extensive "
                "sub-models: "
                + ", ".join(f"{type(m).__name__}={m.get_intensive()}" for m in models)
            )

        # Only consumers of the shared tensor constrain its width.
        for name, dim_of in (
            ("fparam", lambda m: m.get_dim_fparam()),
            ("aparam", lambda m: m.get_dim_aparam()),
        ):
            dims = {dim_of(m) for m in models} - {0}
            if len(dims) > 1:
                raise ValueError(
                    f"LinearAtomicModel sub-models disagree on the {name} "
                    "dimension, but the composition feeds them one shared "
                    "tensor: "
                    + ", ".join(f"{type(m).__name__}={dim_of(m)}" for m in models)
                )

        self.models = ModuleList(models)
        # One slot per learned leaf, in the same order as learned_atomic_models.
        self._draw_slices = []
        start = 0
        for child in self.models:
            stop = start + len(learned_atomic_models(child))
            self._draw_slices.append(slice(start, stop))
            start = stop
        self._topology_owner = self._shared_topology_owner()
        if self._topology_owner is not None:
            self._check_long_range_geometry(
                self.atom_exclude_types, self.pair_exclude_types
            )
        self._rebuild_mapping_state()
        coefficients = self._resolve_weights(weights, len(models))
        self._coefficients = None if coefficients is None else tuple(coefficients)
        self._weight_spec = (
            weights
            if isinstance(weights, str)
            else self._coefficients or tuple(weights)
        )

    @property
    def weights(self) -> str | list[float]:
        """Return the weight specification without exposing mutable model state."""
        spec = self._weight_spec
        return list(spec) if isinstance(spec, tuple) else spec

    def _shared_topology_owner(self) -> int | None:
        """Select the child supplying the shared topology and its live parameters.

        Multiple nonperiodic interactions share the same unparameterized pair
        list. A periodic interaction replaces that list by masked guards in
        cells and sizes its reciprocal grid from its own kernel. Independent
        grids can diverge during training even with equal initial parameters.
        """
        declarations = [
            (i, names)
            for i, child in enumerate(self.models)
            if (names := child.required_topologies())
        ]
        if not declarations:
            return None
        owner, required = declarations[0]
        if len(declarations) > 1:
            if any(has_periodic_topology(names) for _, names in declarations):
                raise NotImplementedError(
                    "A long-range module that serves periodic systems cannot "
                    "share its topology with another long-range module."
                )
            if any(
                names != required or self.models[i].topology_params()
                for i, names in declarations
            ):
                raise NotImplementedError(
                    "Long-range terms can share only identical topologies "
                    "without independent build parameters."
                )

        return owner

    def _check_long_range_geometry(
        self,
        atom_exclude_types: list[int],
        pair_exclude_types: list[tuple[int, int]],
    ) -> None:
        super()._check_long_range_geometry(atom_exclude_types, pair_exclude_types)
        shared = _excluded_pair_names(self.type_map, pair_exclude_types)
        for child in self.models:
            if not child.required_topologies():
                continue
            excluded = _excluded_pair_names(
                child.get_type_map(), child.get_pair_exclude_types()
            )
            if not excluded.issubset(shared):
                raise ValueError(
                    "A long-range sub-model takes its pair exclusions from the "
                    "composition. Set `pair_exclude_types` on the composition."
                )

    def _rebuild_mapping_state(self) -> None:
        """Map external IDs into each child and identify equal type tables.

        A child can extend the external map without changing any shared
        indices. Its per-element bias still has extra rows, so only matching
        complete maps can share the fused pipeline's type axis.
        """
        mappings = []
        identical = []
        errors = []
        for model in self.models:
            child_types = model.get_type_map()
            ids = self._child_type_indices(child_types)
            missing = [
                name for name, i in zip(self.type_map, ids, strict=True) if i < 0
            ]
            if missing:
                errors.append(
                    f"type_map {self.type_map} contains types {missing} "
                    f"not supported by submodel type_map {child_types}"
                )
                continue
            mappings.append(np.asarray(ids, dtype=np.int64))
            identical.append(child_types == self.type_map)
        if errors:
            raise ValueError("\n".join(errors))
        self._identity_mappings = tuple(identical)
        self.mapping_list = buffer_list(self, mappings)

    def _child_type_indices(self, child_types: list[str]) -> list[int]:
        """Return child rows in the composition's element order."""
        if len(set(child_types)) == len(child_types):
            return source_rows_for_target_types(child_types, self.type_map)
        # Repeated names in a component refer to its last matching row.
        last = {name: index for index, name in enumerate(child_types)}
        return [last.get(name, -1) for name in self.type_map]

    def mixed_types(self) -> bool:
        """All children consume mixed-type neighbor rows."""
        return True

    def has_message_passing(self) -> bool:
        """Returns whether the atomic model has message passing."""
        return any(model.has_message_passing() for model in self.models)

    def observe_contacts(
        self, graph: Any, atype: Array, *, record: Callable | None = None
    ) -> None:
        """Record only contacts visible to each child."""
        for index, model in enumerate(self.models):
            child_types = self._child_types(index, atype)
            model.observe_contacts(
                apply_pair_exclusion(graph, child_types, model.pair_excl),
                child_types,
                record=record,
            )

    def has_message_passing_across_ranks(self) -> bool:
        """Exchange features when a child communicates across ranks."""
        return any(m.has_message_passing_across_ranks() for m in self.models)

    def supports_edge_parallel(self) -> bool:
        """All terms must accept the same edge decomposition."""
        return all(m.supports_edge_parallel() for m in self.models)

    def graph_edge_dtype(self) -> str:
        """All terms share one edge tensor, so float32 requires unanimous support."""
        dtypes = {m.graph_edge_dtype() for m in self.models}
        return "float32" if dtypes == {"float32"} else "float64"

    def supports_graph_export(self) -> bool:
        """All terms must be traceable into the same graph."""
        return all(m.supports_graph_export() for m in self.models)

    def supports_canonical_graph(self) -> bool:
        """Every child must consume the same unmasked edges and CSR rows."""
        radius = self.get_rcut()
        return self.pair_excl is None and all(
            m.get_rcut() == radius and m.supports_canonical_graph() for m in self.models
        )

    def need_sorted_nlist_for_lower(self) -> bool:
        """Each child takes its own prefix of the distance-ordered neighbors."""
        return True

    def get_rcut(self) -> float:
        """Get the cut-off radius."""
        return max(self.get_model_rcuts())

    def fold_vacuum_reference(self) -> None:
        """Fold the vacuum reference of every sub-model into its bias."""
        for model in self.models:
            model.fold_vacuum_reference()

    def validate_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Require every term to cover the requested elements before remapping."""
        super().validate_type_map(type_map)
        source = model_with_new_type_stat
        if source is not None and len(source.models) != len(self.models):
            raise ValueError(
                f"Expected {len(self.models)} sources of component statistics, "
                f"got {len(source.models)}."
            )
        for index, model in enumerate(self.models):
            model.validate_type_map(
                type_map, None if source is None else source.models[index]
            )

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Remap learned rows while retaining the column order of fixed pair tables."""
        self.validate_type_map(type_map, model_with_new_type_stat)
        for index, model in enumerate(self.models):
            if isinstance(model, PairTabAtomicModel):
                continue
            reference = (
                model_with_new_type_stat.models[index]
                if model_with_new_type_stat is not None
                else None
            )
            model.change_type_map(type_map, reference)
        super().change_type_map(type_map, model_with_new_type_stat)
        self._rebuild_mapping_state()

    def get_model_rcuts(self) -> list[float]:
        """Return component cutoffs in model order."""
        return [model.get_rcut() for model in self.models]

    def get_sel(self) -> list[int]:
        return [max(self.get_model_nsels())]

    def set_case_embd(self, case_idx: int) -> None:
        """Select a common task on every conditioned learned term."""
        heads = [
            term
            for term in learned_atomic_models(self)
            if term.fitting_net.dim_case_embd
        ]
        for term in heads:
            width = term.fitting_net.dim_case_embd
            if not 0 <= case_idx < width:
                raise ValueError(
                    f"Expected a case index in [0, {width}), got {case_idx}."
                )
        for term in heads:
            term.set_case_embd(case_idx)

    def get_model_nsels(self) -> list[int]:
        """Return total neighbor capacities in model order."""
        return [model.get_nsel() for model in self.models]

    def compression_feature_error(self) -> str | None:
        """Check every term, including compositions without a fused evaluator."""
        for index, model in enumerate(self.models):
            if (reason := model.compression_feature_error()) is not None:
                return f"Sub-model {index}: {reason}"
        return None

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Tabulate each component with the shared distance and grid settings."""
        self.check_compression_features()
        terms = {id(term): term for term in _atomic_terms(self)}
        settings = CompressionSettings(
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
        )
        learned = []
        for term in terms.values():
            if isinstance(term, DPAtomicModel):
                learned.append(term)
            else:
                term.enable_compression(*settings)
        compress_learned_models(learned, settings)

    def compression_needs_min_nbor_dist(self) -> bool:
        """Measure the minimum distance once if any child needs it."""
        return any(m.compression_needs_min_nbor_dist() for m in self.models)

    def requires_full_neighbors(self) -> bool:
        """Retain every neighbor if any child requires the complete graph."""
        return any(model.requires_full_neighbors() for model in self.models)

    def uses_full_neighbors(self) -> bool:
        """All children must select the same full neighborhood."""
        return all(m.uses_full_neighbors() for m in self.models)

    def supports_full_neighbors(self) -> bool:
        """Every child must be able to evaluate the full neighborhood."""
        return all(m.supports_full_neighbors() for m in self.models)

    def min_frame_size(self) -> int:
        """Smallest supported number of real atoms in a frame."""
        return max(model.min_frame_size() for model in self.models)

    def requires_complete_frames(self) -> bool:
        """Preserve molecular coordinates alongside local neighborhoods."""
        return any(model.requires_complete_frames() for model in self.models)

    def supports_ranked_neighbors(self) -> bool:
        """Every local term must accept a prefix of the parent's ranked edges."""
        return supports_ranked_neighbors(self.models)

    def ranked_edge_precision(self) -> str | None:
        """Return the shared precision of components consuming local edges."""
        return ranked_edge_precision(self.models)

    def uses_multihop_geometry(self) -> bool:
        """The atomic virial must include message paths of every term."""
        return any(model.uses_multihop_geometry() for model in self.models)

    def fused_decomposition(self) -> "tuple[Any, Any] | None":
        """Merge the children's parts when the composition is their plain sum.

        A fused pipeline evaluates one learned model plus at most one pair
        potential on the parent's node axis, under the parent's masks and
        output bias. That describes this composition only with ``"sum"``
        weights, shared type maps, and children that carry no exclusion of
        their own. The learned model must consume the full parent cutoff.
        An analytical term can have a shorter cutoff: its pair table makes
        both energy and force vanish before that cutoff, so the additional
        edges contribute zero. Each term retains its own output bias.
        """
        if (
            self._coefficients is None
            or self._weight_spec != "sum"
            or not all(self._identity_mappings)
        ):
            return None
        learned = potential = None
        for model in self.models:
            if model.atom_excl is not None or model.pair_excl is not None:
                return None
            parts = model.fused_decomposition()
            if parts is None:
                return None
            term, pair = parts
            # Flattening a nested sum would omit its independent calibration.
            if term is not None:
                if learned is not None or term is not model:
                    return None
                learned = term
            if pair is not None:
                if potential is not None:
                    return None
                potential = pair
        if learned is None or learned.get_rcut() != self.get_rcut():
            return None
        return learned, potential

    def fused_parent_bias(self, learned: DPAtomicModel) -> Array:
        """Collect offsets outside the learned term of a fusible sum."""
        bias = self.out_bias[0]
        for model in self.models:
            if model is not learned:
                bias = bias + model.out_bias[0]
        return bias

    def compute_fitting_input_stats(
        self, sampled_func: Callable[[], list[dict]] | list[dict]
    ) -> None:
        """Calibrate each learned contribution, including nested compositions."""
        sampler = (
            sampled_func
            if isinstance(sampled_func, StatSampler)
            else self.prepare_stat_sampler(sampled_func)
        )
        if self.get_dim_fparam() > 0 and not self.has_default_fparam():
            sampler = require_calibration_fparam(sampler)
        for child in self.models:
            mapped, _ = self._child_stat_sampler(child, sampler)
            child.compute_fitting_input_stats(child.prepare_stat_sampler(mapped))

    def supports_native_spin(self) -> bool:
        """At least one term must couple the energy to the magnetic moments."""
        return any(m.supports_native_spin() for m in self.models)

    @property
    def requires_global_count(self) -> bool:
        """A shared graph supplies the counts required by any term."""
        return any(model.requires_global_count for model in self.models)

    @property
    def neutral_requires_global_count(self) -> bool:
        """A neutral frame still needs a count if any reference depends on it."""
        return any(model.neutral_requires_global_count for model in self.models)

    def has_long_range(self) -> bool:
        """Return whether a component evaluates a long-range interaction."""
        return any(m.has_long_range() for m in self.models)

    def required_topologies(self) -> tuple[str, ...]:
        """Read the active topology names, including the grid selected for export."""
        if self._topology_owner is None:
            return ()
        return self.models[self._topology_owner].required_topologies()

    def topology_params(self) -> dict[str, dict[str, Any]]:
        """Read the current grid parameters from the child that defines them."""
        if self._topology_owner is None:
            return {}
        return self.models[self._topology_owner].topology_params()

    def constant_weights(self) -> list[float] | None:
        """Return constant per-child weights, or ``None`` when weights vary with geometry."""
        return None if self._coefficients is None else list(self._coefficients)

    def _child_types(self, index: int, atype: Array) -> Array:
        """Express the supplied sites in a child's species order."""
        if self._identity_mappings[index]:
            return atype
        return _remap_types(atype, self.mapping_list[index])

    def _child_inputs(
        self, graph: NeighborGraph, atype: Array, indices: Sequence[int]
    ) -> list[tuple[NeighborGraph, Array]]:
        """Derive each child's neighborhood before applying its own exclusions.

        A bounded parent supplies a single distance ranking. Its surviving
        prefix is shared by terms of equal width and radius. Child
        exclusions leave holes in that prefix, including for nested models.
        A full graph retains the shared edge order. Terms with a shorter
        cutoff mask distant edges before normalization and attention.
        """
        self.check_graph_selection(graph)
        full = None
        if graph.selection is None:
            full = full_graph_views(
                graph, self.get_rcut(), (self.models[i].get_rcut() for i in indices)
            )
        ranked = {}
        inputs = []
        for index in indices:
            model = self.models[index]
            radius = model.get_rcut()
            if full is not None:
                child_graph = full[radius]
            elif not needs_ranked_view(model):
                child_graph = replace(graph, selection=None)
            else:
                child_graph = ranked_graph_view(
                    graph,
                    model.get_nsel(),
                    precision=model.ranked_edge_precision(),
                    rcut=radius,
                    views=ranked,
                )
            types = self._child_types(index, atype)
            selection = child_graph.selection
            if selection is not None and selection.first_atom_type is not None:
                first = self._child_types(index, selection.first_atom_type)
                child_graph = replace(
                    child_graph, selection=replace(selection, first_atom_type=first)
                )
            child_graph = apply_pair_exclusion(child_graph, types, model.pair_excl)
            inputs.append((child_graph, types))
        return inputs

    def _constant_weight_arrays(self, coordinates: Array) -> list[Array]:
        """Broadcast coefficients in coordinate precision over the atomic axes."""
        weights = self._coefficients
        if weights is None:
            raise ValueError("Distance-dependent weights require local geometry.")
        xp = array_api_compat.array_namespace(coordinates)
        device = array_api_compat.device(coordinates)
        shape = (1,) * coordinates.ndim
        dtype = coordinate_dtype(xp, coordinates.dtype)
        return [
            xp.full(shape, weight, dtype=dtype, device=device) for weight in weights
        ]

    def _graph_weights(self, inputs: list[tuple[NeighborGraph, Array]]) -> list[Array]:
        graph, _ = inputs[0]
        coordinates = (
            graph.coord if graph.coord is not None else graph.selection.centers
        )
        return self._constant_weight_arrays(coordinates)

    @staticmethod
    def _weighted_sum(energies: list[Array], weights: list[Array]) -> Array:
        """Promote all terms to their common precision before weighting them."""
        xp = array_api_compat.array_namespace(energies[0])
        return xp.sum(xp.stack(energies) * xp.stack(weights), axis=0)

    def bind_functions(self, choose: Callable) -> Callable:
        """Keep each term in its original composition position."""
        children = tuple(model.bind_functions(choose) for model in self.models)
        return partial(
            self, evaluate=partial(self.forward_atomic_graph, children=children)
        )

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
        feature_outputs: FeatureOutputs | None = None,
        mat_draws: tuple[Array | None, ...] | None = None,
        children: tuple[Callable, ...] | None = None,
    ) -> dict[str, Array]:
        """Combine atomic energies on the flat node axis.

        Differentiation through the shared geometry includes the component
        energies and any distance-dependent mixing weights.

        Parameters
        ----------
        graph
            Shared neighbor graph, including local and halo nodes.
        atype
            Types of all nodes with shape (N,).
        fparam
            Frame parameters with shape (nf, ndf).
        aparam
            Atomic parameters with shape (N, nda).
        charge_spin
            Frame-level charge and spin conditions for the terms that use them.
        spin
            Per-node magnetic moments with shape (N, 3).
        comm_dict
            MPI communication metadata shared by the terms.
        topologies
            Additional interaction graphs from :meth:`required_topologies`.
        node_mask
            Mask of contributing nodes. Each component also applies its own
            exclusions.
        mat_draws
            Per-frame merge-aware training draws in learned-leaf order.
        feature_outputs
            Consume the features of the first learned child.

        Returns
        -------
        dict
            Weighted atomic energies under ``"energy"`` with shape (N, 1).
        """
        selected = self._embedding_child()[0] if feature_outputs is not None else None
        only_features = feature_outputs is not None and feature_outputs.only
        if not only_features or feature_outputs.needs_fitting:
            self._require_fparam(fparam)
        charge_spin = self._resolve_charge_spin(
            charge_spin, graph.n_node.shape[0], graph.edge_vec
        )
        aparam = extend_graph_aparam(
            aparam, graph.n_node, graph.n_local, atype.shape[0]
        )
        indices = (selected,) if only_features else range(len(self.models))
        inputs = self._child_inputs(graph, atype, indices)
        # Full-neighborhood models accumulate each term in its native
        # precision. Ranked models combine promoted terms with weights
        # defined at the precision of the input coordinates.
        full = graph.selection is None and graph.coord is None
        constants = self._coefficients if full else None
        energy = None
        evaluate = self.models if children is None else children
        terms = []
        for index, (child_graph, types) in zip(indices, inputs, strict=True):
            model = self.models[index]
            ret = evaluate[index](
                child_graph,
                types,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin if model.get_dim_chg_spin() else None,
                spin=spin,
                comm_dict=comm_dict,
                topologies=topologies,
                node_mask=node_mask,
                mat_draws=mat_draws[self._draw_slices[index]]
                if mat_draws is not None
                else None,
                feature_outputs=feature_outputs if index == selected else None,
            )
            if only_features:
                return ret
            if constants is None:
                terms.append(ret["energy"])
            else:
                contrib = ret["energy"] * constants[index]
                energy = contrib if energy is None else energy + contrib
        if constants is None:
            energy = self._weighted_sum(terms, self._graph_weights(inputs))
        return {"energy": energy}

    def learned_children(self) -> Iterator[tuple[int, DPAtomicModel]]:
        """Yield each learned leaf with the index of its immediate parent branch."""
        for index, model in enumerate(self.models):
            for term in _atomic_terms(model):
                if isinstance(term, DPAtomicModel):
                    yield index, term

    def _embedding_child(self) -> tuple[int, DPAtomicModel]:
        """Select the first learned term and the matching neighborhood."""
        child = next(self.learned_children(), None)
        if child is None:
            raise NotImplementedError(
                "A linear model without a learned component has no embedding."
            )
        return child

    def get_embedding_spec(self, xp: Any, edge_dtype: Any) -> tuple[int, Any]:
        """Use the same learned child for the buffer and its contents."""
        _, child = self._embedding_child()
        return child.get_embedding_spec(
            xp, edge_dtype, ranked=self.uses_ranked_neighbors()
        )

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
        """Combine component energies on distance-ordered neighbor rows.

        Parameters
        ----------
        extended_coord
            Extended coordinates with shape (nframes, nall * 3) or
            (nframes, nall, 3).
        extended_atype
            Extended atom types with shape (nframes, nall).
        nlist
            Neighbor rows with shape (nframes, nloc, nsel).
        mapping
            Mapping of extended indices to local indices.
        fparam
            Frame parameters with shape (nframes, ndf).
        aparam
            Atomic parameters with shape (nframes, nloc, nda).
        comm_dict
            MPI communication metadata. Forwarded to each sub-model so GNN
            sub-descriptors can perform parallel ghost exchange. ``None`` for
            non-parallel inference (default).
        charge_spin
            Frame-level charge and spin conditions.

        Returns
        -------
        dict
            Weighted atomic energies under ``"energy"`` with shape (nframes, nloc, 1).
        """
        self.check_bounded_neighbors()
        self._require_fparam(fparam)
        charge_spin = self._resolve_charge_spin(
            charge_spin, nlist.shape[0], extended_coord
        )
        xp = array_api_compat.array_namespace(extended_coord, extended_atype, nlist)
        extended_coord = xp.reshape(extended_coord, (nlist.shape[0], -1, 3))
        requests = [(model.get_rcut(), model.get_nsel()) for model in self.models]
        nlists = build_multiple_neighbor_list(extended_coord, nlist, requests)
        # Child masks use child type IDs. Models with equal cutoffs and widths
        # share the same geometric list but may exclude different pairs.
        child_nlists = []
        ener_list = []
        for index, model in enumerate(self.models):
            child_types = self._child_types(index, extended_atype)
            child_nlist = apply_pair_exclusion_nlist(
                nlists[requests[index]], child_types, model.pair_excl
            )
            result = model.forward_common_atomic(
                extended_coord,
                child_types,
                child_nlist,
                mapping,
                fparam,
                aparam,
                comm_dict,
                charge_spin=charge_spin if model.get_dim_chg_spin() else None,
            )
            child_nlists.append(child_nlist)
            ener_list.append(result["energy"])
        weights = self._compute_weight(extended_coord, extended_atype, child_nlists)

        return {"energy": self._weighted_sum(ener_list, weights)}

    def fitting_output_def(self) -> FittingOutputDef:
        return scalar_energy_output_def()

    def serialize(self) -> dict:
        dd = super().serialize()
        dd.update(
            {
                "@class": "Model",
                "@version": self._record_version,
                # Portable records use "linear". The training configuration
                # names the same model "linear_ener".
                "type": "linear",
                "models": [model.serialize() for model in self.models],
                "weights": self.weights,
            }
        )
        return dd

    @staticmethod
    def _child_arguments(models: list[BaseAtomicModel]) -> dict[str, Any]:
        """Bind the ordered contributions to the composition constructor."""
        return {"models": models}

    @classmethod
    def deserialize(cls, data: dict) -> "LinearEnergyAtomicModel":
        data = data.copy()
        version = data.pop("@version", cls._unversioned_record)
        check_version_compatibility(version, cls._record_version, 2)
        data.pop("@class", None)
        data.pop("type", None)
        models = [
            cls._registry_owner.deserialize(record) for record in data.pop("models")
        ]
        data.update(cls._child_arguments(models))
        return super().deserialize(data)

    def _child_stat_sampler(
        self,
        child: BaseAtomicModel,
        sampler: StatSampler,
        *,
        pairs: tuple[tuple[int, int], ...] | None = None,
        selection: ParentNeighborhood | None = None,
    ) -> tuple[StatSampler, tuple[tuple[int, int], ...]]:
        """Translate samples, exclusions and parent views into a child's element order."""
        inherited = (
            canonical_pair_exclusions(self.pair_exclude_types)
            if pairs is None
            else pairs
        )
        if child.get_type_map() != self.type_map:
            ids = self._child_type_indices(child.get_type_map())
            sampler = _remap_input_samples(sampler, ids)
            inherited = canonical_pair_exclusions(
                [(ids[i], ids[j]) for i, j in inherited]
            )
            if selection is not None:
                selection = selection.remap_types(ids)
        if selection is not None:
            if needs_ranked_view(child):
                parent_rcut = self.get_rcut()
                child_rcut = child.get_rcut()
                selection = selection.child_view(
                    child.get_nsel(),
                    prefix=True,
                    rcut=child_rcut if child_rcut < parent_rcut else None,
                    pair_exclude_types=child.get_pair_exclude_types(),
                )
            else:
                selection = None
        if pairs is not None or selection is not None:
            sampler = sampler.with_neighborhood(
                selection=selection,
                pair_exclude_types=inherited,
            )
        return sampler, inherited

    def prepare_stat_sampler(
        self,
        sampled_func: Callable[[], list[dict]] | list[dict],
        target: BaseAtomicModel | None = None,
    ) -> StatSampler:
        """Apply parent exclusions before the target's type mapping and defaults."""
        sampler = super().prepare_stat_sampler(sampled_func)
        if target is None or target is self:
            return sampler
        for child in self.models:
            if child is target or any(term is target for term in _atomic_terms(child)):
                mapped, _ = self._child_stat_sampler(child, sampler)
                return child.prepare_stat_sampler(mapped, target)
        raise ValueError("The requested component is not part of this model.")

    def _compute_input_stats(
        self, sampler: StatSampler, *, root: DPPath | None, path: DPPath | None
    ) -> None:
        if self.calibration_uses_charge_spin():
            sampler = require_calibration_charge_spin(self, sampler)
        if self.get_dim_fparam() > 0 and not self.has_default_fparam():
            sampler = require_calibration_fparam(sampler)
        pairs = canonical_pair_exclusions(
            (*sampler.pair_exclude_types, *self.get_pair_exclude_types())
        )
        selection = sampler.selection
        if (
            selection is None
            and not self.requires_full_neighbors()
            and needs_ranked_view(self)
        ):
            selection = ParentNeighborhood(
                rcut=self.get_rcut(),
                limit=self.get_nsel(),
                preserve_holes=not self.need_sorted_nlist_for_lower(),
                nonperiodic=self.requires_complete_frames(),
                pair_exclude_types=pairs,
            )
        for child in self.models:
            child_sampler, _ = self._child_stat_sampler(
                child, sampler, pairs=pairs, selection=selection
            )
            child.compute_or_load_stat(
                child_sampler,
                root,
                compute_or_load_out_stat=False,
                preset_observed_type=self.observed_type,
            )

    def _compute_weight(
        self,
        extended_coord: Array,
        extended_atype: Array,
        nlists_: list[Array],
    ) -> list[Array]:
        """Return constant coefficients for the frame and atom axes."""
        return self._constant_weight_arrays(extended_coord)

    def get_dim_fparam(self) -> int:
        """Return the shared frame width, ignoring terms with no frame parameters."""
        return max(model.get_dim_fparam() for model in self.models)

    def get_dim_aparam(self) -> int:
        """Return the shared atomic width, ignoring terms with no atomic parameters."""
        return max(model.get_dim_aparam() for model in self.models)

    def has_chg_spin_ebd(self) -> bool:
        """Expose the charge and spin condition of any child in export metadata."""
        return any(model.has_chg_spin_ebd() for model in self.models)

    def get_intensive(self) -> bool:
        """All components agree on the reduction at construction."""
        return self.models[0].get_intensive()

    def get_compute_stats_distinguish_types(self) -> bool:
        """Separate types if any component needs per-element statistics."""
        return any(model.get_compute_stats_distinguish_types() for model in self.models)

    def get_dim_chg_spin(self) -> int:
        """Return the width of the shared charge and spin input."""
        return max(model.get_dim_chg_spin() for model in self.models)

    def get_default_chg_spin(self) -> Array | list[float] | None:
        """Return the common condition, including defaults folded into tables."""
        return common_default(
            m.get_default_chg_spin() for m in self.models if m.has_chg_spin_ebd()
        )

    def calibration_uses_charge_spin(self) -> bool:
        """Whether any child reads charge_spin during input calibration."""
        return any(model.calibration_uses_charge_spin() for model in self.models)

    def folded_charge_states(self) -> tuple[tuple[float, ...] | None, ...]:
        """Collect distinct electronic states baked into compressed children."""
        return collect_folded_charge_states(self.models)

    def _resolve_charge_spin(
        self, charge_spin: Array | None, nf: int, ref: Array
    ) -> Array | None:
        """Resolve one shared charge/spin condition across all children."""
        return resolve_composition_charge_spin(self, charge_spin, nf, ref)

    def _require_fparam(self, fparam: Array | None) -> None:
        """Reject omitted fparam when conditioned children lack a common default."""
        if (
            fparam is None
            and self.get_dim_fparam() > 0
            and not self.has_default_fparam()
        ):
            raise ValueError(
                "Missing fparam and sub-models do not share a common `default_fparam`."
            )

    def has_default_fparam(self) -> bool:
        """Return whether all frame-parameter consumers agree on a default."""
        return self.get_default_fparam() is not None

    def get_default_fparam(self) -> list[float] | None:
        """Return the common default across frame-parameter consumers, if any."""
        return common_default(
            (m.get_default_fparam() for m in self.models if m.get_dim_fparam() > 0),
            continuous=True,
        )


@BaseAtomicModel.register("zbl")
class DPZBLLinearEnergyAtomicModel(LinearEnergyAtomicModel):
    """Interpolate learned and tabulated pair energies by soft minimum distance.

    Parameters
    ----------
    dp_model
        Learned atomic energy.
    zbl_model
        Tabulated pair energy for short distances.
    sw_rmin
        Lower end of the switching interval in Å.
    sw_rmax
        Upper end of the switching interval in Å.
    type_map
        Element order shared by both contributions.
    smin_alpha
        Smoothing length in Å for the soft minimum neighbor distance.
    """

    _record_version = 2
    _unversioned_record = 1

    def __init__(
        self,
        dp_model: DPAtomicModel,
        zbl_model: PairTabAtomicModel,
        sw_rmin: float,
        sw_rmax: float,
        type_map: list[str],
        smin_alpha: float = DEFAULT_SMIN_ALPHA,
        **kwargs: Any,
    ) -> None:
        if not np.isfinite(smin_alpha) or smin_alpha <= 0:
            raise ValueError(
                f"smin_alpha must be finite and positive, got {smin_alpha}."
            )
        if not 0 <= sw_rmin < sw_rmax < np.inf:
            raise ValueError(
                f"Expected finite radii 0 <= sw_rmin < sw_rmax, got {sw_rmin} and {sw_rmax}."
            )
        super().__init__(models=[dp_model, zbl_model], type_map=type_map, **kwargs)

        self.sw_rmin = sw_rmin
        self.sw_rmax = sw_rmax
        self.smin_alpha = smin_alpha

    def serialize(self) -> dict:
        dd = super().serialize()
        dd.update(
            {
                "@class": "Model",
                "type": "zbl",
                "sw_rmin": self.sw_rmin,
                "sw_rmax": self.sw_rmax,
                "smin_alpha": self.smin_alpha,
            }
        )
        return dd

    @staticmethod
    def _child_arguments(models: list[BaseAtomicModel]) -> dict[str, Any]:
        learned, table = models
        return {"dp_model": learned, "zbl_model": table}

    @staticmethod
    def _resolve_weights(weights: str | list[float], count: int) -> None:
        """Keep the recorded weights as metadata. Geometry determines both fractions."""
        return None

    def _switch_index(self) -> int:
        """Use the wider child neighborhood, favoring the table for equal widths."""
        return 1 if self.models[1].get_nsel() >= self.models[0].get_nsel() else 0

    def _switch_weights(
        self, distance: Array, valid: Array, center: Array, n_centers: int
    ) -> list[Array]:
        """Blend using the weighted distance relative to the nearest neighbor.

        With d = r - r_min, the soft minimum is r_min + sum(p * d),
        where p is proportional to exp(-d / alpha). Shifting both the logits
        and the mean preserves the derivative for gaps as small as one ULP.
        The choice of origin cancels algebraically and needs no gradient.
        """
        xp = array_api_compat.array_namespace(distance)
        negative = xp.where(valid, -xp_stop_gradient(distance), -xp.inf)
        nearest = -segment_max(negative, center, n_centers)
        occupied = nearest != xp.inf
        origin = xp.where(occupied, nearest, 0.0)
        delta = xp.where(valid, distance - xp_take_rows(origin, center), 0.0)
        weights = xp.where(valid, xp.exp(-delta / self.smin_alpha), 0.0)
        norm = segment_sum(weights, center, n_centers)
        moment = segment_sum(weights * delta, center, n_centers)
        sigma = origin + moment / xp.where(occupied, norm, 1.0)
        weight = compute_smooth_weight(sigma, self.sw_rmin, self.sw_rmax)
        weight = xp.where(occupied, weight, xp.zeros_like(weight))[..., None]
        return [1 - weight, weight]

    def _graph_weights(self, inputs: list[tuple[NeighborGraph, Array]]) -> list[Array]:
        """Differentiate the switch through distances in coordinate precision."""
        graph, types = inputs[self._switch_index()]
        dst = graph.edge_index[1, :]
        vectors = graph.edge_vec
        if graph.selection is not None and graph.selection.displacements is not None:
            vectors = graph.selection.displacements
        return self._switch_weights(
            pair_distances(vectors), graph.edge_mask, dst, types.shape[0]
        )

    def _compute_weight(
        self,
        extended_coord: Array,
        extended_atype: Array,
        nlists_: list[Array],
    ) -> list[Array]:
        """Return the two interpolation weights with shape (nframes, nloc, 1)."""
        xp = array_api_compat.array_namespace(extended_coord, extended_atype)
        nlist = nlists_[self._switch_index()]
        nf, nloc, width = nlist.shape
        distance = neighbor_distances(
            extended_coord, xp.maximum(nlist, xp.zeros_like(nlist))
        )
        centers = xp.arange(
            nf * nloc, dtype=xp.int64, device=array_api_compat.device(nlist)
        )
        center = xp.broadcast_to(centers[:, None], (nf * nloc, width))
        weights = self._switch_weights(
            xp.reshape(distance, (-1,)),
            xp.reshape(nlist >= 0, (-1,)),
            xp.reshape(center, (-1,)),
            nf * nloc,
        )
        return [xp.reshape(w, (nf, nloc, 1)) for w in weights]
