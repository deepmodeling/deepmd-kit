# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
    Sequence,
)
from dataclasses import (
    replace,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
    xp_softmax,
    xp_take_rows,
)
from deepmd.dpmodel.neighbor.env_mat import (
    compute_smooth_weight,
)
from deepmd.dpmodel.neighbor.graph import (
    ALL_PAIRS,
    NeighborGraph,
    apply_pair_exclusion,
    segment_softmax,
    segment_sum,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    full_graph_views,
    needs_ranked_view,
    ranked_graph_view,
)
from deepmd.dpmodel.neighbor.nlist import (
    apply_pair_exclusion_nlist,
    build_multiple_neighbor_list,
    get_multiple_nlist_key,
)
from deepmd.dpmodel.stats.env_mat import (
    pair_exclusion_stat_path,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

from ..output_def import (
    FittingOutputDef,
    OutputVariableDef,
)
from .base_atomic_model import (
    BaseAtomicModel,
)
from .dp_atomic_model import (
    DPAtomicModel,
)
from .pairtab_atomic_model import (
    PairTabAtomicModel,
    pair_distances,
)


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


def _remap_input_samples(
    sampler: Callable[[], list[dict]], type_ids: list[int]
) -> Callable[[], list[dict]]:
    """Translate the atom types and inherited masks read by input statistics."""
    from deepmd.dpmodel.stats.samples import (
        map_stat_sampler,
    )

    def remap(sample: dict) -> dict:
        row = sample.copy()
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
    r"""Linear model makes linear combinations of several existing models.

    The linear model combines predictions from multiple atomic models:

    .. math::
        E^i = \sum_{k=1}^{K} w_k \cdot E_k^i,

    where :math:`E_k^i` is the energy predicted by the :math:`k`-th sub-model
    for atom :math:`i`, and :math:`w_k` is the corresponding weight.

    This is useful for combining different interaction types, e.g., DP + ZBL
    for short-range repulsion, or DP + D3 for dispersion corrections.

    Parameters
    ----------
    models : list[DPAtomicModel or PairTabAtomicModel]
        A list of models to be combined. PairTabAtomicModel must be used together with a DPAtomicModel.
    type_map : list[str]
        Mapping atom type to the name (str) of the type.
        For example `type_map[1]` gives the name of the type 1.
    """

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

        # Fail fast: a sum mixing an intensive with an extensive term is not
        # physically meaningful, so such a composition must not exist.
        intensive_flags = {m.get_intensive() for m in models}
        if len(intensive_flags) > 1:
            raise ValueError(
                "LinearAtomicModel cannot combine intensive and extensive "
                "sub-models: "
                + ", ".join(f"{type(m).__name__}={m.get_intensive()}" for m in models)
            )

        # Fail fast: the composition feeds ONE external fparam/aparam tensor to
        # every child, so all children that actually consume it must agree on
        # its dimension. Children with dimension 0 do not consume it and are
        # ignored, so a learned model composed with an analytical term (ZBL)
        # simply inherits the learned dimension.
        for name, dim_of in (
            ("fparam", lambda m: m.get_dim_fparam()),
            ("aparam", lambda m: m.get_dim_aparam()),
        ):
            dims = {dim_of(m) for m in models if dim_of(m) > 0}
            if len(dims) > 1:
                raise ValueError(
                    f"LinearAtomicModel sub-models disagree on the {name} "
                    "dimension, but the composition feeds them one shared "
                    "tensor: "
                    + ", ".join(f"{type(m).__name__}={dim_of(m)}" for m in models)
                )

        # A long-range module attributes pair energies to both atoms. Every
        # term must accept the full neighborhood and retain these atoms.
        # An analytical term reads raw distances from the shared graph even
        # if a learned descriptor clamps the distances in its own features.
        long_range_models = [m for m in models if m.has_long_range()]
        if long_range_models:
            if not all(m.uses_graph_lower() for m in models):
                raise NotImplementedError(
                    "a sub-model carrying a long-range module is evaluated on the "
                    "NeighborGraph lower, which every sub-model of the composition "
                    "must provide"
                )
            if self.atom_exclude_types:
                raise NotImplementedError(
                    "`atom_exclude_types` is not supported with a sub-model carrying "
                    "a long-range module"
                )
            # A family builder or a serialized child can carry model-wide
            # exclusions. The shared pair topology must already exclude them.
            shared_pairs = _excluded_pair_names(type_map, self.pair_exclude_types)
            for child in long_range_models:
                child_pairs = _excluded_pair_names(
                    child.get_type_map(), child.get_pair_exclude_types()
                )
                if not child_pairs.issubset(shared_pairs):
                    raise ValueError(
                        "a long-range sub-model takes its pair exclusions from the "
                        "composition; set `pair_exclude_types` on the composition"
                    )
        # The composition builds every topology once for all sub-models: the
        # pairs of a periodic batch are guards only, which would silence a
        # module serving non-periodic systems alone, and a reciprocal-space
        # topology is built with the parameters of a single module.
        declared = [m.required_topologies() for m in long_range_models]
        periodic = any(name != ALL_PAIRS for names in declared for name in names)
        if len(declared) > 1 and periodic:
            raise NotImplementedError(
                "a sub-model whose long-range module serves periodic systems "
                "takes no other sub-model carrying a long-range module beside it"
            )
        if self.pair_exclude_types and periodic:
            raise NotImplementedError(
                "`pair_exclude_types` is not supported with a sub-model whose "
                "long-range module serves periodic systems, whose "
                "reciprocal-space sum is global and excludes no pair"
            )

        self.models = models
        self.type_map = type_map
        self._rebuild_mapping_state()
        if isinstance(weights, str):
            assert weights in ["sum", "mean"]
        elif isinstance(weights, list):
            assert len(weights) == len(models)
        else:
            raise ValueError(
                f"'weights' must be a string ('sum' or 'mean') or a list of float of length {len(models)}."
            )
        self.weights = weights

    def adam_route_patterns(self) -> list[str]:
        """Collect child AdamW patterns under their indexed parameter paths."""
        return [
            f"models.{index}.{pattern}"
            for index, model in enumerate(self.models)
            for pattern in model.adam_route_patterns()
        ]

    def adamw_route_patterns(self) -> list[str]:
        """Collect child explicit AdamW override patterns under their indexed parameter paths."""
        return [
            f"models.{index}.{pattern}"
            for index, model in enumerate(self.models)
            for pattern in model.adamw_route_patterns()
        ]

    def _rebuild_mapping_state(self) -> None:
        """Identify unchanged type orders before mappings become device buffers."""
        mappings = self._build_mapping_list()
        self._identity_mappings = tuple(
            np.array_equal(m, np.arange(len(m), dtype=m.dtype)) for m in mappings
        )
        self.mapping_list = mappings

    def _build_mapping_list(self) -> list[Array]:
        """Map common type IDs to the current type IDs of every submodel."""
        common_type_map = set(self.type_map)
        mapping_list = []
        err_msg = []
        for model in self.models:
            submodel_type_map = model.get_type_map()
            if not common_type_map.issubset(set(submodel_type_map)):
                missing_types = [
                    atom_type
                    for atom_type in self.type_map
                    if atom_type not in submodel_type_map
                ]
                err_msg.append(
                    f"type_map {self.type_map} contains types {missing_types} "
                    f"not supported by submodel type_map {submodel_type_map}"
                )
                # remap_atype assumes every common type exists in the submodel.
                # Defer the combined validation error instead of leaking KeyError.
                continue
            mapping_list.append(self.remap_atype(submodel_type_map, self.type_map))
        if err_msg:
            raise ValueError("\n".join(err_msg))
        return mapping_list

    def mixed_types(self) -> bool:
        """If true, the model
        1. assumes total number of atoms aligned across frames;
        2. uses a neighbor list that does not distinguish different atomic types.

        If false, the model
        1. assumes total number of atoms of each atom type aligned across frames;
        2. uses a neighbor list that distinguishes different atomic types.

        """
        return True

    def has_message_passing(self) -> bool:
        """Returns whether the atomic model has message passing."""
        return any(model.has_message_passing() for model in self.models)

    def observe_contacts(self, graph: Any, atype: Array) -> None:
        """Record only contacts visible to each child."""
        for index, model in enumerate(self.models):
            child_types = self._child_types(index, atype)
            model.observe_contacts(
                apply_pair_exclusion(graph, child_types, model.pair_excl), child_types
            )

    def has_message_passing_across_ranks(self) -> bool:
        """ANY child needing the exchange makes the composition need it."""
        return any(m.has_message_passing_across_ranks() for m in self.models)

    def supports_edge_parallel(self) -> bool:
        """EVERY child must tolerate decomposition; one veto vetoes all."""
        return all(m.supports_edge_parallel() for m in self.models)

    def uses_compact_edge_pairs(self) -> bool:
        """The export guard fires if ANY child emits compact pairs."""
        return any(m.uses_compact_edge_pairs() for m in self.models)

    def graph_edge_dtype(self) -> str:
        """One shared edge tensor: float32 only if EVERY child accepts it."""
        dtypes = {m.graph_edge_dtype() for m in self.models}
        return "float32" if dtypes == {"float32"} else "float64"

    def supports_graph_export(self) -> bool:
        """All children trace into one artifact; each must be exportable."""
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

    def get_type_map(self) -> list[str]:
        """Get the type map."""
        return self.type_map

    def fold_vacuum_reference(self) -> None:
        """Fold the vacuum reference of every sub-model into its bias."""
        for model in self.models:
            model.fold_vacuum_reference()

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        super().change_type_map(
            type_map=type_map, model_with_new_type_stat=model_with_new_type_stat
        )
        for ii, model in enumerate(self.models):
            model.change_type_map(
                type_map=type_map,
                model_with_new_type_stat=model_with_new_type_stat.models[ii]
                if model_with_new_type_stat is not None
                else None,
            )
        # Submodels may reorder existing species or add new ones.
        self._rebuild_mapping_state()

    def get_model_rcuts(self) -> list[float]:
        """Get the cut-off radius for each individual models."""
        return [model.get_rcut() for model in self.models]

    def get_sel(self) -> list[int]:
        return [max([model.get_nsel() for model in self.models])]

    def set_case_embd(self, case_idx: int) -> None:
        """
        Set the case embedding of this atomic model by the given case_idx,
        typically concatenated with the output of the descriptor and fed into the fitting net.
        """
        for model in self.models:
            model.set_case_embd(case_idx)

    def get_model_nsels(self) -> list[int]:
        """Get the processed sels for each individual models. Not distinguishing types."""
        return [model.get_nsel() for model in self.models]

    def _sort_rcuts_sels(self) -> tuple[list[float], list[int]]:
        # sort the pair of rcut and sels in ascending order, first based on sel, then on rcut.
        zipped = sorted(
            zip(self.get_model_rcuts(), self.get_model_nsels(), strict=True),
            key=lambda x: (x[1], x[0]),
        )
        return [p[0] for p in zipped], [p[1] for p in zipped]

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
        """Compress model.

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
        self.check_compression_features()
        for model in self.models:
            model.enable_compression(
                min_nbor_dist,
                table_extrapolate,
                table_stride_1,
                table_stride_2,
                check_frequency,
            )

    def compression_needs_min_nbor_dist(self) -> bool:
        """Required as soon as ANY child consumes it.

        The statistic is measured once and handed to every child, so a single
        child that tabulates from the shortest observed distance keeps the
        neighbor-statistics pass for the whole composition.
        """
        return any(m.compression_needs_min_nbor_dist() for m in self.models)

    def requires_full_neighbor_list(self) -> bool:
        """Retain every neighbor if any child requires the complete graph."""
        return any(model.requires_full_neighbor_list() for model in self.models)

    def uses_graph_lower(self) -> bool:
        """All children must select the same full neighborhood."""
        return all(m.uses_graph_lower() for m in self.models)

    def supports_graph_lower(self) -> bool:
        """Every child must be able to evaluate the full neighborhood."""
        return all(m.supports_graph_lower() for m in self.models)

    def min_frame_size(self) -> int:
        """Smallest supported number of real atoms in a frame."""
        return max(model.min_frame_size() for model in self.models)

    def requires_complete_frames(self) -> bool:
        """Preserve molecular coordinates alongside local neighborhoods."""
        return any(model.requires_complete_frames() for model in self.models)

    @property
    def uses_neighbor_slots(self) -> bool:
        """Molecular compositions rank only the terms that consume local edges."""
        if self.requires_complete_frames():
            return any(needs_ranked_view(model) for model in self.models)
        return any(model.uses_neighbor_slots for model in self.models)

    def supports_ranked_graph(self) -> bool:
        """Every local term must accept a prefix of the parent's ranked edges."""
        local = [model for model in self.models if needs_ranked_view(model)]
        return bool(local) and all(model.supports_ranked_graph() for model in local)

    def ranked_edge_precision(self) -> str | None:
        """Share one working precision or retain endpoints for distinct precisions."""
        precisions = {
            model.ranked_edge_precision()
            for model in self.models
            if needs_ranked_view(model)
        }
        return precisions.pop() if len(precisions) == 1 else None

    def uses_multihop_geometry(self) -> bool:
        """The atomic virial must include message paths of every term."""
        return any(model.uses_multihop_geometry() for model in self.models)

    def fused_decomposition(self) -> "tuple[Any, Any] | None":
        """Merge the children's parts when the composition is their plain sum.

        A fused pipeline evaluates one learned model plus at most one pair
        potential on the parent's node axis, under the parent's masks and
        output bias. That describes this composition only with ``"sum"``
        weights, shared type maps, and children that carry no exclusion of
        their own; a bridged ``[learned, inner_potential]`` pair qualifies.
        The analytical child contributes no output bias to the pipeline,
        because its output statistics are never computed and remain zero.
        """
        if self.weights != "sum" or not all(self._identity_mappings):
            return None
        radius = self.get_rcut()
        parts = [model.fused_decomposition() for model in self.models]
        if any(part is None for part in parts) or any(
            model.get_rcut() != radius
            or model.atom_excl is not None
            or model.pair_excl is not None
            for model in self.models
        ):
            return None
        learned = [part[0] for part in parts if part[0] is not None]
        potentials = [part[1] for part in parts if part[1] is not None]
        if len(learned) != 1 or len(potentials) > 1:
            return None
        return learned[0], potentials[0] if potentials else None

    def compute_fitting_input_stats(
        self, sampled_func: Callable[[], list[dict]]
    ) -> None:
        """Recompute the input statistics of every learned sub-model's fitting net.

        Analytical and tabulated sub-models carry no fitting net and are left
        alone.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different data systems.
        """
        for model in self.models:
            if isinstance(model, DPAtomicModel):
                model.fitting_net.compute_input_stats(sampled_func)
                if model.long_range is not None:
                    model.long_range.compute_input_stats(sampled_func)

    def supports_native_spin(self) -> bool:
        """Spin-capable when ANY child consumes the spin input.

        Unlike :meth:`uses_graph_lower` (every child must run on the shared
        graph), spin only has to reach ONE consumer: analytical terms accept
        and ignore it, so a composition of a spin-aware learned model with a
        ZBL term is a valid native-spin model.  With no consumer at all the
        magnetic force would be identically zero, which is not a spin model.
        """
        return any(m.supports_native_spin() for m in self.models)

    @property
    def requires_global_count(self) -> bool:
        """A shared graph supplies the counts required by any term."""
        return any(model.requires_global_count for model in self.models)

    def has_long_range(self) -> bool:
        """ANY child carrying a long-range module makes the composition carry one."""
        return any(m.has_long_range() for m in self.models)

    def required_topologies(self) -> tuple[str, ...]:
        """Every topology a child reads, each named once."""
        return tuple(
            dict.fromkeys(
                name for model in self.models for name in model.required_topologies()
            )
        )

    def topology_params(self) -> dict[str, dict[str, Any]]:
        """The build parameters of the topologies of the sub-models.

        At most one sub-model declares a reciprocal-space topology, the only
        kind with build parameters, so that the parameters of every topology
        come from one sub-model.
        """
        params: dict[str, dict[str, Any]] = {}
        for model in self.models:
            params.update(model.topology_params())
        return params

    def constant_weights(self) -> list[float] | None:
        """Return constant per-child weights, or ``None`` when weights vary with geometry."""
        nmodels = len(self.models)
        if self.weights == "sum":
            return [1.0] * nmodels
        if self.weights == "mean":
            return [1.0 / nmodels] * nmodels
        if isinstance(self.weights, list):
            return [float(w) for w in self.weights]
        return None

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
        prefix is shared by terms of equal width, radius and precision. Child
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
                limit = model.get_nsel()
                precision = model.ranked_edge_precision()
                key = (limit, radius, precision)
                if key not in ranked:
                    ranked[key] = ranked_graph_view(
                        graph, limit, precision=precision, rcut=radius
                    )
                child_graph = ranked[key]
            types = self._child_types(index, atype)
            child_graph = apply_pair_exclusion(child_graph, types, model.pair_excl)
            inputs.append((child_graph, types))
        return inputs

    def _constant_weight_arrays(self, coordinates: Array) -> list[Array]:
        """Broadcast coefficients in coordinate precision over the atomic axes."""
        weights = self.constant_weights()
        if weights is None:
            raise ValueError("Expected 'sum', 'mean' or a weight for each energy term.")
        xp = array_api_compat.array_namespace(coordinates)
        device = array_api_compat.device(coordinates)
        shape = (1,) * coordinates.ndim
        return [
            xp.full(shape, weight, dtype=coordinates.dtype, device=device)
            for weight in weights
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
        """Graph-route linear combination on the flat node axis.

        A single backward pass through the shared geometry differentiates
        the child energies and any distance-dependent mixing weights.

        Parameters
        ----------
        graph
            neighbor graph for the local atoms (ghost-free).
        atype
            flat local atom types. N
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. N x nda
        charge_spin
            frame-level conditioning, forwarded to every child (children
            gate it on their own capabilities).
        spin
            flat (N, 3) per-node spin, forwarded to every child.
        comm_dict
            MPI communication metadata, forwarded to every child.
        topologies
            the topologies of :meth:`required_topologies`, forwarded to every
            child.
        node_mask
            flat mask of the nodes whose outputs count, forwarded to every
            child, which combines it with its own exclusions.

        Returns
        -------
        dict
            ``{"energy": (N, 1)}`` -- the weighted sum of the children's
            per-atom energies.
        """
        inputs = self._child_inputs(graph, atype, range(len(self.models)))
        # Full-neighborhood models accumulate each term in its native
        # precision. Ranked models combine promoted terms with weights
        # defined at the precision of the input coordinates.
        full = graph.selection is None and graph.coord is None
        constants = self.constant_weights() if full else None
        energy = None
        terms = []
        for index, (child_graph, types) in enumerate(inputs):
            model = self.models[index]
            ret = model.forward_common_atomic_graph(
                child_graph,
                types,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin,
                spin=spin,
                comm_dict=comm_dict,
                topologies=topologies,
                node_mask=node_mask,
            )
            if constants is None:
                terms.append(ret["energy"])
            else:
                contrib = ret["energy"] * constants[index]
                energy = contrib if energy is None else energy + contrib
        if constants is None:
            energy = self._weighted_sum(terms, self._graph_weights(inputs))
        return {"energy": energy}

    def _embedding_child(self) -> tuple[int, DPAtomicModel]:
        """Select the descriptor that supplies this composition's embeddings."""
        for index, model in enumerate(self.models):
            if isinstance(model, DPAtomicModel):
                return index, model
        raise NotImplementedError(
            "this linear model has no descriptor-fitting child, so it provides "
            "no embedding."
        )

    def get_embedding_spec(self, xp: Any, edge_dtype: Any) -> tuple[int, Any]:
        """Use the same learned child for the buffer and its contents."""
        _, child = self._embedding_child()
        return child.get_embedding_spec(xp, edge_dtype, ranked=self.uses_neighbor_slots)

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
        """Embeddings of the first descriptor-fitting child of the composition.

        The learned term receives its own type order and neighborhood and
        counts nodes under both the composition's mask and its own mask.

        Parameters
        ----------
        graph
            neighbor graph for the local atoms (ghost-free).
        atype
            flat local atom types, clamped to valid types. N
        node_mask
            flat mask of the nodes the composition counts. N
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. N x nda
        charge_spin
            frame-level conditioning, forwarded to the child.
        output
            The node descriptor, the last hidden fitting activation
            (``"atomic_feature"``), or ``"all"`` including their frame sum.

        Returns
        -------
        dict[str, Array]
            The embeddings of the child, see
            :meth:`~deepmd.dpmodel.atomic_model.base_atomic_model.BaseAtomicModel.forward_common_embedding_graph`.

        Raises
        ------
        NotImplementedError
            When no child is a descriptor-fitting model.
        """
        index, child = self._embedding_child()
        child_graph, types = self._child_inputs(graph, atype, [index])[0]
        return child.forward_common_embedding_graph(
            child_graph,
            types,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            output=output,
            node_mask=node_mask,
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
        """Return atomic prediction.

        Parameters
        ----------
        extended_coord
            coordinates in extended region, (nframes, nall * 3)
        extended_atype
            atomic type in extended region, (nframes, nall)
        nlist
            neighbor list, (nframes, nloc, nsel).
        mapping
            Mapping of extended indices to local indices.
        fparam
            frame parameter. (nframes, ndf)
        aparam
            atomic parameter. (nframes, nloc, nda)
        comm_dict
            MPI communication metadata. Forwarded to each sub-model so GNN
            sub-descriptors can perform parallel ghost exchange. ``None`` for
            non-parallel inference (default).
        charge_spin
            Frame-level charge and spin conditions.

        Returns
        -------
        result_dict
            the result dict, defined by the fitting net output def.
        """
        self.check_bounded_neighbors()
        xp = array_api_compat.array_namespace(extended_coord, extended_atype, nlist)
        nframes, _nloc, _nnei = nlist.shape
        extended_coord = xp.reshape(extended_coord, (nframes, -1, 3))
        sorted_rcuts, sorted_sels = self._sort_rcuts_sels()
        nlists = build_multiple_neighbor_list(
            extended_coord,
            nlist,
            sorted_rcuts,
            sorted_sels,
        )
        # Child masks use child type IDs. Models with equal cutoffs and widths
        # share the same geometric list but may exclude different pairs.
        child_nlists = []
        ener_list = []
        for index, model in enumerate(self.models):
            child_types = self._child_types(index, extended_atype)
            key = get_multiple_nlist_key(model.get_rcut(), model.get_nsel())
            child_nlist = apply_pair_exclusion_nlist(
                nlists[key], child_types, model.pair_excl
            )
            result = model.forward_common_atomic(
                extended_coord,
                child_types,
                child_nlist,
                mapping,
                fparam,
                aparam,
                comm_dict,
                charge_spin=charge_spin,
            )
            child_nlists.append(child_nlist)
            ener_list.append(result["energy"])
        weights = self._compute_weight(extended_coord, extended_atype, child_nlists)

        return {"energy": self._weighted_sum(ener_list, weights)}

    @staticmethod
    def remap_atype(ori_map: list[str], new_map: list[str]) -> Array:
        """
        This method is used to map the atype from the common type_map to the original type_map of
        indivial AtomicModels.

        Parameters
        ----------
        ori_map : list[str]
            The original type map of an AtomicModel.
        new_map : list[str]
            The common type map of the DPZBLLinearEnergyAtomicModel, created by the `get_type_map` method,
            must be a subset of the ori_map.

        Returns
        -------
        np.ndarray
        """
        type_2_idx = {atp: idx for idx, atp in enumerate(ori_map)}
        # this maps the atype in the new map to the original map
        mapping = np.array([type_2_idx[new_map[idx]] for idx in range(len(new_map))])
        return mapping

    def fitting_output_def(self) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    name="energy",
                    shape=[1],
                    reducible=True,
                    r_differentiable=True,
                    c_differentiable=True,
                )
            ]
        )

    def serialize(self) -> dict:
        dd = super().serialize()
        dd.update(
            {
                "@class": "Model",
                "@version": 3,
                # Portable records use "linear". The training configuration
                # names the same model "linear_ener".
                "type": "linear",
                "models": [model.serialize() for model in self.models],
                "type_map": self.type_map,
                "weights": self.weights,
            }
        )
        return dd

    @classmethod
    def _deserialize_child(cls, data: dict) -> BaseAtomicModel:
        """Restore a child through the backend atomic-model registry."""
        return BaseAtomicModel.get_class_by_type(data["type"]).deserialize(data)

    @classmethod
    def deserialize(cls, data: dict) -> "LinearEnergyAtomicModel":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 2), 3, 2)
        data.pop("@class", None)
        data.pop("type", None)
        if "weights" not in data:
            data["weights"] = "mean"
        models = [cls._deserialize_child(model) for model in data["models"]]
        data["models"] = models
        return super().deserialize(data)

    def child_stat_sampler(
        self, child: BaseAtomicModel, sampler: Callable[[], list[dict]]
    ) -> tuple[Callable[[], list[dict]], list[tuple[int, int]]]:
        """Translate the parent's wrapped samples and mask to the child's types."""
        pairs = self.pair_exclude_types
        if child.get_type_map() == self.type_map:
            return sampler, pairs
        ids = self.remap_atype(child.get_type_map(), self.type_map).tolist()
        return _remap_input_samples(sampler, ids), [(ids[i], ids[j]) for i, j in pairs]

    def compute_or_load_stat(
        self,
        sampled_func: Callable[[], list[dict]],
        stat_file_path: DPPath | None = None,
        compute_or_load_out_stat: bool = True,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """Compute or load the statistics parameters of the model.

        For LinearEnergyAtomicModel, this first computes input stats for each
        sub-model (without output stats), then computes its own output stats.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different data systems.
        stat_file_path
            The path to the stat file.
        compute_or_load_out_stat : bool
            Whether to compute the output statistics.
        """
        parent_path = stat_file_path
        if parent_path is not None:
            parent_path /= " ".join(self.type_map)
        wrapped_sampler = self._make_wrapped_sampler(sampled_func)
        data_types = self._collect_and_set_observed_type(
            wrapped_sampler,
            parent_path,
            preset_observed_type,
            compute_or_load_out_stat,
        )

        for md in self.models:
            child_sampler, pairs = self.child_stat_sampler(md, wrapped_sampler)
            md.compute_or_load_stat(
                child_sampler,
                pair_exclusion_stat_path(
                    stat_file_path, [*pairs, *md.get_pair_exclude_types()]
                ),
                compute_or_load_out_stat=False,
                preset_observed_type=self.observed_type,
            )

        if compute_or_load_out_stat:
            self.compute_or_load_out_stat(
                wrapped_sampler, parent_path, data_types=data_types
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
        """Get the number (dimension) of frame parameters of this atomic model.

        ``max`` is exact here, not a guess: ``__init__`` rejects consumers
        that disagree, so the only other value present is 0 from a
        non-consumer.
        """
        return max([model.get_dim_fparam() for model in self.models])

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this atomic model.

        ``max`` is exact for the same reason as :meth:`get_dim_fparam`.
        """
        return max([model.get_dim_aparam() for model in self.models])

    # --- conditioning-input capabilities owned by the children -----------
    # A composition must FORWARD every capability its children own, exactly
    # like get_dim_fparam/get_dim_aparam above.  Falling through to
    # BaseAtomicModel's False/0 is silently wrong: eager forward still
    # conditions on the input (the learned child consumes it), but the
    # freeze reads these accessors, so a 0 here drops the charge_spin slot
    # from the exported ABI and from the metadata the C++ feeder uses --
    # the artifact then disagrees with its own eager model.

    def has_chg_spin_ebd(self) -> bool:
        """Whether ANY child consumes the frame-level charge/spin FiLM input."""
        return any(model.has_chg_spin_ebd() for model in self.models)

    def get_intensive(self) -> bool:
        """Whether the composed property is intensive.

        All children agree by construction (validated in ``__init__``).
        """
        return self.models[0].get_intensive() if self.models else False

    def get_compute_stats_distinguish_types(self) -> bool:
        """Needed if ANY child needs them; the stricter rule is safe for
        children that do not distinguish types.
        """
        return any(model.get_compute_stats_distinguish_types() for model in self.models)

    def get_dim_chg_spin(self) -> int:
        """Dimension of the charge_spin input (max over children, like fparam)."""
        return max([model.get_dim_chg_spin() for model in self.models])

    @staticmethod
    def _agreed_default(
        actives: "list[BaseAtomicModel]",
        has: "Callable[[BaseAtomicModel], bool]",
        get: "Callable[[BaseAtomicModel], Any]",
    ) -> "tuple[bool, Any]":
        """Shared default of the ACTIVE children, or none if they disagree.

        The composition exposes ONE external tensor to all children, so a
        parent default is only meaningful when every active consumer would
        have used the same value anyway. Otherwise omitting the input must
        stay omitted, letting each child apply its own default, rather than
        silently broadcasting one child's value to the others.

        Children without the conditioning (e.g. an analytical bridging term)
        are excluded by the caller, so a learned model composed with ZBL still
        inherits the learned default.
        """
        if not actives or not all(has(m) for m in actives):
            return False, None
        values = [np.asarray(get(m), dtype=float).reshape(-1) for m in actives]
        first = values[0]
        if any(v.shape != first.shape or not np.allclose(v, first) for v in values[1:]):
            return False, None
        return True, get(actives[0])

    def _chg_spin_consumers(self) -> list:
        """Children conditioned on ``charge_spin``.

        A compressed child carries its condition folded into frozen tables and
        reads no input, yet it keeps the default that those tables hold.
        """
        return [m for m in self.models if m.has_chg_spin_ebd()]

    def _fparam_consumers(self) -> list:
        """Children that actually consume ``fparam``."""
        return [m for m in self.models if m.get_dim_fparam() > 0]

    def get_default_chg_spin(self) -> "Array | None":
        """The shared default charge/spin conditions, if the children agree."""
        return self._agreed_default(
            self._chg_spin_consumers(),
            lambda m: m.get_default_chg_spin() is not None,
            lambda m: m.get_default_chg_spin(),
        )[1]

    def has_default_fparam(self) -> bool:
        """Whether every active child shares one default frame parameter."""
        return self._agreed_default(
            self._fparam_consumers(),
            lambda m: m.has_default_fparam(),
            lambda m: m.get_default_fparam(),
        )[0]

    def get_default_fparam(self) -> "list[float] | None":
        """The shared default frame parameters, if the children agree."""
        return self._agreed_default(
            self._fparam_consumers(),
            lambda m: m.has_default_fparam(),
            lambda m: m.get_default_fparam(),
        )[1]

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        if any(model.get_sel_type() == [] for model in self.models):
            return []
        # join all the selected types
        return list(set().union(*[model.get_sel_type() for model in self.models]))

    def is_aparam_nall(self) -> bool:
        """Check whether the shape of atomic parameters is (nframes, nall, ndim).

        If False, the shape is (nframes, nloc, ndim).
        """
        return False


@BaseAtomicModel.register("zbl")
class DPZBLLinearEnergyAtomicModel(LinearEnergyAtomicModel):
    """Model linearly combine a list of AtomicModels.

    Parameters
    ----------
    dp_model
        The DPAtomicModel being combined.
    zbl_model
        The PairTable model being combined.
    sw_rmin
        The lower boundary of the interpolation between short-range tabulated interaction and DP.
    sw_rmax
        The upper boundary of the interpolation between short-range tabulated interaction and DP.
    type_map
        Mapping atom type to the name (str) of the type.
        For example `type_map[1]` gives the name of the type 1.
    smin_alpha
        The short-range tabulated interaction will be switched according to the distance of the nearest neighbor.
        This distance is calculated by softmin.
    """

    def __init__(
        self,
        dp_model: DPAtomicModel,
        zbl_model: PairTabAtomicModel,
        sw_rmin: float,
        sw_rmax: float,
        type_map: list[str],
        smin_alpha: float | None = 0.1,
        **kwargs: Any,
    ) -> None:
        models = [dp_model, zbl_model]
        kwargs["models"] = models
        kwargs["type_map"] = type_map
        super().__init__(**kwargs)

        self.sw_rmin = sw_rmin
        self.sw_rmax = sw_rmax
        self.smin_alpha = smin_alpha

    def serialize(self) -> dict:
        dd = super().serialize()
        dd.update(
            {
                "@class": "Model",
                "@version": 2,
                "type": "zbl",
                "sw_rmin": self.sw_rmin,
                "sw_rmax": self.sw_rmax,
                "smin_alpha": self.smin_alpha,
            }
        )
        return dd

    @classmethod
    def deserialize(cls, data: Any) -> "DPZBLLinearEnergyAtomicModel":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 2, 2)
        models = [cls._deserialize_child(model) for model in data["models"]]
        data["dp_model"], data["zbl_model"] = models[0], models[1]
        data.pop("@class", None)
        data.pop("type", None)
        return super().deserialize(data)

    def set_case_embd(self, case_idx: int) -> None:
        """
        Set the case embedding of this atomic model by the given case_idx,
        typically concatenated with the output of the descriptor and fed into the fitting net.
        """
        # only set case_idx for dpmodel
        self.models[0].set_case_embd(case_idx)

    def constant_weights(self) -> list[float] | None:
        """Distance-switched ZBL interpolation weights depend on local geometry."""
        return None

    def _switch_index(self) -> int:
        """Use the wider child neighborhood, favoring the table for equal widths."""
        return 1 if self.models[1].get_nsel() >= self.models[0].get_nsel() else 0

    def _switch_coefficient(self, sigma: Array) -> Array:
        """Evaluate the ZBL fraction, retaining only DP for empty environments."""
        xp = array_api_compat.array_namespace(sigma)
        weight = compute_smooth_weight(sigma, self.sw_rmin, self.sw_rmax)
        # A narrow interval can lose precision in (rmax - rmin) at the
        # clipped upper endpoint. Enforce both branches in distance space.
        weight = xp.where(sigma <= self.sw_rmin, xp.ones_like(weight), weight)
        active = (sigma != 0) & (sigma < self.sw_rmax)
        return xp.where(active, weight, xp.zeros_like(weight))

    def _graph_weights(self, inputs: list[tuple[NeighborGraph, Array]]) -> list[Array]:
        """Differentiate the switch through distances in coordinate precision."""
        graph, types = inputs[self._switch_index()]
        dst = graph.edge_index[1, :]
        vectors = graph.edge_vec
        if graph.selection is not None and graph.selection.displacements is not None:
            vectors = graph.selection.displacements
        distance = pair_distances(vectors)
        n_nodes = types.shape[0]
        probability = segment_softmax(
            -distance / self.smin_alpha, dst, n_nodes, mask=graph.edge_mask
        )
        sigma = segment_sum(distance * probability, dst, n_nodes)
        weight = self._switch_coefficient(sigma)[:, None]
        return [1 - weight, weight]

    def _compute_weight(
        self,
        extended_coord: Array,
        extended_atype: Array,
        nlists_: list[Array],
    ) -> list[Array]:
        """Return the two interpolation weights with shape (nframes, nloc, 1)."""
        xp = array_api_compat.array_namespace(extended_coord, extended_atype)
        nlist = nlists_[self._switch_index()]
        valid = nlist >= 0
        distance = PairTabAtomicModel._get_pairwise_dist(
            extended_coord, xp.maximum(nlist, xp.zeros_like(nlist))
        )
        # Shift before exponentiation even for a single very distant neighbor.
        # Empty rows require finite logits and contribute zero distance.
        distance = xp.where(valid, distance, xp.zeros_like(distance))
        if self.get_nsel() > 0:
            logits = xp.where(valid, -distance / self.smin_alpha, -xp.inf)
            logits = xp.where(xp.any(valid, axis=-1, keepdims=True), logits, 0.0)
            distance = distance * xp_softmax(logits)
        sigma = xp.sum(distance, axis=-1)
        coefficient = self._switch_coefficient(sigma)
        self.zbl_weight = coefficient
        weight = coefficient[..., None]
        return [1 - weight, weight]
