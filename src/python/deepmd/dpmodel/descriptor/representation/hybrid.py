# SPDX-License-Identifier: LGPL-3.0-or-later
import math
from collections.abc import (
    Callable,
    Iterator,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Self,
)

import array_api_compat
import numpy as np
from torch.nn import (
    ModuleList,
)

from deepmd.dpmodel.conditions.charge_state import (
    require_calibration_charge_spin,
    resolve_composition_charge_spin,
)
from deepmd.dpmodel.conditions.inputs import (
    collect_folded_charge_states,
    common_default,
)
from deepmd.dpmodel.definition.names import (
    canonical_descriptor_type,
)
from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
    check_saved_indices,
)
from deepmd.dpmodel.descriptor.representation.features import (
    GraphFeatures,
    TypeEmbedding,
)
from deepmd.dpmodel.neighbor.local.capacity import (
    CapacityResolver,
    slot_layout,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.ownership import (
    RowExchange,
)
from deepmd.dpmodel.neighbor.local.selection import (
    full_graph_views,
    needs_ranked_view,
    nlist_distinguish_types,
    ranked_edge_precision,
    ranked_graph_view,
    supports_ranked_neighbors,
)
from deepmd.dpmodel.nn.experts.routing import (
    _ExpertMerge,
)
from deepmd.dpmodel.nn.state.module import (
    buffer_list,
)
from deepmd.dpmodel.stats.env_mat import (
    ParentNeighborhood,
    compute_group_env_stats,
)
from deepmd.dpmodel.stats.samples import (
    StatCache,
    StatSampler,
)
from deepmd.tensors.array_api import (
    Array,
    xp_take_along_axis,
    xp_take_first_n,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.blocks.normalization import (
        DescriptorOp,
    )
    from deepmd.dpmodel.nn.experts.routing import (
        ExpertCondition,
        ExpertScenario,
    )


class _SlotLayout:
    """Collect the ordered selection rules declared by each descriptor block."""

    def __init__(self) -> None:
        self.blocks: list[tuple[float, list[int]]] = []

    def child(
        self, key: str, index: int | None = None, *, type_map: list[str] | None = None
    ) -> Self:
        return self

    def capacity(
        self,
        config: dict,
        *,
        mixed_type: bool,
        field: str = "sel",
        cutoff: str = "rcut",
    ) -> int | list[int]:
        sel = config[field]
        self.blocks.append((config[cutoff], slot_layout(sel, mixed_type)))
        return sel


def _nlist_distances(coord_ext: Array, nlist: Array) -> Array:
    """Return pairwise distances for every slot in ``nlist``."""
    xp = array_api_compat.array_namespace(coord_ext, nlist)
    nf, nloc, width = nlist.shape
    positions = xp.reshape(coord_ext, (nf, -1, 3))
    centers = xp_take_first_n(positions, 1, nloc)
    indices = xp.reshape(xp.where(nlist >= 0, nlist, 0), (nf, nloc * width, 1))
    images = xp_take_along_axis(
        positions, xp.broadcast_to(indices, (nf, nloc * width, 3)), axis=1
    )
    vectors = xp.reshape(images, (nf, nloc, width, 3)) - centers[:, :, None, :]
    return xp.linalg.vector_norm(vectors, axis=-1)


def _combine_features(features: list[GraphFeatures]) -> GraphFeatures:
    """Concatenate invariants and rotation bases in descriptor order."""
    xp = array_api_compat.array_namespace(features[0].invariant)
    rotations = [child.rot_mat for child in features if child.rot_mat is not None]
    site_energy = None
    for child in features:
        if child.site_energy is not None:
            site_energy = (
                child.site_energy
                if site_energy is None
                else site_energy + xp.astype(child.site_energy, site_energy.dtype)
            )
    return GraphFeatures(
        xp.concat([child.invariant for child in features], axis=-1),
        xp.concat(rotations, axis=-2) if rotations else None,
        site_energy,
    )


@BaseDescriptor._register_builtin("hybrid")
class DescrptHybrid(BaseDescriptor):
    r"""Concatenate a list of descriptors to form a new descriptor.

    The hybrid descriptor combines multiple descriptors by concatenation:

    .. math::
        \mathcal{D}^i = [\mathcal{D}^i_1, \mathcal{D}^i_2, ..., \mathcal{D}^i_n],

    where :math:`\mathcal{D}^i_k` is the descriptor computed by the :math:`k`-th
    sub-descriptor for atom :math:`i`.

    The output dimension is the sum of all sub-descriptor dimensions:

    .. math::
        \dim(\mathcal{D}^i) = \sum_{k=1}^{n} \dim(\mathcal{D}^i_k).

    Parameters
    ----------
    list : list[BaseDescriptor | dict[str, Any]]
        Descriptors in output order. Each entry is a configuration dictionary
        or an existing descriptor instance, which is used directly.
    type_map, ntypes
        Defaults for child dictionaries. Explicit child values take precedence.
        All children use the same type indices. Named element orders must
        agree, and children without element names use the shared row order.
    slot_cutoff
        Radius used to fill bounded slots before evaluating the child switch.
        A parent slot carries the neighbor type even outside the child radius.
    """

    manages_amp = True

    def __init__(
        self,
        list: list[BaseDescriptor | dict[str, Any]],
        type_map: list[str] | None = None,
        ntypes: int | None = None,
        *,
        slot_cutoff: Literal["parent", "child"] = "child",
    ) -> None:
        super().__init__()
        if not list:
            raise RuntimeError(
                "cannot build descriptor from an empty list of descriptors."
            )
        children = []
        names = None
        for index, child in enumerate(list):
            if isinstance(child, dict):
                config = child.copy()
                config.setdefault("type_map", type_map)
                config.setdefault("ntypes", ntypes)
                child = BaseDescriptor(**config)
            elif not isinstance(child, BaseDescriptor):
                raise TypeError(
                    f"Hybrid child {index} must be a descriptor or configuration dictionary."
                )
            actual = child.get_ntypes()
            if index == 0:
                expected = actual
            elif actual != expected:
                raise ValueError(
                    f"Hybrid child {index} has {actual} atom types. Expected {expected}."
                )
            order = child.get_type_map()
            if order is not None:
                if names is not None and order != names:
                    raise ValueError(
                        f"Hybrid child {index} has type_map {order}, expected {names}."
                    )
                names = order
            children.append(child)
        self.descrpt_list = ModuleList(children)
        if any(
            getattr(child, "contact_clamp", None) is not None
            for child in self.descrpt_list
        ):
            raise ValueError(
                "A hybrid descriptor cannot update the contact clamp of a child."
            )
        self.requires_global_count = any(
            child.requires_global_count for child in self.descrpt_list
        )
        # Species-specific children share a row of per-type maxima.
        by_type = [
            child.get_sel() for child in self.descrpt_list if not child.mixed_types()
        ]
        self._type_capacities = np.max(by_type, axis=0).tolist() if by_type else []
        if slot_cutoff not in ("parent", "child"):
            raise ValueError(
                f"Expected 'parent' or 'child' for the hybrid slot cutoff, got {slot_cutoff!r}."
            )
        self.slot_cutoff = slot_cutoff
        # A full-neighborhood child cannot use finite slice indices.
        if self.requires_full_neighbors():
            self.slot_cutoff = "child"
            self.nlist_cut_idx = None
            self.sel_no_mixed_types = None
            return
        starts = np.cumsum([0, *self._type_capacities[:-1]]) if by_type else []
        self.sel_no_mixed_types = (
            self._type_capacities if by_type and self.mixed_types() else None
        )
        nlist_cut_idx: list[Array] = []
        for child in self.descrpt_list:
            if child.mixed_types():
                # Mixed children take the distance prefix of their total quota.
                cut_idx = np.arange(child.get_nsel(), dtype=np.int64)
            else:
                cut_idx = np.concatenate(
                    [
                        np.arange(start, start + count, dtype=np.int64)
                        for start, count in zip(starts, child.get_sel(), strict=True)
                    ]
                )
            nlist_cut_idx.append(cut_idx)
        self.nlist_cut_idx = buffer_list(self, nlist_cut_idx)

    @property
    def neutral_requires_global_count(self) -> bool:
        """Retain the global count if any child's reference needs it."""
        return any(child.neutral_requires_global_count for child in self.descrpt_list)

    def requires_full_neighbors(self) -> bool:
        """Retain every neighbor required by any component descriptor."""
        return any(
            descriptor.requires_full_neighbors() for descriptor in self.descrpt_list
        )

    def supports_full_neighbors(self) -> bool:
        """Full neighborhoods are shared only by children requiring every edge."""
        return all(
            child.requires_full_neighbors() and child.supports_full_neighbors()
            for child in self.descrpt_list
        )

    def uses_full_neighbors(self) -> bool:
        """Full neighborhoods are active only when every child requires and uses them."""
        return all(
            child.requires_full_neighbors() and child.uses_full_neighbors()
            for child in self.descrpt_list
        )

    def min_frame_size(self) -> int:
        """Smallest supported number of real atoms in a frame."""
        return max(child.min_frame_size() for child in self.descrpt_list)

    def requires_complete_frames(self) -> bool:
        """Keep molecular coordinates alongside any local neighborhoods."""
        return any(child.requires_complete_frames() for child in self.descrpt_list)

    def supports_ranked_neighbors(self) -> bool:
        """Only children that consume edges need a bounded neighborhood."""
        return supports_ranked_neighbors(self.descrpt_list)

    def ranked_edge_precision(self) -> str | None:
        """Retain the original endpoints when child precisions differ."""
        return ranked_edge_precision(self.descrpt_list)

    def graph_output_dtype(self, xp: Any, edge_dtype: Any) -> Any:
        """Concatenated features follow the interface precision."""
        return get_xp_precision(xp, "global")

    def supports_graph_export(self) -> bool:
        """Each child must be traceable on the shared node axis."""
        return all(child.supports_graph_export() for child in self.descrpt_list)

    def supports_graph_vacuum(self) -> bool:
        """Isolated reference atoms cannot supply complete molecular frames."""
        if self.uses_full_neighbors():
            return all(child.supports_graph_vacuum() for child in self.descrpt_list)
        return self.supports_ranked_neighbors() and not self.requires_complete_frames()

    def type_embeddings(
        self, type_map: tuple[str, ...], path: str
    ) -> dict[str, TypeEmbedding]:
        """Retain each descriptor position, including repeated and nested components."""
        tables = {}
        for index, child in enumerate(self.descrpt_list):
            tables.update(child.type_embeddings(type_map, f"{path}.{index}"))
        return tables

    def iter_leaf_descriptors(self) -> Iterator[BaseDescriptor]:
        for descriptor in self.descrpt_list:
            yield from descriptor.iter_leaf_descriptors()

    def leaf_graphs(
        self, graph: NeighborGraph
    ) -> Iterator[tuple[BaseDescriptor, NeighborGraph]]:
        """Apply each child's slot layout before tracing its response."""
        for child, view in zip(
            self.descrpt_list, self.child_graphs(graph), strict=True
        ):
            yield from child.leaf_graphs(view)

    def has_experts(self) -> bool:
        """Whether any constituent descriptor has MoE."""
        return any(child.has_experts() for child in self.iter_leaf_descriptors())

    def has_expert_router(self) -> bool:
        """Whether any constituent descriptor uses an expert router."""
        return any(child.has_expert_router() for child in self.iter_leaf_descriptors())

    def router_reads_state(self) -> bool:
        """Whether any constituent descriptor routes on the frame electronic state."""
        return any(child.router_reads_state() for child in self.iter_leaf_descriptors())

    def slot_elements(self) -> list[str] | None:
        """Return element slot names when all expert leaves share one slot order."""
        slots: list[str] | None = None
        for child in self.iter_leaf_descriptors():
            child_slots = child.slot_elements()
            if child_slots is None:
                continue
            if slots is None:
                slots = child_slots
            elif child_slots != slots:
                raise ValueError(
                    "Hybrid children have different element slot orders; "
                    "inspect each leaf descriptor instead."
                )
        return slots

    def branch_local_parameters(self) -> list[Any]:
        """Return branch-local parameters across all constituent descriptors."""
        return [
            parameter
            for child in self.iter_leaf_descriptors()
            for parameter in child.branch_local_parameters()
        ]

    def element_banks(self) -> tuple[list[Any], list[int]]:
        """Return element banks when all expert leaves share one slot mapping."""
        banks: list[Any] = []
        slots: list[int] | None = None
        for child in self.iter_leaf_descriptors():
            child_banks, child_slots = child.element_banks()
            if not child_banks:
                continue
            if slots is None:
                slots = child_slots
            elif child_slots != slots:
                raise ValueError(
                    "Hybrid children have different element slot mappings; "
                    "inspect each leaf descriptor instead."
                )
            banks.extend(child_banks)
        return banks, [] if slots is None else slots

    def merge_experts(self, scenario: "ExpertScenario") -> Self:
        """Fold experts in each constituent descriptor for one scenario."""
        if scenario.charge_spin is None and self.router_reads_state():
            scenario = scenario.with_frame_state(self)
        return _ExpertMerge(scenario)(self)

    def _merge_expert_children(self, merge: _ExpertMerge) -> Self:
        merged = [merge(child) for child in self.descrpt_list]
        return type(self)(list=merged, slot_cutoff=self.slot_cutoff)

    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        return max(descrpt.get_rcut() for descrpt in self.descrpt_list)

    @property
    def block_rcut(self) -> tuple[float, ...]:
        """Radii applied to the slots before each child evaluates its switch.

        A version 1 bounded descriptor slices the parent's selected rows.
        Slots beyond a child's own cutoff can still contribute through their
        normalized channels even when the switch vanishes.
        """
        if self.slot_cutoff == "child":
            return tuple(child.get_rcut() for child in self.descrpt_list)
        return (self.get_rcut(),) * len(self.descrpt_list)

    def get_dim_chg_spin(self) -> int:
        """Returns the dimension of charge_spin input (0 if not supported)."""
        return max(
            (descrpt.get_dim_chg_spin() for descrpt in self.descrpt_list), default=0
        )

    def has_chg_spin_ebd(self) -> bool:
        """Returns whether any sub-descriptor carries a charge/spin condition."""
        return any(descrpt.has_chg_spin_ebd() for descrpt in self.descrpt_list)

    def supports_charge_spin(self) -> bool:
        """Whether any child consumes the frame charge and spin multiplicity."""
        return any(child.supports_charge_spin() for child in self.descrpt_list)

    def calibration_uses_charge_spin(self) -> bool:
        """Whether any child reads charge_spin during input calibration."""
        return any(child.calibration_uses_charge_spin() for child in self.descrpt_list)

    def set_reference_charge_spin(self, conditions: Any) -> None:
        """Forward the reference condition to every sub-descriptor."""
        for descrpt in self.descrpt_list:
            descrpt.set_reference_charge_spin(conditions)

    def has_additive_energy(self) -> bool:
        """Return whether any sub-descriptor emits an additive site energy."""
        return any(descrpt.has_additive_energy() for descrpt in self.descrpt_list)

    def has_onsite_spin_energy(self) -> bool:
        """Return whether any sub-descriptor emits an additive on-site spin energy."""
        return any(descrpt.has_onsite_spin_energy() for descrpt in self.descrpt_list)

    def onsite_spin_energy(self, spin: Array, atype: Array) -> Array | None:
        """Aggregate additive on-site spin energies across sub-descriptors."""
        xp = array_api_compat.array_namespace(spin, atype)
        total = None
        for descrpt in self.descrpt_list:
            if not descrpt.has_onsite_spin_energy():
                continue
            child_e = descrpt.onsite_spin_energy(spin, atype)
            if child_e is not None:
                total = (
                    child_e
                    if total is None
                    else total + xp.astype(child_e, total.dtype)
                )
        return total

    def get_default_chg_spin(self) -> list[float] | None:
        """Return the common default across children carrying charge and spin conditions.

        Includes defaults folded into compressed tables so runtime and folded
        children cannot silently disagree on the fallback condition.
        """
        return common_default(
            child.get_default_chg_spin()
            for child in self.descrpt_list
            if child.has_chg_spin_ebd()
        )

    def folded_charge_states(self) -> tuple[tuple[float, ...] | None, ...]:
        """Collect distinct electronic states baked into compressed children."""
        return collect_folded_charge_states(self.descrpt_list)

    def _resolve_charge_spin(
        self, charge_spin: Array | None, nf: int, ref: Array
    ) -> Array | None:
        """Resolve one shared frame condition across runtime and folded children."""
        return resolve_composition_charge_spin(self, charge_spin, nf, ref)

    def get_rcut_smth(self) -> float:
        """Return the earliest smoothing radius. Each child applies its own cutoff."""
        return min(child.get_rcut_smth() for child in self.descrpt_list)

    def get_sel(self) -> list[int]:
        """Return the widest mixed row or the largest capacity for each species."""
        if self.mixed_types():
            return [max(child.get_nsel() for child in self.descrpt_list)]
        return self._type_capacities.copy()

    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return self.descrpt_list[0].get_ntypes()

    def get_type_map(self) -> list[str] | None:
        """Return the shared element order if a child supplies names."""
        for child in self.descrpt_list:
            names = child.get_type_map()
            if names is not None:
                return names
        return None

    def get_dim_out(self) -> int:
        """Returns the output dimension."""
        return sum(child.get_dim_out() for child in self.descrpt_list)

    def get_dim_emb(self) -> int:
        """Return the total number of child embedding channels."""
        return sum(child.get_dim_emb() for child in self.descrpt_list)

    def get_rotation_dim(self) -> int:
        """Return the total width of the child rotation matrices."""
        return sum(child.get_rotation_dim() for child in self.descrpt_list)

    def mixed_types(self) -> bool:
        """A mixed child requires the parent row to mix all atom types."""
        return any(descrpt.mixed_types() for descrpt in self.descrpt_list)

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor has message passing."""
        return any(descrpt.has_message_passing() for descrpt in self.descrpt_list)

    def uses_multihop_geometry(self) -> bool:
        """Whether any child depends on edges of another center."""
        return any(child.uses_multihop_geometry() for child in self.descrpt_list)

    def has_message_passing_across_ranks(self) -> bool:
        """Whether any child exchanges intermediate features across ranks."""
        return any(
            descrpt.has_message_passing_across_ranks() for descrpt in self.descrpt_list
        )

    def supports_edge_parallel(self) -> bool:
        """Whether all children support MPI domain decomposition."""
        return all(descrpt.supports_edge_parallel() for descrpt in self.descrpt_list)

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether external neighbor rows require sorting by distance."""
        return True

    def get_env_protection(self) -> float:
        """Returns the protection of building environment matrix. All descriptors should be the same."""
        all_protection = [descrpt.get_env_protection() for descrpt in self.descrpt_list]
        same_as_0 = [math.isclose(ii, all_protection[0]) for ii in all_protection]
        if not all(same_as_0):
            raise ValueError(
                "Hybrid descriptor requires the same environment matrix protection for all descriptors. Found differing values."
            )
        return all_protection[0]

    def _type_transfers(
        self, type_map: list[str], source: Self | None
    ) -> list[tuple[BaseDescriptor, BaseDescriptor | None]]:
        """Pair each component with its source before any child changes."""
        children = self.descrpt_list
        sources = source.descrpt_list if source is not None else [None] * len(children)
        pairs = list(zip(children, sources, strict=True))
        for child, other in pairs:
            child.validate_type_map(type_map, other)
        return pairs

    def validate_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Check every child's type and statistics constraints."""
        self._type_transfers(type_map, model_with_new_type_stat)

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any = None
    ) -> None:
        """Remap every child using its corresponding source statistics."""
        for child, source in self._type_transfers(type_map, model_with_new_type_stat):
            child.change_type_map(type_map, source)

    def _collect_stat_targets(
        self, selection: ParentNeighborhood
    ) -> tuple[list[tuple["DescriptorOp", ParentNeighborhood]], list[BaseDescriptor]]:
        """Partition bounded children into shared-graph blocks and independent descriptors."""
        radii = self.block_rcut
        parent_rcut = max(radii)
        targets: list[tuple[DescriptorOp, ParentNeighborhood]] = []
        others: list[BaseDescriptor] = []
        for child, radius in zip(self.descrpt_list, radii, strict=True):
            if not needs_ranked_view(child):
                others.append(child)
                continue
            child_selection = selection.child_view(
                child.get_nsel(),
                prefix=child.mixed_types(),
                rcut=radius if radius < parent_rcut else None,
            )
            if isinstance(child, DescrptHybrid) and not child.requires_full_neighbors():
                sub_targets, sub_others = child._collect_stat_targets(child_selection)
                targets.extend(sub_targets)
                others.extend(sub_others)
                continue
            child_targets = child._env_stat_targets(child_selection)
            if child_targets is None:
                others.append(child)
            else:
                targets.extend(child_targets)
        return targets, others

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: StatCache | None = None,
    ) -> None:
        """Update child statistics using the hybrid's shared neighborhood rules."""
        if self.calibration_uses_charge_spin():
            merged = require_calibration_charge_spin(self, merged)
        if self.requires_full_neighbors():
            for descrpt in self.descrpt_list:
                descrpt.compute_input_stats(merged, path)
            return
        root = (
            merged.selection
            if isinstance(merged, StatSampler) and merged.selection is not None
            else ParentNeighborhood(
                rcut=self.get_rcut(),
                limit=self.get_nsel(),
                preserve_holes=not self.need_sorted_nlist_for_lower(),
                nonperiodic=self.requires_complete_frames(),
            )
        )
        targets, others = self._collect_stat_targets(root)
        if targets:
            compute_group_env_stats(targets, merged, path)
        for descrpt in others:
            descrpt.compute_input_stats(merged, path)

    def set_stat_mean_and_stddev(
        self,
        mean: list[np.ndarray | list[Array]],
        stddev: list[np.ndarray | list[Array]],
    ) -> None:
        """Update mean and stddev for descriptor."""
        for ii, descrpt in enumerate(self.descrpt_list):
            descrpt.set_stat_mean_and_stddev(mean[ii], stddev[ii])

    def get_stat_mean_and_stddev(
        self,
    ) -> tuple[
        list[Array | list[Array]],
        list[Array | list[Array]],
    ]:
        """Get mean and stddev for descriptor."""
        mean_list = []
        stddev_list = []
        for descrpt in self.descrpt_list:
            mean_item, stddev_item = descrpt.get_stat_mean_and_stddev()
            mean_list.append(mean_item)
            stddev_list.append(stddev_item)
        return mean_list, stddev_list

    def compression_needs_min_nbor_dist(self) -> bool:
        """Resolve the distance once if any child needs it to build its tables."""
        return any(
            child.compression_needs_min_nbor_dist() for child in self.descrpt_list
        )

    def compression_components(self) -> Iterator[BaseDescriptor]:
        """Check the composition and each child before binding any table."""
        yield self
        for child in self.descrpt_list:
            yield from child.compression_components()

    def validate_compression(self) -> None:
        """Concatenation permits exact and tabulated child features together."""

    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        comm_dict: RowExchange | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[
        Array,
        Array | None,
        Array | None,
        Array | None,
        Array | None,
    ]:
        """Evaluate the children on their selected slots in descriptor order.

        Each child applies its switch and exclusions to the selected slots
        and receives ``mapping``, ``comm_dict``,
        ``charge_spin`` and any supplied ``fparam``. Negative atom types mark
        padding for children that require complete frames.

        Invariants have shape (nf, nloc, dim_out), with feature widths
        summed across children. Available rotation bases concatenate to
        shape (nf, nloc, rotation_dim, 3) or return None if absent.
        The final three outputs are None.
        """
        if self.nlist_cut_idx is None:
            raise NotImplementedError(
                "Fixed slots can omit required neighbors. A hybrid can use a full "
                "neighbor list only if all children require every neighbor and "
                "use the full graph. Evaluate bounded and full-neighborhood "
                "descriptors separately otherwise."
            )
        xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
        charge_spin = self._resolve_charge_spin(charge_spin, nlist.shape[0], coord_ext)
        features = []
        # Local children index type tables, while molecular children need
        # the padding sentinels to identify all atoms in each frame.
        local_types = (
            xp.where(atype_ext >= 0, atype_ext, 0)
            if self.requires_complete_frames()
            else atype_ext
        )
        radii = self.block_rcut
        nlist_dist = None
        nlists_by_rcut: dict[float, Array] = {max(radii): nlist}
        grouped_by_rcut: dict[float, Array] = {}
        for descrpt, nci, key in zip(
            self.descrpt_list, self.nlist_cut_idx, radii, strict=True
        ):
            child_nlist = nlists_by_rcut.get(key)
            if child_nlist is None:
                if nlist_dist is None:
                    nlist_dist = _nlist_distances(coord_ext, nlist)
                child_nlist = xp.where(nlist_dist <= key, nlist, -1)
                nlists_by_rcut[key] = child_nlist
            # cut the nlist to the correct length
            if self.mixed_types() == descrpt.mixed_types():
                nl = xp.take(child_nlist, nci, axis=2)
            else:
                # mixed_types is True, but descrpt.mixed_types is False
                assert self.sel_no_mixed_types is not None
                grouped = grouped_by_rcut.get(key)
                if grouped is None:
                    grouped = nlist_distinguish_types(
                        child_nlist,
                        atype_ext,
                        self.sel_no_mixed_types,
                    )
                    grouped_by_rcut[key] = grouped
                nl = grouped[:, :, nci]
            kwargs = {"comm_dict": comm_dict}
            if descrpt.get_dim_chg_spin():
                kwargs["charge_spin"] = charge_spin
            if fparam is not None:
                kwargs["fparam"] = fparam
            child_types = (
                atype_ext if descrpt.requires_complete_frames() else local_types
            )
            with descrpt.autocast(descrpt.training):
                invariant, rotation = descrpt(
                    coord_ext, child_types, nl, mapping, **kwargs
                )[:2]
            features.append(GraphFeatures(invariant, rotation))

        combined = _combine_features(features)
        return combined.invariant, combined.rot_mat, None, None, None

    def child_graphs(self, graph: NeighborGraph) -> list[NeighborGraph]:
        """Resolve the physical edge selection and endpoint precision of each child."""
        radii = self.block_rcut
        parent_rcut = max(radii)
        full_views = None
        if self.requires_full_neighbors():
            if graph.selection is not None or not self.uses_full_neighbors():
                raise ValueError(
                    "A full neighbor list cannot be combined with bounded selection."
                )
            full_views = full_graph_views(graph, parent_rcut, radii)
        graphs = []
        views = {}
        for child, radius in zip(self.descrpt_list, radii, strict=True):
            view = graph
            if full_views is not None:
                view = full_views[radius]
            elif needs_ranked_view(child):
                view = ranked_graph_view(
                    graph,
                    child.get_nsel(),
                    precision=child.ranked_edge_precision(),
                    rcut=radius if radius < parent_rcut else None,
                    prefix=child.mixed_types(),
                    views=views,
                )
            graphs.append(view)
        return graphs

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: RowExchange | None = None,
        charge_spin: Array | None = None,
        condition: "ExpertCondition | None" = None,
        children: tuple[Callable, ...] | None = None,
    ) -> GraphFeatures:
        """Evaluate each child on the shared nodes and its own neighborhood.

        Full-neighborhood children share all edges up to each child's cutoff.
        Molecular attention reads the entire frame independently of the
        selection. Mixed children take a prefix of the parent row. Species-specific
        children select their own per-type prefixes from the entire row,
        including neighbors beyond the child's total number of slots.
        Each local child owns its type embedding and applies its switch
        and descriptor exclusions after selection. It receives ``condition``
        when it has experts.
        """
        charge_spin = self._resolve_charge_spin(
            charge_spin, graph.n_node.shape[0], graph.edge_vec
        )
        features = []
        operations = self.descrpt_list if children is None else children
        for child, view, evaluate in zip(
            self.descrpt_list, self.child_graphs(graph), operations, strict=True
        ):
            kwargs: dict[str, Any] = {}
            if child.supports_charge_spin() and child.get_dim_chg_spin():
                kwargs["charge_spin"] = charge_spin
            if condition is not None and child.has_experts():
                kwargs["condition"] = condition
            with child.autocast(child.training):
                output = evaluate(
                    view,
                    atype,
                    type_embedding=child.graph_type_embedding_table(),
                    comm_dict=comm_dict,
                    **kwargs,
                )
            features.append(output)
        return _combine_features(features)

    @classmethod
    def slot_layout(
        cls, config: dict
    ) -> tuple[list[str], list[tuple[float, list[int]]]]:
        """Identify child order, radii and quotas independently of trainability."""
        layout = _SlotLayout()
        cls.update_sel(config, layout)
        children = [
            canonical_descriptor_type(child["type"]) for child in config["list"]
        ]
        return children, layout.blocks

    @classmethod
    def update_sel(cls, config: dict, selector: CapacityResolver) -> dict:
        """Resolve each child with its own cutoff and type grouping."""
        children = [
            BaseDescriptor.resolve_selection(child, selector.child("list", i))
            for i, child in enumerate(config["list"])
        ]
        return {**config, "list": children}

    def serialize(self) -> dict:
        return {
            "@class": "Descriptor",
            "type": "hybrid",
            "@version": 2 if self.slot_cutoff == "child" else 1,
            "list": [descrpt.serialize() for descrpt in self.descrpt_list],
        }

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptHybrid":
        class_name = data.get("@class")
        class_type = data.get("type")
        if class_name != "Descriptor" or class_type != "hybrid":
            raise ValueError(
                f"Expected Descriptor/hybrid, got {class_name!r}/{class_type!r}."
            )
        version = data["@version"]
        check_version_compatibility(version, 2, 1)
        return cls(
            list=[BaseDescriptor.deserialize(ii) for ii in data["list"]],
            slot_cutoff="parent" if version == 1 else "child",
        )

    @property
    def finetune_constants(self) -> tuple[str, ...]:
        """Slot indices follow the target descriptor's ordered quotas."""
        if self.nlist_cut_idx is None:
            return ()
        return tuple(f"nlist_cut_idx.{i}" for i in range(len(self.nlist_cut_idx)))

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # Equal table lengths do not imply equal per-species slot assignments.
        for name in self.finetune_constants:
            check_saved_indices(
                state_dict,
                prefix + name,
                self.get_buffer(name),
                "hybrid descriptor's neighbor quotas",
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _shared_children(
        self, source: "DescrptHybrid", level: int
    ) -> Iterator[tuple[BaseDescriptor, BaseDescriptor]]:
        """Pair child descriptors at corresponding positions in the hierarchy."""
        if type(self) is not type(source):
            raise TypeError("Only descriptors of the same type can share parameters.")
        if level != 0:
            raise NotImplementedError(
                f"Hybrid descriptors support only shared_level=0, got {level}."
            )
        if len(self.descrpt_list) != len(source.descrpt_list):
            raise ValueError(
                "Shared hybrids require the same number of descriptors, "
                f"got {len(self.descrpt_list)} and {len(source.descrpt_list)}."
            )
        return zip(self.descrpt_list, source.descrpt_list, strict=True)

    def validate_sharing(self, source: "DescrptHybrid", level: int) -> None:
        """Validate each child before sampling any task statistics."""
        for child, base in self._shared_children(source, level):
            validate = getattr(child, "validate_sharing", None)
            if validate is not None:
                validate(base, level)

    def bind_calibration_parameters(self, source: "DescrptHybrid") -> None:
        """Use each shared feature map for the corresponding child's calibration."""
        for child, base in self._shared_children(source, 0):
            child.bind_calibration_parameters(base)

    def share_params(
        self,
        base_class: Any,
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Share all child parameters in descriptor order."""
        for child, base in self._shared_children(base_class, shared_level):
            child.share_params(base, shared_level, model_prob=model_prob, resume=resume)
