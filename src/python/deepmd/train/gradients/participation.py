# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind task-local output dependencies to unique model parameters."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from functools import (
    cached_property,
    reduce,
)
from operator import (
    or_,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import torch

from deepmd.dpmodel.composition.evaluation.participation import (
    condition_banks,
    element_banks,
    learned_contributors,
    learned_neighborhoods,
    parameter_paths,
    response_graphs,
)
from deepmd.dpmodel.conditions.charge_state import (
    canonicalize_charge_spin,
    frame_table_indices,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    ProjectedTypeDescriptor,
)
from deepmd.dpmodel.neighbor.local.graph import (
    apply_pair_exclusion,
    frame_id_from_n_node,
)
from deepmd.dpmodel.neighbor.local.selection import (
    mixed_slot_ranks,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    site_indices,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
)
from deepmd.dpmodel.nn.experts.routing import (
    element_frames,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.neighbor.local.virtual_sites import (
        SiteIndex,
    )
    from deepmd.execution.geometry.batch import (
        BatchGraph,
    )


@dataclass(frozen=True)
class _Neighborhood:
    """One learned term and the actual inputs of each descriptor leaf."""

    descriptor: torch.nn.Module
    paired: bool
    graph: NeighborGraph
    types: torch.Tensor
    enabled: torch.Tensor | None
    switches: tuple[tuple[NeighborGraph, torch.Tensor], ...]

    @cached_property
    def leaves(self) -> tuple[tuple[torch.nn.Module, NeighborGraph], ...]:
        return tuple(response_graphs(self.descriptor, self.graph, paired=self.paired))

    @cached_property
    def layers(self) -> tuple[tuple[torch.Tensor, ...] | None, ...]:
        """Share the selected layer masks between forward and reverse traversal."""
        return tuple(
            descriptor.response_layers(child, self.types)
            for descriptor, child in self.leaves
        )


def _reached(index: torch.Tensor, valid: torch.Tensor, size: int) -> torch.Tensor:
    """Collect sites reached by any valid edge, with a sink for masked indices."""
    reached = valid.new_zeros(size + 1)
    reached[index.masked_fill(~valid, -1)] = True
    return reached[:-1]


class _Sites:
    """Map a task's active frames and sites through one padded or packed layout."""

    def __init__(self, types: torch.Tensor, n_node: torch.Tensor | None) -> None:
        self.types = types
        self.pairs: SiteIndex | None = None
        self.magnetic: torch.Tensor | None = None
        self.frames = len(types) if n_node is None else len(n_node)
        self.frame_id = (
            None
            if n_node is None
            else frame_id_from_n_node(n_node, n_total=types.numel())
        )

    @classmethod
    def paired(
        cls,
        batch: BatchGraph,
        scale: torch.Tensor,
        positions: dict[str, torch.Tensor | bool],
    ) -> _Sites:
        """Bind site edges to their physical owners in each complete frame."""
        graph = batch.graph
        layout = cls(batch.atype, graph.n_node)
        pairs = site_indices(graph.n_node // 2, None, batch.atype.numel() // 2)
        layout.pairs = pairs
        if "force_mag" in positions:
            physical = batch.atype[pairs.real]
            moving = (physical >= 0) & (scale[physical] != 0)
            observed = layout.site_mask(positions["force_mag"])
            layout.magnetic = pairs.is_virtual & moving[pairs.owner] & observed
        return layout

    def site_mask(self, mask: torch.Tensor | bool) -> torch.Tensor | bool:
        if self.pairs is None or isinstance(mask, bool) or mask.ndim == 0:
            return mask
        return mask.flatten()[self.pairs.owner]

    def expand(self, frames: torch.Tensor | bool) -> torch.Tensor | bool:
        """Broadcast one selection per frame to its sites."""
        if isinstance(frames, bool) or frames.ndim == 0:
            return frames
        return frames[:, None] if self.frame_id is None else frames[self.frame_id]

    def collapse(self, active: torch.Tensor) -> torch.Tensor:
        """Select every frame with at least one active site."""
        if self.frame_id is None:
            return active.any(dim=1)
        frames = active.new_zeros(self.frames + 1)
        frames[self.frame_id.masked_fill(~active, -1)] = True
        return frames[:-1]

    def restore(self, mask: torch.Tensor, batch: BatchGraph) -> torch.Tensor:
        """Map selected graph centers back to the objective's atom positions."""
        if batch.node_index is None:
            return mask.view_as(self.types)
        restored = self.types.new_zeros(self.types.shape, dtype=torch.bool)
        restored.view(-1)[batch.node_index] = mask
        return restored

    def _partners(
        self, selected: torch.Tensor, exclusions: torch.nn.Module | None
    ) -> torch.Tensor:
        """Find sites with a distinct selected partner without forming all pairs."""
        if exclusions is None:
            if self.frame_id is None:
                count = selected.sum(dim=1, keepdim=True)
            else:
                counts = self.types.new_zeros(self.frames)
                counts.scatter_add_(0, self.frame_id, selected.to(counts.dtype))
                count = counts[self.frame_id]
            return count > selected.long()

        # Count selected partners by frame and element, then discard the
        # site itself only when its diagonal type pair is permitted.
        keep = exclusions.table
        frames = self.frame_id
        if frames is None:
            frames = torch.arange(
                self.frames, dtype=torch.int64, device=self.types.device
            )[:, None]
        index = frames * len(keep) + self.types.masked_fill(~selected, 0)
        counts = self.types.new_zeros(self.frames * len(keep))
        counts.scatter_add_(0, index.flatten(), selected.flatten().to(counts.dtype))
        allowed = (counts.view(self.frames, 1, -1) * keep).sum(dim=2)
        own = selected & keep.diagonal()[self.types].bool()
        return allowed[frames, self.types] > own.long()

    def interaction_centers(
        self,
        interaction: torch.nn.Module,
        exclusions: torch.nn.Module | None,
        centers: torch.Tensor,
        observed: torch.Tensor,
        derivative: torch.Tensor,
    ) -> torch.Tensor:
        """Select both endpoints, including reads through constrained charges."""
        if interaction.required_topologies() != (ALL_PAIRS,):
            return self.expand(self.collapse(observed & centers)) & centers
        endpoints = self._partners(centers, exclusions) & centers
        if interaction._couples_frame():
            # A charge variation at any site affects every interacting pair.
            frames = self.collapse(observed & endpoints) | (
                self.collapse(derivative & centers) & self.collapse(endpoints)
            )
            return self.expand(frames) & centers
        selected = (observed | derivative) & endpoints
        return selected | (self._partners(selected, exclusions) & centers)

    def selections(
        self,
        positions: dict[str, torch.Tensor | bool],
        atomic_outputs: set[str] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Separate value and geometry response dependencies.

        A derivative at one atom can involve energies centered at other
        atoms of the same frame. Atomic observations select their own sites.
        """
        direct = torch.zeros_like(self.types, dtype=torch.bool)
        if atomic_outputs is not None:
            for name, mask in positions.items():
                if name not in atomic_outputs:
                    if isinstance(mask, torch.Tensor) and mask.ndim > 1:
                        mask = mask.flatten(1).any(dim=1)
                    mask = self.expand(mask)
                direct |= mask
            return direct, direct
        direct |= self.expand(positions.get("energy", False))
        direct |= self.site_mask(positions.get("atom_energy", False))
        if self.pairs is not None:
            direct &= ~self.pairs.is_virtual
        responses = torch.zeros_like(direct)
        for name in ("virial", "hessian"):
            responses |= self.expand(positions.get(name, False))
        for name in ("force", "hvp"):
            responses |= self.site_mask(positions.get(name, False))
        if self.pairs is None:
            responses |= positions.get("force_mag", False)
        elif self.magnetic is not None:
            responses |= self.magnetic
        return direct, responses

    def switch_centers(
        self,
        batch: BatchGraph,
        switches: tuple[tuple[NeighborGraph, torch.Tensor], ...],
        responses: torch.Tensor,
        positions: dict[str, torch.Tensor | bool],
    ) -> torch.Tensor:
        """Differentiate coefficients on their own edges, independently of child edges."""
        selected = torch.zeros_like(responses)
        for graph, varying in switches:
            src, dst = graph.edge_index
            if batch.node_index is not None:
                src, dst = batch.node_index[src], batch.node_index[dst]
            incident = graph.edge_mask & self.incident_edges(
                graph, src, dst, responses.flatten(), positions
            )
            reached = responses.new_zeros(responses.numel() + 1)
            reached[dst.masked_fill(~incident, -1)] = True
            selected |= self.restore(varying, batch) & reached[:-1].view_as(responses)
        return selected

    def incident_edges(
        self,
        graph: NeighborGraph,
        src: torch.Tensor,
        dst: torch.Tensor,
        observed: torch.Tensor,
        positions: dict[str, torch.Tensor | bool],
    ) -> torch.Tensor:
        """Select edges whose relative displacement varies under supervision."""
        incident = observed[src] | observed[dst]
        strain = self.expand(positions.get("virial", False))
        if isinstance(strain, torch.Tensor) and strain.ndim:
            strain = strain.expand_as(self.types).flatten()[dst]
        if self.pairs is None:
            return incident & ((src != dst) | strain)

        # Common translation cancels between partners. Only virtual
        # endpoints follow a spin variation, even at zero moment.
        owner = self.pairs.owner
        incident &= owner[src] != owner[dst]
        if self.magnetic is not None:
            incident |= (src != dst) & (self.magnetic[src] | self.magnetic[dst])
        if "virial" in positions:
            # Fixed moments leave only the physical image displacement.
            selection = graph.selection
            assert selection is not None and selection.displacements is not None
            incident |= strain & selection.displacements.ne(0).any(dim=1)
        return incident

    def response_centers(
        self,
        batch: BatchGraph,
        neighborhood: _Neighborhood,
        responses: torch.Tensor,
        positions: dict[str, torch.Tensor | bool],
    ) -> tuple[torch.Tensor, ...]:
        """Propagate derivatives from observed coordinates to affected energy sites.

        An edge reads both endpoints. Each successive message also reads
        the previous features of its source and retains the center residual.
        Magnetic responses can read a local moment without an edge.
        """
        observed = responses.flatten()
        centers = []
        for (_, child), layers in zip(
            neighborhood.leaves, neighborhood.layers, strict=True
        ):
            if layers is None:
                centers.append(
                    self.expand(self.collapse(responses)).expand_as(responses)
                )
                continue
            src, dst = child.edge_index
            if batch.node_index is not None:
                src, dst = batch.node_index[src], batch.node_index[dst]
            incident = self.incident_edges(child, src, dst, observed, positions)
            affected = torch.zeros_like(responses)
            if self.pairs is None:
                affected |= positions.get("force_mag", False)
            affected = affected.flatten()
            for valid in layers:
                active = valid & (incident | affected[src])
                affected |= _reached(dst, active, affected.numel())
            centers.append(affected.view_as(responses))
        return tuple(centers)


class _Selection(NamedTuple):
    """Supervised centers grouped by the part of the energy that reads them."""

    value: torch.Tensor
    response: torch.Tensor
    interaction: torch.Tensor | None
    leaf_responses: tuple[torch.Tensor, ...]


class _Dependencies:
    """Keep value and response paths separate until each term has selected sites."""

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        names = model.atomic_model.get_type_map()
        self.exclusions = model.atomic_model.pair_excl
        self.virtual_scale = (
            model.virtual_scale_mask if model.site_offsets is not None else None
        )
        terms = tuple(learned_contributors(model.atomic_model))
        self.terms = [term for term, _, _ in terms]
        self.variable = any(variable for _, _, variable in terms)
        self.query_type = len(names) - 1 if model.has_grid() else None
        self.width = len(names) + 1
        self.kinds = 3 if any(term.has_long_range() for term in self.terms) else 2
        self.site_count = self.kinds * self.width * len(terms)
        self.count = self.site_count
        self.blocks = {}
        self.centers = {}
        sources: dict[torch.nn.Parameter, set[int]] = {}
        response_parameters = set()
        self.routes = {}
        for index, (term, included, variable) in enumerate(terms):
            for path in parameter_paths(term, included):
                parameter = path.parameter
                if not parameter.requires_grad:
                    continue
                if path.responses or path.interaction or (variable and path.values):
                    response_parameters.add(parameter)
                indices = sources.setdefault(parameter, set())
                if path.block is not None and path.values:
                    leaf, block = path.block
                    blocks = self.blocks.setdefault(index, {}).setdefault(leaf, {})
                    if block not in blocks:
                        blocks[block] = self.count
                        self.count += 1
                    indices.add(blocks[block])
                    continue
                for kind, elements in enumerate(
                    (path.values, path.responses, path.interaction)
                ):
                    if not elements:
                        continue
                    self.routes.setdefault((index, parameter), set()).add(kind)
                    offset = (self.kinds * index + kind) * self.width
                    indices.update(
                        offset + i for i, name in enumerate(names) if name in elements
                    )
            if (
                index in self.blocks
                or term.has_long_range()
                or not included.issuperset(names)
            ):
                self.centers[index] = torch.tensor(
                    [*(name in included for name in names), False],
                    dtype=torch.bool,
                    device=device,
                )
        self.no_response = sources.keys() - response_parameters
        groups: dict[tuple[int, ...], list[torch.nn.Parameter]] = {}
        for parameter, indices in sources.items():
            groups.setdefault(tuple(sorted(indices)), []).append(parameter)
        self.inactive = set(groups.pop((), ()))
        self._groups = groups
        if not groups:
            self.count = self.site_count = 0

    def mark_sites(
        self,
        flags: torch.Tensor,
        layout: _Sites,
        batch: BatchGraph | None,
        neighborhoods: tuple[_Neighborhood, ...],
        observed: dict[str, torch.Tensor | bool],
        atomic_outputs: set[str] | None,
    ) -> list[_Selection]:
        """Bind observations to value, response and interaction paths per term."""
        direct, response = layout.selections(observed, atomic_outputs)
        present = flags[: self.site_count].view(-1, self.kinds, self.width)
        selections = []
        for term, component in enumerate(self.terms):
            value, derivative = direct, response
            leaf_responses = ()
            if batch is not None and atomic_outputs is None:
                neighborhood = neighborhoods[term]
                if observed.keys() - {"energy", "atom_energy"}:
                    responses = layout.response_centers(
                        batch, neighborhood, response, observed
                    )
                    derivative = reduce(or_, responses)
                    # An affine readout differentiates each branch independently.
                    # A nonlinear readout also reads the other branches' values.
                    if (
                        len(responses) > 1
                        and component.fitting_net._affine_descriptor()
                    ):
                        leaf_responses = responses
                if neighborhood.enabled is not None:
                    active = layout.restore(neighborhood.enabled, batch)
                    varying = layout.switch_centers(
                        batch, neighborhood.switches, response, observed
                    )
                    derivative = derivative & active
                    value = (direct | varying) & active
            interaction = None
            if component.has_long_range():
                interaction = layout.interaction_centers(
                    component.long_range,
                    self.exclusions,
                    self.centers[term][layout.types],
                    value | response,
                    derivative,
                )
            selection = _Selection(value, derivative, interaction, leaf_responses)
            selections.append(selection)
            if not self.count:
                continue
            for kind, mask in enumerate(selection[: self.kinds]):
                if mask is not None:
                    present[term, kind, layout.types.masked_fill(~mask, -1)] = 1
            if term in self.blocks:
                if batch is None:
                    raise RuntimeError(
                        "Parameter block selection requires the forward graph"
                    )
                self.mark_blocks(
                    flags,
                    term,
                    layout,
                    batch,
                    neighborhoods[term],
                    selection,
                    response,
                    observed,
                )
        return selections

    def mark_blocks(
        self,
        flags: torch.Tensor,
        term: int,
        layout: _Sites,
        batch: BatchGraph,
        neighborhood: _Neighborhood,
        selection: _Selection,
        response: torch.Tensor,
        positions: dict[str, torch.Tensor | bool],
    ) -> None:
        """Intersect each block with the centers that read its output."""
        component = self.terms[term]
        centers = self.centers[term][layout.types]
        value = selection.value
        if selection.interaction is not None:
            value = value | selection.interaction
        selected = (centers & value).flatten()
        derivative = (centers & selection.response).flatten()
        if batch.node_index is not None:
            selected = selected[batch.node_index]
            derivative = derivative[batch.node_index]
        fitting = component.fitting_net
        for leaf, child in neighborhood.leaves:
            blocks = self.blocks[term].get(leaf)
            if not blocks:
                continue
            incident = None
            if fitting._affine_descriptor():
                src, dst = child.edge_index
                if batch.node_index is not None:
                    src, dst = batch.node_index[src], batch.node_index[dst]
                incident = layout.incident_edges(
                    child, src, dst, response.flatten(), positions
                )
            support = leaf._block_support(child, neighborhood.types, incident)
            for block, (actual, isolated, varying) in enumerate(support):
                if block not in blocks:
                    continue
                active = (selected & actual) | (derivative & varying)
                if fitting.needs_vacuum_descriptor():
                    active |= selected & isolated
                flags[blocks[block]] |= active.any()

    def discard_inactive_gradients(self, flags: torch.Tensor) -> None:
        """Remove gradients materialized by batched projections on unused sites."""
        present = flags.tolist()
        for indices, parameters in self._groups.items():
            if not any(present[i] for i in indices):
                for parameter in parameters:
                    parameter.grad = None


def _projected_sources(
    neighborhood: _Neighborhood,
    leaf: int,
    batch: BatchGraph,
    centers: torch.Tensor,
    masks: _Selection,
    fitting: torch.nn.Module,
) -> torch.Tensor:
    """Follow node updates, then resolve the initial type lookups in graph order."""
    descriptor, graph = neighborhood.leaves[leaf]
    types = neighborhood.types
    layers = neighborhood.layers[leaf]
    assert layers is not None
    node_input, blocks = descriptor.type_inputs()
    selected = centers.flatten()
    values = (centers & masks.value).flatten()
    if batch.node_index is not None:
        selected = selected[batch.node_index]
        values = values[batch.node_index]
    src, dst = graph.edge_index
    active = selected
    updates = layers[1:] if blocks else layers
    for valid in reversed(updates):
        edge = valid & active[dst]
        active = active | _reached(src, edge, active.numel())
    if not blocks:
        return active

    # RepInit and mixed SE read all neighbor types, but only two-sided
    # embeddings read the center type. The final concatenation is local.
    reads = active.clone() if node_input else torch.zeros_like(active)
    if descriptor.concat_output_tebd:
        # An additive center feature disappears from an affine response.
        if fitting._affine_descriptor() and masks.interaction is None:
            if not fitting.needs_vacuum_descriptor():
                reads |= values
        else:
            reads |= selected
    ranks = None
    if graph.selection is not None:
        ranks = mixed_slot_ranks(
            graph,
            len(types),
            preserve_holes=not descriptor.need_sorted_nlist_for_lower(),
        )
    for block in blocks:
        valid, vacant, isolated = block.type_slot_support(graph, types, ranks)
        valid = valid & active[dst]
        reads |= _reached(src, valid, active.numel())
        if vacant is not None:
            empty = active & vacant
            frames = frame_id_from_n_node(graph.n_node, n_total=len(types))
            end = graph.n_node.cumsum(0)
            # Query grids reserve a type for all vacancies. Each frame
            # ends in a query site, whereas physical frames use the first atom.
            vacancy = (
                end - 1 if graph.selection.vacant_type >= 0 else end - graph.n_node
            )
            reads |= _reached(vacancy[frames], empty, active.numel())
            if not block.type_one_side:
                reads |= empty
            if fitting.needs_vacuum_descriptor():
                reads |= values & isolated
        if not block.type_one_side:
            reads |= _reached(dst, valid, active.numel())
    return reads


class _Projection:
    """Trace node reads backward through the selected edges of one evaluation."""

    def __init__(
        self,
        graph: NeighborGraph,
        types: torch.Tensor,
        exclusions: torch.nn.Module,
        node_index: torch.Tensor | None,
        centers: torch.Tensor,
    ) -> None:
        graph = apply_pair_exclusion(graph, types, exclusions)
        src, dst = graph.edge_index
        if node_index is not None:
            src, dst = node_index[src], node_index[dst]
        self.src, self.dst = src, dst
        self.valid = graph.edge_mask
        self.distance2 = graph.edge_vec.detach().square().sum(dim=1)
        self.centers = centers
        self.sites = {(): centers.flatten()}

    def sources(
        self, radii: tuple[float, ...], edge_radius: float | None
    ) -> torch.Tensor:
        """Keep residual paths while traversing one message layer per radius."""
        for i, radius in enumerate(radii):
            path = radii[: i + 1]
            if path in self.sites:
                continue
            active = self.sites[radii[:i]]
            edge = self.valid & (self.distance2 < radius**2) & active[self.dst]
            self.sites[path] = active | _reached(self.src, edge, active.numel())
        selected = self.sites[radii]
        if edge_radius is not None:
            edge = self.valid & (self.distance2 < edge_radius**2) & selected[self.dst]
            endpoints = selected.new_zeros(selected.numel() + 1)
            endpoints[self.src.masked_fill(~edge, -1)] = True
            endpoints[self.dst.masked_fill(~edge, -1)] = True
            selected = endpoints[:-1]
        return selected.view_as(self.centers)


class _ConditionPath(NamedTuple):
    leaf: int
    column: int


class _ConditionLookup(NamedTuple):
    """Frame column, first row flag and per-element isolated state indices."""

    column: int
    start: int
    reference: torch.Tensor | None


class ElementRows:
    """Bind element and condition rows to model, task and MAT selections.

    All components of one learned term consume the same frame draws. Their
    thresholds and slot mappings can differ. A bank shared between tasks
    uses one row bitmap, independent of the order of the task type maps.
    """

    def __init__(
        self,
        models: torch.nn.ModuleDict,
        device: torch.device,
    ) -> None:
        self._readouts = {
            key: _Dependencies(model, device) for key, model in models.items()
        }
        self._models = {}
        self._atomic_outputs = {}
        references = {}
        for key, model in models.items():
            banks = element_banks(model)
            if model.atomic_model.fitting_output_def().is_energy():
                self._models[key] = model.atomic_model
            else:
                if self._readouts[key].blocks:
                    self._models[key] = model.atomic_model
                self._atomic_outputs[key] = {
                    name
                    for name, spec in model.output_specs.items()
                    if "atom" in spec.axes or "point" in spec.axes
                }
            for bank in banks:
                paths = {}
                for parameters, radii in bank.propagated:
                    self._models[key] = model.atomic_model
                    for parameter in parameters:
                        # A router reused across layers reaches the union
                        # through the longest path, declared first.
                        paths.setdefault(
                            parameter, (bank.leaf, radii, bank.edge_radius)
                        )
                for parameter in bank.parameters:
                    if not parameter.requires_grad:
                        continue
                    sources = self._readouts[key].routes.get((bank.term, parameter), ())
                    route = (
                        key,
                        bank.term,
                        bank.mat_prob,
                        tuple(sorted(sources)),
                        paths.get(parameter),
                        tuple(bank.slots),
                    )
                    references.setdefault(parameter, []).append(route)
            for term, leaf, column, parameter, order in condition_banks(model):
                if not parameter.requires_grad:
                    continue
                sources = self._readouts[key].routes.get((term, parameter), ())
                path = _ConditionPath(leaf, column)
                route = key, term, 0.0, tuple(sorted(sources)), path, order
                references.setdefault(parameter, []).append(route)
                self._models[key] = model.atomic_model
        groups = {}
        for param, refs in references.items():
            groups.setdefault((len(param), tuple(refs)), []).append(param)

        order = {p: i for i, p in enumerate(models.parameters())}
        self.layout = tuple(
            (key, tuple(order[p] for p in banks)) for key, banks in groups.items()
        )
        self._groups = []
        self._lookups = {}
        self._conditioned = set()
        self.count = 0
        for (size, refs), banks in groups.items():
            for key, term, prob, source, path, slots in refs:
                if isinstance(path, _ConditionPath):
                    component = self._readouts[key].terms[term]
                    reference = None
                    if component.fitting_net.needs_vacuum_descriptor():
                        states = component.vacuum_charge_spin
                        if states is not None:
                            indices = frame_table_indices(states)[path.column]
                            reference = indices[list(slots)]
                    self._conditioned.add(key)
                    lookup = _ConditionLookup(path.column, self.count, reference)
                else:
                    # Slot zero and padding both address the reserved last byte.
                    indices = [self.count + z - 1 if z else -1 for z in slots]
                    lookup = torch.tensor(
                        [*indices, -1], dtype=torch.int64, device=device
                    )
                self._lookups.setdefault(key, []).append(
                    (term, prob, source, path, lookup)
                )
            self._groups.append((banks, slice(self.count, self.count + size)))
            self.count += size
        if self.count:
            self.count += 1
        self.selected = dict.fromkeys(references, ())

    def can_update(
        self, key: str, model: torch.nn.Module, outputs: frozenset[str] | None
    ) -> bool:
        """Check static reachability independently of the next batch's observations."""
        readout = self._readouts[key]
        disabled = readout.inactive
        if (
            key not in self._atomic_outputs
            and outputs is not None
            and outputs.isdisjoint({"energy", "atom_energy"})
        ):
            disabled = readout.no_response
        return any(
            p.requires_grad and p.numel() and p not in disabled
            for p in model.parameters()
        )

    def geometries(self, key: str) -> list[BatchGraph] | None:
        """Collect the selected neighborhoods for switches and message passing."""
        return [] if key in self._models else None

    @torch.no_grad()
    def mark(
        self,
        flags: torch.Tensor | None,
        key: str,
        types: torch.Tensor,
        n_node: torch.Tensor | None,
        positions: dict[str, torch.Tensor | bool],
        draws: tuple[torch.Tensor | None, ...] | None,
        geometries: list[BatchGraph] | None,
        *,
        charge_spin: torch.Tensor | None = None,
        grid: torch.Tensor | None = None,
    ) -> None:
        """Intersect real element routes with the frames and sites in the loss.

        A single rank reads the row and readout selections together. With
        distributed training, row selections stay in the collective buffer
        until all ranks agree on the union.
        """
        readout = self._readouts[key]
        for parameter in readout.inactive:
            parameter.grad = None
        if key not in self._lookups and not readout.count:
            return
        local_count = readout.count + (self.count if flags is None else 0)
        local = types.new_zeros(local_count, dtype=torch.uint8)
        rows = local[readout.count :] if flags is None else flags
        if grid is not None:
            # The query graph appends points after the physical atoms in each
            # frame. Only the appended centers have density observations.
            assert readout.query_type is not None
            shape = grid.reshape(len(types), -1, 3).shape[:2]
            width = types.shape[1]
            query = types.new_full(shape, readout.query_type)
            types = torch.cat((types, query), dim=1)
            selected = torch.zeros_like(types, dtype=torch.bool)
            selected[:, width:] = positions.get("density", False)
            positions = {"density": selected}
        if readout.virtual_scale is not None:
            assert geometries
            layout = _Sites.paired(geometries[0], readout.virtual_scale, positions)
        else:
            layout = _Sites(types, n_node)
        conditions = None
        if key in self._conditioned:
            states = canonicalize_charge_spin(
                charge_spin,
                self._models[key].get_default_chg_spin(),
                nf=layout.frames,
                ref=types,
                cast=False,
            )
            conditions = frame_table_indices(states)
        # The first evaluation is the undisplaced frame. Finite differences
        # supervise HVP only on the two sides of each probe direction.
        evaluations = geometries or (None,)
        for index, batch in enumerate(evaluations):
            if layout.pairs is not None:
                # The selection already follows the graph's site order.
                assert batch is not None
                batch = batch._replace(node_index=None)
            observed = positions
            if len(evaluations) > 1:
                observed = {
                    name: mask
                    for name, mask in positions.items()
                    if (name == "hvp") == (index > 0)
                }
            neighborhoods = ()
            if batch is not None:
                inputs = learned_neighborhoods(
                    self._models[key], batch.graph, batch.atype
                )
                neighborhoods = tuple(
                    _Neighborhood(term.descriptor, layout.pairs is not None, *data)
                    for term, data in zip(readout.terms, inputs, strict=True)
                )
            selections = readout.mark_sites(
                local,
                layout,
                batch,
                neighborhoods,
                observed,
                self._atomic_outputs.get(key),
            )
            if key in self._lookups:
                self._mark_rows(
                    rows,
                    key,
                    layout,
                    selections,
                    observed,
                    draws,
                    batch,
                    neighborhoods,
                    conditions,
                )
        if local_count:
            local = local.cpu()
            if readout.count:
                readout.discard_inactive_gradients(local[: readout.count])
            if flags is None and self.count:
                self.select(local[readout.count :])

    def _mark_rows(
        self,
        flags: torch.Tensor,
        key: str,
        layout: _Sites,
        selections: list[_Selection],
        positions: dict[str, torch.Tensor | bool],
        draws: tuple[torch.Tensor | None, ...] | None,
        batch: BatchGraph | None,
        neighborhoods: tuple[_Neighborhood, ...],
        conditions: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        term_sites = {}
        projections = {}
        for term, probability, source, path, lookup in self._lookups[key]:
            if not source:
                continue
            masks = selections[term]
            branch = path[0] if path is not None and masks.leaf_responses else None
            route = term, source, branch
            if route not in term_sites:
                if branch is not None:
                    masks = masks._replace(
                        response=masks.response & masks.leaf_responses[branch]
                    )
                selected = masks[source[0]]
                for kind in source[1:]:
                    selected = selected | masks[kind]
                centers = self._readouts[key].centers.get(term)
                if centers is not None:
                    selected = selected & centers[layout.types]
                selected = selected & (layout.types >= 0)
                term_sites[route] = selected, layout.collapse(selected)
            selected, frames = term_sites[route]
            if isinstance(lookup, _ConditionLookup):
                assert conditions is not None
                indices = lookup.start + conditions[lookup.column]
                flags[indices.masked_fill(~frames, -1)] = 1
                # Fixed reference states disappear from coordinate derivatives.
                if lookup.reference is not None:
                    direct = selected & selections[term].value
                    indices = lookup.start + lookup.reference[layout.types]
                    flags[indices.masked_fill(~direct, -1)] = 1
                continue
            keep = element_frames(
                draws[term] if draws is not None else None, probability
            )
            active = frames if keep is None else frames & keep
            nodes = layout.expand(active)
            if path is not None:
                assert batch is not None
                leaf, radii, edge_radius = path
                descriptor, graph = neighborhoods[term].leaves[leaf]
                if isinstance(descriptor, ProjectedTypeDescriptor):
                    reads = _projected_sources(
                        neighborhoods[term],
                        leaf,
                        batch,
                        selected,
                        selections[term],
                        self._readouts[key].terms[term].fitting_net,
                    )
                    selected = layout.restore(reads, batch)
                elif (
                    self._readouts[key].variable
                    or edge_radius is not None
                    or term in self._readouts[key].centers
                    or positions.keys() - {"energy"}
                    or key in self._atomic_outputs
                ):
                    route = term, leaf, source
                    if route not in projections:
                        projections[route] = _Projection(
                            graph,
                            neighborhoods[term].types,
                            descriptor.emask,
                            batch.node_index,
                            selected,
                        )
                    selected = projections[route].sources(radii, edge_radius)
            nodes = nodes & selected
            flags[lookup[layout.types.masked_fill(~nodes, -1)]] = 1

    def select(
        self, flags: torch.Tensor, *, device: torch.device | None = None
    ) -> dict[torch.nn.Parameter, torch.Tensor]:
        """Bind globally participating rows to their communication and update slots."""
        rows = {}
        for banks, section in self._groups:
            indices = flags[section].nonzero().flatten()
            active = tuple(indices.tolist())
            if device is not None:
                indices = indices.to(device, non_blocking=True)
            for bank in banks:
                rows[bank] = indices
                self.selected[bank] = active
                if not active:
                    bank.grad = None
        return rows
