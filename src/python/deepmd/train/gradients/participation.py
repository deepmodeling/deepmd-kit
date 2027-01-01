# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind task-local output dependencies to unique model parameters."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.composition.evaluation.participation import (
    element_banks,
    learned_contributors,
    learned_neighborhoods,
    parameter_types,
    response_graphs,
)
from deepmd.dpmodel.neighbor.local.graph import (
    apply_pair_exclusion,
    frame_id_from_n_node,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    site_indices,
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
        term: torch.nn.Module,
        batch: BatchGraph,
        graph: NeighborGraph,
        types: torch.Tensor,
        responses: torch.Tensor,
        positions: dict[str, torch.Tensor | bool],
    ) -> torch.Tensor:
        """Propagate derivatives from observed coordinates to affected energy sites.

        An edge reads both endpoints. Each successive message also reads
        the previous features of its source and retains the center residual.
        Magnetic responses can read a local moment without an edge.
        """
        if term.has_long_range():
            return self.expand(self.collapse(responses))
        observed = responses.flatten()
        centers = torch.zeros_like(observed)
        for descriptor, child in response_graphs(
            term.descriptor, graph, paired=self.pairs is not None
        ):
            layers = descriptor.response_layers(child, types)
            if layers is None:
                return self.expand(self.collapse(responses))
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
                reached = affected.new_zeros(affected.numel() + 1)
                reached[dst.masked_fill(~active, -1)] = True
                affected |= reached[:-1]
            centers |= affected
        return centers.view_as(responses)


class _Dependencies:
    """Keep value and response paths separate until each term has selected sites."""

    def __init__(self, model: torch.nn.Module) -> None:
        names = model.atomic_model.get_type_map()
        self.virtual_scale = (
            model.virtual_scale_mask if model.site_offsets is not None else None
        )
        terms = tuple(learned_contributors(model.atomic_model))
        self.terms = [term for term, _, _ in terms]
        self.variable = any(variable for _, _, variable in terms)
        self.width = len(names) + 1
        sources: dict[torch.nn.Parameter, set[int]] = {}
        response_parameters = set()
        self.value_only = set()
        for index, (term, included, variable) in enumerate(terms):
            for parameter, values, responses in parameter_types(term, included):
                if not parameter.requires_grad:
                    continue
                if not responses:
                    self.value_only.add((index, parameter))
                if responses or (variable and values):
                    response_parameters.add(parameter)
                indices = sources.setdefault(parameter, set())
                for kind, elements in enumerate((values, responses)):
                    offset = (2 * index + kind) * self.width
                    indices.update(
                        offset + i for i, name in enumerate(names) if name in elements
                    )
        self.no_response = sources.keys() - response_parameters
        groups: dict[tuple[int, ...], list[torch.nn.Parameter]] = {}
        for parameter, indices in sources.items():
            groups.setdefault(tuple(sorted(indices)), []).append(parameter)
        self.inactive = set(groups.pop((), ()))
        self._groups = groups
        self.count = 2 * self.width * len(terms) if groups else 0

    def discard_inactive_gradients(self, flags: torch.Tensor) -> None:
        """Remove gradients materialized by batched projections on unused sites."""
        present = flags.tolist()
        for indices, parameters in self._groups.items():
            if not any(present[i] for i in indices):
                for parameter in parameters:
                    parameter.grad = None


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
            expanded = active.new_zeros(active.numel() + 1)
            expanded[self.src.masked_fill(~edge, -1)] = True
            self.sites[path] = active | expanded[:-1]
        selected = self.sites[radii]
        if edge_radius is not None:
            edge = self.valid & (self.distance2 < edge_radius**2) & selected[self.dst]
            endpoints = selected.new_zeros(selected.numel() + 1)
            endpoints[self.src.masked_fill(~edge, -1)] = True
            endpoints[self.dst.masked_fill(~edge, -1)] = True
            selected = endpoints[:-1]
        return selected.view_as(self.centers)


class ElementRows:
    """Bind element rows to their actual model, task and MAT selections.

    All components of one learned term consume the same frame draws. Their
    thresholds and slot mappings can differ. A bank shared between tasks
    uses one row bitmap, independent of the order of the task type maps.
    """

    def __init__(
        self,
        models: torch.nn.ModuleDict,
        device: torch.device,
    ) -> None:
        self._readouts = {key: _Dependencies(model) for key, model in models.items()}
        self._models = {}
        self._exclusions = {}
        self._atomic_outputs = {}
        self._centers = {}
        references = {}
        for key, model in models.items():
            banks = element_banks(model)
            if model.atomic_model.fitting_output_def().is_energy():
                self._models[key] = model.atomic_model
            else:
                self._atomic_outputs[key] = {
                    name
                    for name, spec in model.output_specs.items()
                    if "atom" in spec.axes
                }
            for component, bank in enumerate(banks):
                paths = {}
                for parameters, radii in bank.propagated:
                    self._models[key] = model.atomic_model
                    self._exclusions[key, component] = bank.exclusions
                    for parameter in parameters:
                        # A router reused across layers reaches the union
                        # through the longest path, declared first.
                        paths.setdefault(
                            parameter, (component, radii, bank.edge_radius)
                        )
                if not all(bank.centers) and (key, bank.term) not in self._centers:
                    self._centers[key, bank.term] = torch.tensor(
                        [*bank.centers, False], dtype=torch.bool, device=device
                    )
                for parameter in bank.parameters:
                    if not parameter.requires_grad:
                        continue
                    if bank.frame_wide:
                        source = "frame"
                    elif (bank.term, parameter) in self._readouts[key].value_only:
                        source = "value"
                    else:
                        source = "site"
                    route = (
                        key,
                        bank.term,
                        bank.mat_prob,
                        source,
                        paths.get(parameter),
                        tuple(bank.slots),
                    )
                    references.setdefault(parameter, []).append(route)
        groups = {}
        for param, refs in references.items():
            groups.setdefault((len(param), tuple(refs)), []).append(param)

        order = {p: i for i, p in enumerate(models.parameters())}
        self.layout = tuple(
            (key, tuple(order[p] for p in banks)) for key, banks in groups.items()
        )
        self._groups = []
        self._lookups = {}
        self.count = 0
        for (size, refs), banks in groups.items():
            for key, term, prob, source, path, slots in refs:
                # Slot zero and atom padding both address the reserved last byte.
                indices = [self.count + z - 1 if z else -1 for z in slots]
                lookup = torch.tensor([*indices, -1], dtype=torch.int64, device=device)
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
        if readout.virtual_scale is not None:
            assert geometries
            layout = _Sites.paired(geometries[0], readout.virtual_scale, positions)
        else:
            layout = _Sites(types, n_node)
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
            direct, response = layout.selections(
                observed, self._atomic_outputs.get(key)
            )
            neighborhoods = ()
            if batch is not None:
                neighborhoods = tuple(
                    learned_neighborhoods(self._models[key], batch.graph, batch.atype)
                )
            selections = {}
            for term, component in enumerate(readout.terms):
                value, derivative = direct, response
                if neighborhoods and key not in self._atomic_outputs:
                    graph, nodes, enabled, switches = neighborhoods[term]
                    if observed.keys() - {"energy", "atom_energy"}:
                        derivative = layout.response_centers(
                            component, batch, graph, nodes, response, observed
                        )
                    if enabled is not None:
                        active = layout.restore(enabled, batch)
                        varying = layout.switch_centers(
                            batch, switches, response, observed
                        )
                        derivative = derivative & active
                        value = (direct | varying) & active
                selections[term] = value, derivative
                if readout.count:
                    present = local[: readout.count].view(-1, 2, readout.width)
                    for kind, mask in enumerate((value, derivative)):
                        present[term, kind, layout.types.masked_fill(~mask, -1)] = 1
            if key in self._lookups:
                self._mark_rows(
                    rows, key, layout, selections, observed, draws, batch, neighborhoods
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
        selections: dict[int, tuple[torch.Tensor, torch.Tensor]],
        positions: dict[str, torch.Tensor | bool],
        draws: tuple[torch.Tensor | None, ...] | None,
        batch: BatchGraph | None,
        neighborhoods: tuple,
    ) -> None:
        term_sites = {}
        projections = {}
        for term, probability, source, path, lookup in self._lookups[key]:
            direct, response = selections[term]
            if term not in term_sites:
                sites = direct | response
                centers = self._centers.get((key, term))
                selected = sites if centers is None else sites & centers[layout.types]
                term_sites[term] = selected, layout.collapse(selected)
            selected, frames = term_sites[term]
            keep = element_frames(
                draws[term] if draws is not None else None, probability
            )
            active = frames if keep is None else frames & keep
            nodes = layout.expand(active)
            if path is not None and (
                self._readouts[key].variable
                or path[2] is not None
                or (key, term) in self._centers
                or positions.keys() - {"energy"}
                or key in self._atomic_outputs
            ):
                component, radii, edge_radius = path
                if component not in projections:
                    graph, types, _, _ = neighborhoods[term]
                    projections[component] = _Projection(
                        graph,
                        types,
                        self._exclusions[key, component],
                        batch.node_index,
                        nodes.expand_as(selected) if source == "frame" else selected,
                    )
                selected = projections[component].sources(radii, edge_radius)
            if source != "frame" or path is not None:
                nodes = nodes & selected
            if source == "value":
                nodes = nodes & direct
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
