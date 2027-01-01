# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind task-local output dependencies to unique model parameters."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    energy_parameter_types,
    learned_neighborhoods,
)
from deepmd.dpmodel.model.expert_merge import (
    element_banks,
)
from deepmd.dpmodel.neighbor.graph.graph import (
    apply_pair_exclusion,
    frame_id_from_n_node,
)
from deepmd.dpmodel.nn.expert_route import (
    element_frames,
)

if TYPE_CHECKING:
    from deepmd.execution.geometry.batch import (
        BatchGraph,
    )


class _Sites:
    """Map a task's active frames and sites through one padded or packed layout."""

    def __init__(self, types: torch.Tensor, n_node: torch.Tensor | None) -> None:
        self.types = types
        self.frames = len(types) if n_node is None else len(n_node)
        self.frame_id = (
            None
            if n_node is None
            else frame_id_from_n_node(n_node, n_total=types.numel())
        )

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
        direct |= positions.get("atom_energy", False)
        responses = torch.zeros_like(direct)
        for name in ("virial", "hessian"):
            responses |= self.expand(positions.get(name, False))
        for name in ("force", "force_mag", "hvp"):
            responses |= positions.get(name, False)
        return direct, self.expand(self.collapse(responses))


class EnergyReadouts:
    """Bind each energy parameter to its value and response selections."""

    def __init__(self, model: torch.nn.Module) -> None:
        names = model.get_type_map()
        self._ntypes = len(names)
        sources: dict[torch.nn.Parameter, set[int]] = {}
        for parameter, values, responses in energy_parameter_types(model.atomic_model):
            if not parameter.requires_grad:
                continue
            # The first half of the bitmap represents value dependencies,
            # the second half the corresponding geometry responses.
            indices = sources.setdefault(parameter, set())
            indices.update(i for i, name in enumerate(names) if name in values)
            indices.update(
                i + self._ntypes for i, name in enumerate(names) if name in responses
            )
        groups: dict[tuple[int, ...], list[torch.nn.Parameter]] = {}
        for parameter, indices in sources.items():
            if len(indices) < 2 * self._ntypes:
                groups.setdefault(tuple(sorted(indices)), []).append(parameter)
        self.inactive = set(groups.pop((), ()))
        self._groups = groups
        self.count = 2 * (self._ntypes + 1) if groups else 0
        self.value_only = {
            p
            for p, indices in sources.items()
            if not any(i >= self._ntypes for i in indices)
        }

    def discard_inactive_gradients(self, flags: torch.Tensor) -> None:
        """Remove gradients materialized by batched projections on unused sites."""
        present = flags.view(2, self._ntypes + 1)[:, :-1].flatten().tolist()
        for indices, parameters in self._groups.items():
            if not any(present[i] for i in indices):
                for parameter in parameters:
                    parameter.grad = None


class _Projection:
    """Follow selected centers to inputs along the actual edges of each block.

    The cache stores node masks after each distinct suffix of the model.
    In a finite difference the edge set may change. Each side propagates
    independently before the participating rows are combined.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        term: int,
        exclusions: torch.nn.Module,
        geometries: list[BatchGraph],
        centers: torch.Tensor,
    ) -> None:
        self._edges = []
        self._sites = []
        self._centers = centers
        for batch in geometries:
            graph, types = tuple(
                learned_neighborhoods(model, batch.graph, batch.atype)
            )[term]
            graph = apply_pair_exclusion(graph, types, exclusions)
            src, dst = graph.edge_index
            if batch.node_index is not None:
                src, dst = batch.node_index[src], batch.node_index[dst]
            distance2 = graph.edge_vec.detach().square().sum(dim=1)
            self._edges.append((src, dst, graph.edge_mask, distance2))
            self._sites.append({(): centers.flatten()})

    def sources(self, radii: tuple[float, ...]) -> torch.Tensor:
        """Keep residual paths while traversing one message layer per radius."""
        result = self._centers.flatten().clone()
        for (src, dst, valid, distance2), sites in zip(
            self._edges, self._sites, strict=True
        ):
            for i, radius in enumerate(radii):
                path = radii[: i + 1]
                if path in sites:
                    continue
                active = sites[radii[:i]]
                edge = valid & (distance2 < radius**2) & active[dst]
                expanded = active.new_zeros(active.numel() + 1)
                expanded[src.masked_fill(~edge, -1)] = True
                sites[path] = active | expanded[:-1]
            result |= sites[radii]
        return result.view_as(self._centers)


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
        self._readouts = {key: EnergyReadouts(model) for key, model in models.items()}
        self._models = {}
        self._exclusions = {}
        self._atomic_outputs = {}
        self._centers = {}
        references = {}
        for key, model in models.items():
            banks = element_banks(model)
            if not banks:
                continue
            if not model.atomic_model.fitting_output_def().is_energy():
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
                        paths.setdefault(parameter, (component, radii))
                if not all(bank.centers) and (key, bank.term) not in self._centers:
                    self._centers[key, bank.term] = torch.tensor(
                        [*bank.centers, False], dtype=torch.bool, device=device
                    )
                for parameter in bank.parameters:
                    if not parameter.requires_grad:
                        continue
                    if bank.frame_wide:
                        source = "frame"
                    elif parameter in self._readouts[key].value_only:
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
        if outputs is not None and outputs.isdisjoint({"energy", "atom_energy"}):
            disabled = readout.value_only
        return any(
            p.requires_grad and p.numel() and p not in disabled
            for p in model.parameters()
        )

    def geometries(self, key: str) -> list[BatchGraph] | None:
        """Collect execution neighborhoods only for routed message passing."""
        return [] if key in self._models else None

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
        layout = _Sites(types, n_node)
        direct, response = layout.selections(positions, self._atomic_outputs.get(key))
        if readout.count:
            # The last slot absorbs padding and sites outside each selection.
            present = local[: readout.count].view(2, -1)
            present[0, types.masked_fill(~direct, -1)] = 1
            present[1, types.masked_fill(~response, -1)] = 1
        if key in self._lookups:
            self._mark_rows(
                rows,
                key,
                layout,
                direct,
                direct | response,
                positions,
                draws,
                geometries,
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
        direct: torch.Tensor,
        sites: torch.Tensor,
        positions: dict[str, torch.Tensor | bool],
        draws: tuple[torch.Tensor | None, ...] | None,
        geometries: list[BatchGraph] | None,
    ) -> None:
        term_sites = {}
        neighborhoods = {}
        for term, probability, source, path, lookup in self._lookups[key]:
            if term not in term_sites:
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
                (key, term) in self._centers
                or "atom_energy" in positions
                or key in self._atomic_outputs
            ):
                component, radii = path
                if component not in neighborhoods:
                    neighborhoods[component] = _Projection(
                        self._models[key],
                        term,
                        self._exclusions[key, component],
                        geometries,
                        selected,
                    )
                selected = neighborhoods[component].sources(radii)
            if source != "frame":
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
