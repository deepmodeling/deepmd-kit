# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind task-local output dependencies to unique model parameters."""

from __future__ import (
    annotations,
)

import torch

from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    energy_parameter_types,
)
from deepmd.dpmodel.model.expert_merge import (
    element_banks,
)
from deepmd.dpmodel.neighbor.graph.graph import (
    frame_id_from_n_node,
)


def _energy_sites(
    types: torch.Tensor,
    n_node: torch.Tensor | None,
    positions: dict[str, torch.Tensor | bool],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mark energy sites directly supervised or needed for a response.

    A derivative at one atom can involve energies centered at other atoms
    of the same frame. Atomic energy observations select their own sites.
    """
    frame_id = (
        frame_id_from_n_node(n_node, n_total=types.numel())
        if n_node is not None
        else None
    )

    def expand(frames: torch.Tensor | bool) -> torch.Tensor | bool:
        if isinstance(frames, bool) or frames.ndim == 0:
            return frames
        return frames[:, None] if frame_id is None else frames[frame_id]

    direct = torch.zeros_like(types, dtype=torch.bool)
    direct |= expand(positions.get("energy", False))
    direct |= positions.get("atom_energy", False)
    responses = torch.zeros_like(direct)
    for name in ("virial", "hessian"):
        responses |= expand(positions.get(name, False))
    for name in ("force", "force_mag", "hvp"):
        responses |= positions.get(name, False)
    if frame_id is None:
        return direct, responses.any(dim=-1, keepdim=True)
    active = n_node.new_zeros(len(n_node) + 1, dtype=torch.bool)
    active[frame_id.masked_fill(~responses, -1)] = True
    return direct, active[frame_id]


class EnergyReadouts:
    """Bind the value and derivative selections for each unique fitting parameter."""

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
        self._groups = groups

    def discard_inactive_gradients(
        self,
        types: torch.Tensor,
        n_node: torch.Tensor | None,
        positions: dict[str, torch.Tensor | bool],
    ) -> None:
        """Remove gradients materialized by batched projections on unused sites."""
        if not self._groups:
            return
        direct, responses = _energy_sites(types, n_node, positions)
        # The last slot absorbs padding and sites outside each selection.
        flags = types.new_zeros((2, self._ntypes + 1), dtype=torch.bool)
        flags[0, types.masked_fill(~direct, -1)] = True
        flags[1, types.masked_fill(~responses, -1)] = True
        present = flags[:, :-1].flatten().tolist()
        for indices, parameters in self._groups.items():
            if not any(present[i] for i in indices):
                for parameter in parameters:
                    parameter.grad = None


class ElementRows:
    """Pack expert gradients according to the table and type order of each task.

    The selected rows bound the message size using the element types that
    can contribute to each bank. Parameters with identical lookup tables
    across all their task references share one set of flags.
    """

    def __init__(self, models: torch.nn.ModuleDict, device: torch.device) -> None:
        self._device = device
        references: dict[torch.nn.Parameter, list[tuple[str, tuple[int, ...]]]] = {}
        for key, model in models.items():
            for banks, slots in element_banks(model):
                for bank in banks:
                    if bank.requires_grad:
                        references.setdefault(bank, []).append((key, tuple(slots)))
        groups: dict[tuple, list[torch.nn.Parameter]] = {}
        for param, refs in references.items():
            groups.setdefault((len(param), tuple(refs)), []).append(param)

        parameter_order = {p: i for i, p in enumerate(models.parameters())}
        self.layout = tuple(
            (key, tuple(parameter_order[p] for p in banks))
            for key, banks in groups.items()
        )
        self._groups = list(groups.values())
        self._ranges = []
        self.count = 0
        lookups: dict[str, list[list[int]]] = {}
        for size, refs in groups:
            for key, slots in refs:
                # Element slots are one-based. Slot zero and padded atom
                # types both map to a single unused byte at the end.
                indices = [self.count + z - 1 if z else -1 for z in slots]
                lookups.setdefault(key, []).append([*indices, -1])
            self._ranges.append(slice(self.count, self.count + size))
            self.count += size
        if groups:
            self.count += 1
        self._lookups = {
            key: torch.tensor(table, dtype=torch.int64, device=device)
            for key, table in lookups.items()
        }

    def mark(self, flags: torch.Tensor, key: str, types: torch.Tensor) -> None:
        """Mark each table's candidate rows in the shared status vector."""
        lookup = self._lookups.get(key)
        if lookup is not None:
            flags[lookup[:, types.reshape(-1).clamp_min(-1)]] = 1

    def select(self, flags: torch.Tensor) -> dict[torch.nn.Parameter, torch.Tensor]:
        """Recover the common row indices from the reduced host flags."""
        rows = {}
        for banks, section in zip(self._groups, self._ranges, strict=True):
            indices = (
                flags[section].nonzero().flatten().to(self._device, non_blocking=True)
            )
            for bank in banks:
                rows[bank] = indices
        return rows
