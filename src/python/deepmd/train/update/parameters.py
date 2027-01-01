# SPDX-License-Identifier: LGPL-3.0-or-later
"""Parameter rows addressed by the active task's element table."""

from __future__ import (
    annotations,
)

import torch

from deepmd.dpmodel.model.expert_merge import (
    element_banks,
)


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
