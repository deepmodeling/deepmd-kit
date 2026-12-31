# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device-resident exclusion tables for local models."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.neighbor.exclusions import AtomExcludeMask as AtomExcludeMaskDP
from deepmd.dpmodel.neighbor.exclusions import PairExcludeMask as PairExcludeMaskDP
from deepmd.execution.bindings.module import (
    Module,
)


def _saved_mask(
    state_dict: dict, prefix: str, target: torch.Tensor
) -> torch.Tensor | None:
    """Read a binary keep table. PyTorch reports missing or mismatched tensors."""
    saved = state_dict.get(prefix + "type_mask")
    if not isinstance(saved, torch.Tensor) or saved.shape != target.shape:
        return None
    table = saved.cpu()
    if not torch.equal(table, table.bool()):
        raise ValueError(f"{prefix}type_mask must contain only zeros and ones.")
    return table


class AtomExcludeMask(Module, AtomExcludeMaskDP):
    """Mask atoms by indexing the persistent type table."""

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        table = _saved_mask(state_dict, prefix, self.type_mask)
        if table is not None:
            excluded = (table == 0).nonzero().flatten().tolist()
            if set(excluded) != set(self._exclude_types):
                self._exclude_types = tuple(excluded)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class PairExcludeMask(Module, PairExcludeMaskDP):
    """Use one symmetric table for neighbor rows and graph edges."""

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        """Keep the empty-mask shortcut and portable record consistent with the table."""
        table = _saved_mask(state_dict, prefix, self.type_mask)
        if table is not None:
            table = table.reshape(self.ntypes + 1, -1)
            if not torch.equal(table, table.T) or not table[-1].all():
                raise ValueError(
                    f"{prefix}type_mask must be symmetric and allow padding."
                )
            excluded = frozenset((i, j) for i, j in (table == 0).nonzero().tolist())
            # Retain input order where available. A symmetric table alone
            # specifies neither the order nor the orientation of a pair.
            added = excluded - self._exclude_types
            self._ordered_pairs = (
                *(pair for pair in self._ordered_pairs if tuple(pair) in excluded),
                *sorted((i, j) for i, j in added if i <= j),
            )
            self._exclude_types = excluded
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
