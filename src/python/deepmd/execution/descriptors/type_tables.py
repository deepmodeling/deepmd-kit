# SPDX-License-Identifier: LGPL-3.0-or-later
"""Type selection and trainable element tables for DPA4 and DPA4C."""

from collections.abc import (
    Callable,
    Iterator,
)

import torch

from deepmd.dpmodel.descriptor import (
    type_tables,
)
from deepmd.execution.bindings.module import (
    Module,
)


class TypeSelection(type_tables.TypeSelection):
    """Keep the selected rows registered as leaf parameters or buffers."""

    def rows(self, value: torch.Tensor, *, padding: bool = True) -> torch.Tensor:
        selected = super().rows(value, padding=padding)
        if isinstance(value, torch.nn.Parameter):
            return torch.nn.Parameter(selected, requires_grad=value.requires_grad)
        return selected


class ElementPrior(Module, type_tables.ElementPrior):
    """Learned projection of the checkpoint's periodic-table descriptors."""

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adamw_element_prior, "adamw"


class SeZMTypeEmbedding(Module, type_tables.SeZMTypeEmbedding):
    """Type embedding whose folded element-prior buffer clears on return to training."""

    _element_prior_cls = ElementPrior

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_type_embedding, "adam"

    @torch.no_grad()
    def fold_element_prior(self) -> None:
        """Store the composed table on its device without retaining a gradient graph."""
        super().fold_element_prior()

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> "SeZMTypeEmbedding":
        """Recompose a prepared table in the destination precision."""
        folded = self._folded_table is not None
        super()._apply(fn, recurse=recurse)
        if folded and recurse:
            self.fold_element_prior()
        return self

    def _clear_inference_weights(self) -> None:
        """Discard the table composed from the embedding and prior weights."""
        super()._clear_inference_weights()
        self._folded_table = None
