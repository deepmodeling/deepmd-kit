# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch form of the contact clamp of a bridged model.

Training batches update the persistent contact record and edge buffers
in place so compiled evaluation graphs see each update. Distributed training
merges the records across ranks.
"""

from functools import (
    cache,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.neighbor.contact_clamp import (
    CONTACT_BIN_SCALE,
)
from deepmd.dpmodel.neighbor.contact_clamp import ContactClamp as ContactClampDP
from deepmd.execution.layers.module import (
    Module,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)


@cache
def _has_contact_kernel(name: str) -> bool:
    """Check the registered CUDA implementation for a contact record overload."""
    from deepmd.execution.runtime.cxx_op import (
        has_op,
    )

    return has_op(name, "cuda", allow_composite=False)


class ContactClamp(Module, ContactClampDP):
    """Contact clamp whose record and edges are buffers updated in place.

    Training and inference use the same clamp. A frozen clamp leaves its
    contact history and distance thresholds unchanged.
    """

    frozen: bool = False

    def _use_cuda_record(self, data: torch.Tensor, name: str) -> bool:
        return (
            is_nvidia(data.device)
            and data.dtype in (torch.float32, torch.float64)
            and self.contacts.dtype == self.start.dtype == torch.float64
            and _has_contact_kernel(name)
        )

    @torch.no_grad()
    def observe_edges(
        self,
        edge_vec: torch.Tensor,
        edge_index: torch.Tensor,
        atype: torch.Tensor,
        edge_mask: torch.Tensor,
        node_frame: torch.Tensor,
        *,
        nframes: int | None = None,
    ) -> None:
        """Read both types, the frame and the distance in the minima pass."""
        if self.frozen:
            return
        if not edge_vec.is_contiguous() or not self._use_cuda_record(
            edge_vec, "contact_record.graph"
        ):
            super().observe_edges(
                edge_vec, edge_index, atype, edge_mask, node_frame, nframes=nframes
            )
            return
        self.adopt(
            torch.ops.deepmd.contact_record.graph(
                edge_vec,
                edge_index.long().contiguous(),
                atype.long().contiguous(),
                edge_mask.bool().contiguous(),
                node_frame.long().contiguous(),
                self.start,
                self.contacts,
                CONTACT_BIN_SCALE,
                nframes,
            )
        )

    @torch.no_grad()
    def observe(
        self,
        distance: torch.Tensor,
        center_type: torch.Tensor,
        neighbor_type: torch.Tensor,
        mask: torch.Tensor,
        frame: torch.Tensor,
    ) -> None:
        if self.frozen:
            return
        if self._use_cuda_record(distance, "contact_record"):
            contacts = torch.ops.deepmd.contact_record(
                distance.contiguous(),
                center_type.long().contiguous(),
                neighbor_type.long().contiguous(),
                mask.bool().contiguous(),
                frame.long().contiguous(),
                self.start,
                self.contacts,
                CONTACT_BIN_SCALE,
            )
        else:
            contacts = self.observed(
                distance.detach(), center_type, neighbor_type, mask, frame
            )
        self.adopt(contacts)

    @torch.no_grad()
    def adopt(self, contacts: torch.Tensor) -> None:
        """Take over a contact record and the edges it sets.

        Parameters
        ----------
        contacts : torch.Tensor
            Record with shape ``(T + 1, T + 1, K)`` in Å.
        """
        self.contacts.copy_(contacts.to(dtype=self.contacts.dtype))
        self.edges.copy_(self.edges_of(self.contacts).to(dtype=self.edges.dtype))

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # An unbridged source has neither tensor. The target retains its
        # initial clamp only when the entire record is absent.
        edges_key, contacts_key = prefix + "edges", prefix + "contacts"
        if (edges_key in state_dict) != (contacts_key in state_dict):
            missing_key = contacts_key if edges_key in state_dict else edges_key
            raise ValueError(
                f"Incomplete contact clamp state: missing {missing_key!r}."
            )
        if contacts_key not in state_dict:
            state_dict[edges_key] = self.edges.detach().clone()
            state_dict[contacts_key] = self.contacts.detach().clone()
        else:
            self._check_record(state_dict[edges_key], state_dict[contacts_key])
        # A record of another support, such as that of a model fine-tuned with
        # a different ``bridging_support``, keeps its smallest contacts: it is
        # cut to the K smallest or padded with unfilled slots, and the edges
        # follow from it.
        contacts = state_dict[contacts_key]
        if contacts.shape[-1] != self.support:
            kept = contacts[..., : self.support]
            missing = self.support - kept.shape[-1]
            if missing > 0:
                kept = torch.cat(
                    [kept, kept.new_full((*kept.shape[:-1], missing), float("inf"))],
                    dim=-1,
                )
            state_dict[contacts_key] = kept
            state_dict[edges_key] = self.edges_of(kept.to(torch.float64)).to(
                dtype=self.edges.dtype
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def require_checkpoint_contact_records(
    wrapper: torch.nn.Module, state_dict: dict[str, Any], prefix: str, *args: Any
) -> None:
    """Require the state of each active clamp when restoring a wrapped model.

    A bare descriptor can take weights from an unbridged source and retain its
    own edges. A complete checkpoint must supply the edges used in inference
    and the contact history used on restart. Explicit forced initialization
    supplies target buffers before loading; a disabled clamp needs neither.
    """
    for name, module in wrapper.named_modules(remove_duplicate=False):
        if isinstance(module, ContactClamp):
            for buffer in ("edges", "contacts"):
                key = f"{prefix}{name}.{buffer}"
                if key not in state_dict:
                    raise ValueError(
                        f"Cannot restore the active contact clamp: missing {key!r}."
                    )
