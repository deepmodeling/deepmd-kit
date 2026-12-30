# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch form of the contact clamp of a bridged model.

Training batches update the persistent contact record and edge buffers
in place so compiled evaluation graphs see each update. Distributed training
merges the records across ranks.
"""

from typing import (
    Any,
)

import torch
import torch.distributed as dist

from deepmd.dpmodel.neighbor.contact_clamp import (
    CONTACT_RESOLUTION,
)
from deepmd.dpmodel.neighbor.contact_clamp import ContactClamp as ContactClampDP
from deepmd.pt_expt.common import (
    register_dpmodel_mapping,
    torch_module,
)


@torch_module
class ContactClamp(ContactClampDP):
    """Contact clamp whose record and edges are buffers updated in place.

    The clamp acts in training as in evaluation, so a training batch is read
    as the deployed model reads it: the contacts of the fewer frames below an
    edge are read through the clamp. A trainable descriptor observes each
    batch before evaluation. A frozen descriptor retains its contact history
    and the resulting edges.
    """

    frozen: bool = False

    def _use_cuda_record(self, data: torch.Tensor) -> bool:
        return (
            data.is_cuda
            and data.dtype in (torch.float32, torch.float64)
            and self.contacts.dtype == self.start.dtype == torch.float64
            and hasattr(torch.ops.deepmd, "contact_record")
            and torch._C._dispatch_has_kernel_for_dispatch_key(
                "deepmd::contact_record", "CUDA"
            )
        )

    @torch.no_grad()
    def observe_edges(
        self,
        edge_vec: torch.Tensor,
        edge_index: torch.Tensor,
        atype: torch.Tensor,
        edge_mask: torch.Tensor,
        node_frame: torch.Tensor,
    ) -> None:
        """Read both types, the frame and the distance in the minima pass."""
        if self.frozen:
            return
        if (
            not edge_vec.is_contiguous()
            or not self._use_cuda_record(edge_vec)
            or not hasattr(torch.ops.deepmd.contact_record, "graph")
        ):
            super().observe_edges(edge_vec, edge_index, atype, edge_mask, node_frame)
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
                1.0 / CONTACT_RESOLUTION,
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
        if self._use_cuda_record(distance):
            contacts = torch.ops.deepmd.contact_record(
                distance.contiguous(),
                center_type.long().contiguous(),
                neighbor_type.long().contiguous(),
                mask.bool().contiguous(),
                frame.long().contiguous(),
                self.start,
                self.contacts,
                1.0 / CONTACT_RESOLUTION,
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
        # A state written without a clamp, such as an unbridged model that a
        # bridged one is fine-tuned from, records no contacts; the clamp then
        # keeps the empty record and the covalent edges it starts from.
        for name in ("edges", "contacts"):
            state_dict.setdefault(prefix + name, getattr(self, name).detach().clone())
        # A record of another support, such as that of a model fine-tuned with
        # a different ``bridging_support``, keeps its smallest contacts: it is
        # cut to the K smallest or padded with unfilled slots, and the edges
        # follow from it.
        contacts = state_dict[prefix + "contacts"]
        if contacts.shape[-1] != self.support:
            kept = contacts[..., : self.support]
            missing = self.support - kept.shape[-1]
            if missing > 0:
                kept = torch.cat(
                    [kept, kept.new_full((*kept.shape[:-1], missing), float("inf"))],
                    dim=-1,
                )
            state_dict[prefix + "contacts"] = kept
            state_dict[prefix + "edges"] = self.edges_of(kept.to(torch.float64)).to(
                dtype=self.edges.dtype
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


register_dpmodel_mapping(
    ContactClampDP,
    lambda v: ContactClamp.deserialize(v.serialize()),
)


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
                        f"Cannot restore the active contact clamp: missing {key!r}. "
                        "A model trained with a bridging window requires retraining."
                    )


def active_contact_clamps(module: torch.nn.Module) -> list[ContactClamp]:
    """Return the distinct contact clamps that observe training batches."""
    return [m for m in module.modules() if isinstance(m, ContactClamp) and not m.frozen]


@torch.no_grad()
def synchronize_contact_edges(module: torch.nn.Module) -> None:
    """Merge the active contact records of a module over all ranks.

    Each rank observes its own batches, so after the merge every rank holds
    the record, and hence the edges, of all of them. Every rank calls this at
    the same point of every training step, whichever task it trained.

    Parameters
    ----------
    module : torch.nn.Module
        The trained module, possibly wrapped for distributed training.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return
    clamps = active_contact_clamps(module)
    if not clamps:
        return
    flat = torch.cat([clamp.contacts.reshape(-1) for clamp in clamps])
    # Infinite entries mark unfilled slots; the all-gather carries them as is.
    world_size = dist.get_world_size()
    # The collective concatenates the inputs of the ranks into one flat output.
    gathered = flat.new_empty(world_size * flat.numel())
    # PyTorch 2.13 deprecated the old name for this collective.
    all_gather = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
    all_gather(gathered, flat)
    gathered = gathered.reshape(world_size, flat.numel())
    offset = 0
    for clamp in clamps:
        size = clamp.contacts.numel()
        records = gathered[:, offset : offset + size].reshape(-1, *clamp.contacts.shape)
        clamp.adopt(clamp.merged(records))
        offset += size
