# SPDX-License-Identifier: LGPL-3.0-or-later
"""Register and apply compact exchange plans for local images."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from threading import (
    Lock,
)

import torch


def check_local_communicator(communicator: torch.Tensor) -> None:
    """Reject non-local handles before evaluating a compact frame."""
    if (
        communicator.device.type != "cpu"
        or communicator.dtype != torch.int64
        or communicator.numel() != 1
        or communicator.item() != 0
    ):
        raise ValueError("Expected a zero communicator in a single int64 CPU slot.")


def supports_exchange(device: torch.device) -> bool:
    """Require both directions of the exchange on the deployment device."""
    from deepmd.execution.kernels.matching.registration import (
        has_op,
    )

    return all(
        has_op(name, device, allow_composite=False)
        for name in ("border_exchange", "border_exchange_backward")
    )


_registration = Lock()
_registered = False


@dataclass(frozen=True)
class BorderPlan:
    """Describe the local image exchange of one physical frame.

    Owned nodes precede halo nodes. Each message-passing block that reads
    source features refreshes the halo rows from their owners before it
    evaluates the owned nodes. Frames without images require no swaps.

    Parameters
    ----------
    send_nodes
        Node indices in swap order with shape (M,), int32, on the graph
        device. Entries beyond the sum of the send counts are unused.
    swaps
        CPU int32 table with shape (nswap, 5). Each row contains the send
        and receive ranks, send and receive counts and first receive index.
        Each nonempty swap has rank zero at both ends and equal counts.
        Pass a prepared tensor or a full alias to preserve its
        schedule. Cloning copies the original table, discards pruning and
        makes the exchange read the supplied send list again.
    communicator
        One-element int64 CPU tensor containing zero. Hosts supply their own
        row exchange for communication between physical domains.
    """

    send_nodes: torch.Tensor
    swaps: torch.Tensor
    communicator: torch.Tensor

    @classmethod
    def single_domain(cls, device: torch.device) -> BorderPlan:
        """Return the plan of a node set without halo nodes."""
        return cls(
            send_nodes=torch.zeros(2, dtype=torch.int32, device=device),
            swaps=torch.zeros(0, 5, dtype=torch.int32, device="cpu"),
            communicator=torch.zeros(1, dtype=torch.int64, device="cpu"),
        )

    def exchange(
        self, rows: torch.Tensor, *, accumulation_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """Refresh halo features from their owners.

        The backward pass accumulates each halo gradient on its owner
        and clears the corresponding halo row.

        Parameters
        ----------
        rows
            Node feature with shape ``(N, W)``, float32 or float64, on the
            device of the send list.
        accumulation_dtype
            Optional precision for the local gather and its transpose.

        Returns
        -------
        torch.Tensor
            A contiguous copy of ``rows`` whose halo rows hold the rows of
            the atoms they image.
        """
        ensure_border_exchange_registered()
        return torch.ops.deepmd.border_exchange(
            rows.to(dtype=accumulation_dtype),
            self.send_nodes,
            self.swaps,
            self.communicator,
        )


def _border_exchange_fake(
    rows: torch.Tensor,
    send_nodes: torch.Tensor,
    swaps: torch.Tensor,
    communicator: torch.Tensor,
) -> torch.Tensor:
    del send_nodes, swaps, communicator
    return rows.new_empty(rows.shape)


def _border_exchange_setup_context(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple[torch.Tensor, ...],
    output: torch.Tensor,
) -> None:
    del output
    _, send_nodes, swaps, communicator = inputs
    ctx.save_for_backward(send_nodes, swaps, communicator)


def _border_exchange_backward(
    ctx: torch.autograd.function.FunctionCtx, gradient: torch.Tensor
) -> tuple[torch.Tensor, None, None, None]:
    rows = torch.ops.deepmd.border_exchange_backward(gradient, *ctx.saved_tensors)
    return rows, None, None, None


def _border_exchange_backward_grad(
    ctx: torch.autograd.function.FunctionCtx, gradient: torch.Tensor
) -> tuple[torch.Tensor, None, None, None]:
    """The transpose of reverse accumulation refreshes the same halo rows."""
    rows = torch.ops.deepmd.border_exchange(gradient, *ctx.saved_tensors)
    return rows, None, None, None


def ensure_border_exchange_registered() -> None:
    """Register both derivatives of the compact exchange before tracing."""
    global _registered
    if _registered:
        return
    with _registration:
        if _registered:
            return
        from deepmd.execution.runtime.native import (
            load,
        )

        load()
        operators = (
            ("deepmd::border_exchange", _border_exchange_backward),
            ("deepmd::border_exchange_backward", _border_exchange_backward_grad),
        )
        # Check both directions before installing either so a conflict leaves
        # the registry intact.
        for op, _ in operators:
            if not torch._C._dispatch_has_kernel(op):
                raise RuntimeError(
                    f"The loaded DeePMD-kit operator library lacks {op}. "
                    "Build the native library with the communication operators."
                )
            for key in ("Meta", "Autograd"):
                if torch._C._dispatch_has_kernel_for_dispatch_key(op, key):
                    raise RuntimeError(f"{op} already has a registered {key} kernel.")
        for op, derivative in operators:
            torch.library.register_fake(op)(_border_exchange_fake)
            torch.library.register_autograd(
                op, derivative, setup_context=_border_exchange_setup_context
            )
        _registered = True


@dataclass(frozen=True, slots=True)
class HostExchange:
    """Map physical image rows to their local owners on the flat batch axis."""

    tensors: dict[str, torch.Tensor]

    def __post_init__(self) -> None:
        if "has_spin" in self.tensors:
            raise NotImplementedError(
                "Graph exchange does not accept dense spin metadata."
            )
        if "owner_index" not in self.tensors:
            raise ValueError(
                "Local images require owner_index. Pass a row exchange for remote rows."
            )

    @property
    def owner_index(self) -> torch.Tensor:
        return self.tensors["owner_index"]

    def exchange(
        self, rows: torch.Tensor, /, *, accumulation_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """Refresh physical rows and preserve the isolated reference rows."""
        owners = self.owner_index
        rows = rows.to(dtype=accumulation_dtype)
        mapped = rows.index_select(0, owners)
        if rows.shape[0] == owners.shape[0]:
            return mapped
        return torch.cat((mapped, rows[owners.shape[0] :]), dim=0)
