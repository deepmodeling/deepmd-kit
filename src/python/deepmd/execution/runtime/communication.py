# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exchange node features in physical atom order.

A device send list and a host swap table describe a compact border plan.
The host pointer interface supplies a separate send list for each swap.
A host with its own transport supplies a differentiable row exchange.
"""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from threading import (
    Lock,
)
from typing import (
    TYPE_CHECKING,
    Protocol,
)

import torch

from deepmd.dpmodel.computation import (
    SiteExchange,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )


def supports_exchange(device: torch.device, *, compact: bool) -> bool:
    """Require both directions of the exchange on the deployment device."""
    from deepmd.execution.runtime.cxx_op import (
        has_op,
    )

    namespace, op = (
        ("deepmd", "border_exchange") if compact else ("deepmd_export", "border_op")
    )
    return all(
        has_op(name, device, namespace=namespace, allow_composite=False)
        for name in (op, f"{op}_backward")
    )


_registration = Lock()
_registered_exchanges: set[str] = set()


def _register_exchange(
    name: str,
    fake: Callable,
    setup_context: Callable,
    backward: Callable,
    backward_grad: Callable,
) -> None:
    """Bind an exchange and its adjoint after checking both native schemas."""
    if name in _registered_exchanges:
        return
    with _registration:
        if name in _registered_exchanges:
            return
        from deepmd._library import (
            load,
        )

        load()

        # PyTorch can overwrite existing kernels by default. Check both directions
        # before installing either so a conflict leaves the registry intact.
        operators = ((name, backward), (f"{name}_backward", backward_grad))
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
            torch.library.register_fake(op)(fake)
            torch.library.register_autograd(op, derivative, setup_context=setup_context)
        _registered_exchanges.add(name)


class RowExchange(Protocol):
    """Refresh halo features with an adjoint that accumulates on their owners."""

    def exchange(self, rows: torch.Tensor, /) -> torch.Tensor:
        """Exchange a contiguous matrix of owned and halo features."""
        ...


@dataclass(frozen=True)
class Domain:
    """Ownership and differentiable halo refresh for a partitioned frame.

    The host supplies rows in owned-then-halo order. Its exchange updates
    the halo rows of per-node features and accumulates their adjoints on
    the owners. Forces at image endpoints are returned to the host separately.
    """

    n_local: int
    n_global: int
    exchange: Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class BorderPlan:
    """Describe the halo exchange for one domain of a decomposed frame.

    Owned nodes precede halo nodes. Each message-passing block that reads
    source features refreshes the halo rows from their owners before it
    evaluates the owned nodes. A single domain requires no swaps.

    Parameters
    ----------
    send_nodes
        Node indices in swap order with shape (M,), int32, on the graph
        device. Entries beyond the sum of the send counts are unused.
    swaps
        CPU int32 table with shape (nswap, 5). Each row contains the send
        and receive ranks, send and receive counts and first receive index.
        Pass a prepared tensor or a full alias on every rank to preserve its
        schedule. Cloning copies the original table, discards pruning and
        makes the exchange read the supplied send list again.
    communicator
        Address of the MPI_Comm handle in a one-element int64 CPU tensor.
        Zero denotes a single process.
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

    def exchange(self, rows: torch.Tensor) -> torch.Tensor:
        """Refresh halo features from their owners.

        The backward pass accumulates each halo gradient on its owner
        and clears the corresponding halo row.

        Parameters
        ----------
        rows
            Node feature with shape ``(N, W)``, float32 or float64, on the
            device of the send list.

        Returns
        -------
        torch.Tensor
            A contiguous copy of ``rows`` whose halo rows hold the rows of
            the atoms they image.
        """
        ensure_border_exchange_registered()
        return torch.ops.deepmd.border_exchange(
            rows, self.send_nodes, self.swaps, self.communicator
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
    _register_exchange(
        "deepmd::border_exchange",
        _border_exchange_fake,
        _border_exchange_setup_context,
        _border_exchange_backward,
        _border_exchange_backward_grad,
    )


def _exchange_rows(
    rows: torch.Tensor, comm_dict: dict[str, torch.Tensor] | RowExchange
) -> torch.Tensor:
    """Exchange one row per physical atom, with owned atoms first per frame."""
    if not isinstance(comm_dict, dict):
        return comm_dict.exchange(rows.contiguous())
    if "has_spin" in comm_dict:
        raise NotImplementedError("Graph exchange does not accept dense spin metadata.")
    owners = comm_dict.get("owner_index")
    if owners is not None:
        mapped = rows.index_select(0, owners)
        if rows.shape[0] == owners.shape[0]:
            return mapped
        # Isolated reference nodes follow the physical rows and remain local.
        return torch.cat((mapped, rows[owners.shape[0] :]), dim=0)

    ensure_comm_registered()
    return torch.ops.deepmd_export.border_op(
        comm_dict["send_list"],
        comm_dict["send_proc"],
        comm_dict["recv_proc"],
        comm_dict["send_num"],
        comm_dict["recv_num"],
        rows,
        comm_dict["communicator"],
        comm_dict["nlocal"],
        comm_dict["nghost"],
    )


def exchange_graph_rows(
    rows: torch.Tensor, comm_dict: dict[str, torch.Tensor] | RowExchange | SiteExchange
) -> torch.Tensor:
    """Refresh halo features in graph node order.

    Parameters
    ----------
    rows
        Node features with shape (N, W), including halo sites and any
        isolated reference nodes.
    comm_dict
        A row exchange or a dictionary of communication tensors.
        Local images use an ``owner_index`` mapping every physical row to
        its owner on the flat batch axis. MPI uses the send and receive
        lists of one frame. A site exchange maps both nodes of each
        physical atom to a single transport row.

    Returns
    -------
    torch.Tensor
        Features in the original site order with halo rows from their owners.
    """
    if not isinstance(comm_dict, SiteExchange):
        return _exchange_rows(rows, comm_dict)
    site_index = comm_dict.pairs

    # The exchange packs each atom's two sites into one feature row.
    # Keeping the atom axis intact in both directions prevents Inductor
    # from specializing its length when repartitioning (2*M, W) as (M, 2*W).
    # Isolated vacuum references outside site_index remain local.
    paired = rows[site_index]
    received = _exchange_rows(paired.flatten(1), comm_dict.physical)
    return rows.index_put((site_index,), received.reshape_as(paired))


def _border_op_fake(
    sendlist: torch.Tensor,
    sendproc: torch.Tensor,
    recvproc: torch.Tensor,
    sendnum: torch.Tensor,
    recvnum: torch.Tensor,
    rows: torch.Tensor,
    communicator: torch.Tensor,
    nlocal: torch.Tensor,
    nghost: torch.Tensor,
) -> torch.Tensor:
    return rows.new_empty(rows.shape)


def _border_op_setup_context(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple,
    output: torch.Tensor,
) -> None:
    # Both directions are linear in the feature rows (argument 5). Their
    # adjoints need only the communication plan, independent of row width.
    ctx.save_for_backward(*inputs[:5], *inputs[6:])


def _border_op_backward(
    ctx: torch.autograd.function.FunctionCtx,
    grad_output: torch.Tensor,
) -> tuple:
    """Sum ghost gradients into the corresponding owner rows."""
    plan = ctx.saved_tensors
    grad_in = torch.ops.deepmd_export.border_op_backward(
        *plan[:5], grad_output, *plan[5:]
    )
    return None, None, None, None, None, grad_in, None, None, None


def _border_op_backward_grad(
    ctx: torch.autograd.function.FunctionCtx,
    grad_output: torch.Tensor,
) -> tuple:
    """The adjoint of reverse accumulation broadcasts the owner rows."""
    plan = ctx.saved_tensors
    grad_in = torch.ops.deepmd_export.border_op(*plan[:5], grad_output, *plan[5:])
    return None, None, None, None, None, grad_in, None, None, None


def ensure_comm_registered() -> None:
    """Register both derivatives of the host pointer exchange before tracing."""
    _register_exchange(
        "deepmd_export::border_op",
        _border_op_fake,
        _border_op_setup_context,
        _border_op_backward,
        _border_op_backward_grad,
    )
