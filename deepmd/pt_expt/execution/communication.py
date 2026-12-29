# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exchange node features using the physical atom communication plan.

The CPU and CUDA kernels in ``source/op/pt/comm/ops.cc`` exchange a private
contiguous copy in both directions. Fake and autograd kernels keep each
direction opaque to tracing and allow a C++ process to run the exported
program without a Python interpreter.
"""

from __future__ import (
    annotations,
)

import torch

from deepmd.pt_expt.neighbor.canonical_graph import (
    BorderPlan,
)
from deepmd.pt_expt.neighbor.virtual import (
    concat_switch_virtual,
)

_registered: bool = False


def _exchange_rows(
    rows: torch.Tensor, comm_dict: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Exchange one row per physical atom, with owned atoms first per frame."""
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
    rows: torch.Tensor, comm_dict: dict[str, torch.Tensor] | BorderPlan
) -> torch.Tensor:
    """Refresh halo features in graph node order.

    Parameters
    ----------
    rows
        Node features with shape (N, W), including halo sites and any
        isolated reference nodes.
    comm_dict
        A device border plan or a dictionary of communication tensors.
        Local images use an ``owner_index`` mapping every physical row to
        its owner on the flat batch axis. MPI uses the send and receive
        lists of one frame. For paired sites, ``site_index`` with shape
        (M, 2) gives the real and virtual node of each physical atom.

    Returns
    -------
    torch.Tensor
        Features in the original site order with halo rows from their owners.
    """
    if isinstance(comm_dict, BorderPlan):
        return comm_dict.exchange(rows.contiguous())
    if "has_spin" in comm_dict:
        raise NotImplementedError("Graph exchange does not accept dense spin metadata.")
    site_index = comm_dict.get("site_index")
    if site_index is None:
        return _exchange_rows(rows, comm_dict)

    # Exchange both channels together so the reverse exchange accumulates
    # each site's gradients on the corresponding site of its owner. Isolated
    # vacuum references after the halo remain local in both directions.
    sites = site_index.flatten()
    packed = rows.index_select(0, sites).reshape(site_index.shape[0], 2 * rows.shape[1])
    received = _exchange_rows(packed, comm_dict).reshape(sites.shape[0], rows.shape[1])
    return rows.index_copy(0, sites, received)


def exchange_extended_rows(
    local: torch.Tensor, comm_dict: dict[str, torch.Tensor], nall: int, nloc: int
) -> torch.Tensor:
    """Extend local features to the neighbor-list atom axis.

    The input has shape (1, nloc, W) and the result has shape (1, nall, W).
    With virtual spin, both counts include the virtual sites. Real and
    virtual rows share one physical exchange and retain their separate
    local and ghost blocks in the result.
    """
    if local.shape[0] != 1:
        raise RuntimeError(
            f"Exchange with comm_dict only supports nf=1 (got nf={local.shape[0]})."
        )
    rows = local[0]
    has_spin = "has_spin" in comm_dict
    if has_spin:
        nloc, nall = nloc // 2, nall // 2
        rows = torch.cat(rows.split([nloc, nloc]), dim=1)
    padded = torch.nn.functional.pad(rows, (0, 0, 0, nall - nloc))
    exchanged = _exchange_rows(padded, comm_dict).unsqueeze(0)
    if has_spin:
        real, virtual = exchanged.split([local.shape[-1], local.shape[-1]], dim=2)
        return concat_switch_virtual(real, virtual, nloc)
    return exchanged


def _check_underlying_ops_loaded() -> None:
    """Load native schemas before attaching fake and autograd kernels."""
    import deepmd.pt_expt.runtime.cxx_op  # noqa: F401

    ops = torch.ops.deepmd_export
    if not hasattr(ops, "border_op") or not hasattr(ops, "border_op_backward"):
        raise RuntimeError(
            "torch.ops.deepmd_export.{border_op,border_op_backward} "
            "are not registered. Build libdeepmd_op_pt.so with the communication operators."
        )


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
    """Register border exchange derivatives and fake kernels before tracing."""
    global _registered
    if _registered:
        return
    _check_underlying_ops_loaded()
    for op, backward in (
        ("deepmd_export::border_op", _border_op_backward),
        ("deepmd_export::border_op_backward", _border_op_backward_grad),
    ):
        try:
            torch.library.register_fake(op)(_border_op_fake)
        except RuntimeError as e:
            if "already has" not in str(e) and "already registered" not in str(e):
                raise
        torch.library.register_autograd(
            op, backward, setup_context=_border_op_setup_context
        )
    _registered = True
