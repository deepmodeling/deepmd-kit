# SPDX-License-Identifier: LGPL-3.0-or-later
"""Python-side fake / autograd registration for the C++-defined opaque
``deepmd_export::border_op`` and ``deepmd_export::border_op_backward``.

The op schemas and concrete CPU/CUDA implementations are defined in
``source/op/pt/comm/ops.cc`` (registered under explicit dispatch keys so
``torch.export`` records them as opaque external calls instead of
decomposing into the C++ kernel — which would hit ``data_ptr()`` on
FakeTensors and fail).  Defining the schema in C++ also means a
``.pt2`` archive loaded by a pure-C++ process (LAMMPS via
``DeepPotPTExpt``) can dispatch through the registered op without
needing a Python interpreter.

This module adds the Python-only metadata that the ops still need:
    * ``register_fake`` so ``make_fx`` / ``torch.export`` can trace
      through them with FakeTensor inputs.
    * ``register_autograd`` so ``torch.autograd.grad`` (used inside
      ``forward_common_lower_exportable_with_comm``) flows gradients
      through the forward op back to its inputs.

Registration constraints:
    1. Both directions exchange a private contiguous copy in ``comm/ops.cc``.
       Other branches may reuse the input features or upstream gradient.
    2. The fake kernel matches the contiguous output layout, dtype and device.
    3. ``register_autograd`` makes the forward op differentiable; the
       backward callback dispatches to the opaque
       ``deepmd_export::border_op_backward`` op so ``make_fx`` tracing
       through ``autograd.grad`` also sees a black box.
"""

from __future__ import (
    annotations,
)

import torch

_registered: bool = False


def _check_underlying_ops_loaded() -> None:
    """Load native schemas before attaching fake and autograd kernels."""
    import deepmd.pt_expt.runtime.cxx_op  # noqa: F401

    ops = torch.ops.deepmd_export
    if not hasattr(ops, "border_op") or not hasattr(ops, "border_op_backward"):
        raise RuntimeError(
            "torch.ops.deepmd_export.{border_op,border_op_backward} "
            "are not registered. Build libdeepmd_op_pt.so with the communication operators."
        )


# ---------------------------------------------------------------------------
# Fake (meta) impls — let make_fx / torch.export trace through.
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Autograd: route the forward op's backward through the backward op so
# ``make_fx`` tracing through ``torch.autograd.grad`` records both as
# opaque external calls.
# ---------------------------------------------------------------------------


def _border_op_setup_context(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple,
    output: torch.Tensor,
) -> None:
    (
        sendlist,
        sendproc,
        recvproc,
        sendnum,
        recvnum,
        _g1,
        communicator,
        nlocal,
        nghost,
    ) = inputs
    ctx.save_for_backward(
        sendlist,
        sendproc,
        recvproc,
        sendnum,
        recvnum,
        communicator,
        nlocal,
        nghost,
    )


def _border_op_backward(
    ctx: torch.autograd.function.FunctionCtx,
    grad_output: torch.Tensor,
) -> tuple:
    (sendlist, sendproc, recvproc, sendnum, recvnum, communicator, nlocal, nghost) = (
        ctx.saved_tensors
    )
    grad_in = torch.ops.deepmd_export.border_op_backward(
        sendlist,
        sendproc,
        recvproc,
        sendnum,
        recvnum,
        grad_output,
        communicator,
        nlocal,
        nghost,
    )
    return (
        None,
        None,
        None,
        None,
        None,  # sendlist..recvnum
        grad_in,  # g1
        None,
        None,
        None,  # communicator, nlocal, nghost
    )


def _border_op_backward_grad_setup_context(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple,
    output: torch.Tensor,
) -> None:
    (
        sendlist,
        sendproc,
        recvproc,
        sendnum,
        recvnum,
        _grad_g1,
        communicator,
        nlocal,
        nghost,
    ) = inputs
    ctx.save_for_backward(
        sendlist,
        sendproc,
        recvproc,
        sendnum,
        recvnum,
        communicator,
        nlocal,
        nghost,
    )


def _border_op_backward_grad(
    ctx: torch.autograd.function.FunctionCtx,
    grad_output: torch.Tensor,
) -> tuple:
    """Gradient of the reverse-accumulate: the forward broadcast.

    ``border_op_backward`` is the exact transpose of ``border_op`` as a
    linear map over node rows, so its vector-Jacobian product IS
    ``border_op``'s forward walk, which closes the autograd loop of a
    per-node quantity completed across ranks.
    """
    (
        sendlist,
        sendproc,
        recvproc,
        sendnum,
        recvnum,
        communicator,
        nlocal,
        nghost,
    ) = ctx.saved_tensors
    grad_in = torch.ops.deepmd_export.border_op(
        sendlist,
        sendproc,
        recvproc,
        sendnum,
        recvnum,
        grad_output,
        communicator,
        nlocal,
        nghost,
    )
    return (
        None,
        None,
        None,
        None,
        None,  # sendlist..recvnum
        grad_in,  # grad_g1
        None,
        None,
        None,  # communicator, nlocal, nghost
    )


def ensure_comm_registered() -> None:
    """Register border exchange derivatives and fake kernels before tracing."""
    global _registered
    if _registered:
        return
    _check_underlying_ops_loaded()
    try:
        torch.library.register_fake("deepmd_export::border_op")(_border_op_fake)
    except RuntimeError as e:
        if "already has" not in str(e) and "already registered" not in str(e):
            raise
    try:
        torch.library.register_fake("deepmd_export::border_op_backward")(
            _border_op_fake
        )
    except RuntimeError as e:
        if "already has" not in str(e) and "already registered" not in str(e):
            raise
    torch.library.register_autograd(
        "deepmd_export::border_op",
        _border_op_backward,
        setup_context=_border_op_setup_context,
    )
    torch.library.register_autograd(
        "deepmd_export::border_op_backward",
        _border_op_backward_grad,
        setup_context=_border_op_backward_grad_setup_context,
    )
    _registered = True
