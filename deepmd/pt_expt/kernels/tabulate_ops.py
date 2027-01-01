# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pointwise embedding lookup and fake kernels for native tabulation.

These registrations enable torch.export and make_fx to trace through the
compressed forward path, which uses C++ custom ops (tabulate_fusion_se_*).
Without fake implementations, torch.export cannot determine output shapes.

Fake kernels are registered on demand when tracing compressed models.
The native schemas must be visible first. A Python fallback attached to
torch.ops is not a dispatcher operator and cannot accept a fake kernel.
"""

from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import torch
from torch._subclasses.fake_tensor import (
    is_fake,
)
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.compression.tabulate import tabulate_points as _tabulate_points
from deepmd.pt_expt.common import (
    cached_inference_weights,
)
from deepmd.pt_expt.runtime.precision import (
    hvp_method,
)

# Track which ops already have fake implementations so we don't re-register.
_registered: set[str] = set()


def host_table_info(table_info: torch.nn.ParameterList) -> tuple[torch.Tensor, ...]:
    """Read interpolation bounds on the host, as required by native launchers."""
    info = table_info[0]
    # Traced and batched tensors do not represent persistent model storage.
    if (
        info.is_cpu
        or table_info.training
        or torch.compiler.is_compiling()
        or get_proxy_mode() is not None
        or torch._C._are_functorch_transforms_active()
    ):
        return tuple(item.cpu().contiguous() for item in table_info)

    def prepare() -> tuple[torch.Tensor, ...]:
        # A later force evaluation can save these constants for backward,
        # even when the first lookup runs in inference mode.
        with torch.inference_mode(False):
            return tuple(item.detach().cpu().contiguous() for item in table_info)

    # Module.to can replace parameter storage without changing the parameter
    # identity or version. Storage objects distinguish a dtype round trip even
    # when the allocator would otherwise reuse the same addresses.
    layout = tuple(item.untyped_storage() for item in table_info)
    return cached_inference_weights(
        table_info, prepare, device=info.device, layout=layout
    )


def tabulate_points(
    tables: torch.nn.ParameterList,
    table_info: torch.nn.ParameterList,
    x: torch.Tensor,
    *,
    index: int = 0,
    angular: bool = False,
) -> torch.Tensor:
    """Evaluate one embedding per edge or edge pair with shape (npoints, width).

    Native operators access concrete storage and differentiate their backward
    only with respect to the incoming gradient. Symbolic and transformed
    tensors and exact coordinate derivatives use the differentiable spline
    on the same coefficients.
    """
    from deepmd.pt_expt.runtime.cxx_op import (
        has_op,
    )

    op = "tabulate_fusion_se_t_tebd" if angular else "tabulate_fusion_se_r"
    if (
        torch.compiler.is_compiling()
        or get_proxy_mode() is not None
        or torch._C._are_functorch_transforms_active()
        or is_fake(x)
        or hvp_method() == "exact"
        or not has_op(op, x.device)
    ):
        return _tabulate_points(tables, table_info, x, index=index, angular=angular)

    # Singleton neighbor dimensions preserve each point's embedding without
    # padding centers or reducing adjacent entries.
    table = tables[index].contiguous()
    width = table.shape[1] // 6
    info = host_table_info(table_info)[index]
    points = x.reshape(x.shape[0], 1).contiguous()
    if angular:
        values = torch.ops.deepmd.tabulate_fusion_se_t_tebd(
            table, info, points, points.unsqueeze(-1), width
        )[0]
    else:
        values = torch.ops.deepmd.tabulate_fusion_se_r(table, info, points, width)[0]
    return values.reshape(x.shape[0], width)


def _op_exists(name: str) -> bool:
    """Whether ``deepmd::<name>`` is a real (C++-registered) dispatcher op.

    A bare ``hasattr(torch.ops.deepmd, name)`` is not sufficient: when the C++
    custom-op library is absent, the pt descriptor fallbacks monkeypatch a plain
    Python function onto the ``torch.ops.deepmd`` namespace (see e.g.
    ``deepmd/pt/model/descriptor/se_a.py``). That makes ``hasattr`` return True
    while ``register_fake`` still raises "operator does not exist". Only a real
    op resolves to an ``OpOverloadPacket``.
    """
    op = getattr(torch.ops.deepmd, name, None)
    return isinstance(op, torch._ops.OpOverloadPacket)


def _try_register_fake(op_name: str, fn: Callable[..., Any]) -> None:
    """Register a fake implementation, silently skipping if already registered."""
    if op_name in _registered:
        return
    # CompositeImplicitAutograd operators use their decomposition on fake
    # tensors; PyTorch forbids a separate Meta registration for such operators.
    if torch._C._dispatch_has_kernel_for_dispatch_key(
        op_name, "CompositeImplicitAutograd"
    ):
        return
    try:
        torch.library.register_fake(op_name)(fn)
        _registered.add(op_name)
    except RuntimeError as e:
        if "already has" in str(e) or "already registered" in str(e):
            # Op already has an implementation (e.g. C++ library loaded).
            _registered.add(op_name)
        else:
            raise


def ensure_fake_registered() -> None:
    """Register fake implementations for all tabulate custom ops.

    Only registers for ops that are actually loaded as real dispatcher ops
    (i.e., the C++ custom op library is present). Idempotent — safe to call
    multiple times; already-registered ops are skipped via the ``_registered``
    set. Not called at import time: the paths that need fake ops (e.g. the
    compression entry point) call this explicitly after the C++ library loads,
    so that plain pt inference never triggers custom-op registration.
    """
    import deepmd.pt_expt.runtime.cxx_op  # noqa: F401

    # --- tabulate_fusion_se_a ---
    if _op_exists("tabulate_fusion_se_a"):

        def _fake_se_a(
            table: torch.Tensor,
            table_info: torch.Tensor,
            em_x: torch.Tensor,
            em: torch.Tensor,
            last_layer_size: int,
        ) -> list[torch.Tensor]:
            return [table.new_empty([em.size(0), em.size(2), last_layer_size])]

        _try_register_fake("deepmd::tabulate_fusion_se_a", _fake_se_a)

    # --- tabulate_fusion_se_r ---
    if _op_exists("tabulate_fusion_se_r"):

        def _fake_se_r(
            table: torch.Tensor,
            table_info: torch.Tensor,
            em: torch.Tensor,
            last_layer_size: int,
        ) -> list[torch.Tensor]:
            return [table.new_empty([em.size(0), em.size(1), last_layer_size])]

        _try_register_fake("deepmd::tabulate_fusion_se_r", _fake_se_r)

    # --- tabulate_fusion_se_t ---
    if _op_exists("tabulate_fusion_se_t"):

        def _fake_se_t(
            table: torch.Tensor,
            table_info: torch.Tensor,
            em_x: torch.Tensor,
            em: torch.Tensor,
            last_layer_size: int,
        ) -> list[torch.Tensor]:
            return [table.new_empty([em.size(0), last_layer_size])]

        _try_register_fake("deepmd::tabulate_fusion_se_t", _fake_se_t)

    # --- tabulate_fusion_se_t_tebd ---
    if _op_exists("tabulate_fusion_se_t_tebd"):

        def _fake_se_t_tebd(
            table: torch.Tensor,
            table_info: torch.Tensor,
            em_x: torch.Tensor,
            em: torch.Tensor,
            last_layer_size: int,
        ) -> list[torch.Tensor]:
            return [
                table.new_empty([em.size(0), em.size(1), em.size(2), last_layer_size])
            ]

        _try_register_fake("deepmd::tabulate_fusion_se_t_tebd", _fake_se_t_tebd)

    # --- tabulate_fusion_se_atten ---
    if _op_exists("tabulate_fusion_se_atten"):

        def _fake_se_atten(
            table: torch.Tensor,
            table_info: torch.Tensor,
            em_x: torch.Tensor,
            em: torch.Tensor,
            two_embed: torch.Tensor,
            last_layer_size: int,
            is_sorted: bool,
        ) -> list[torch.Tensor]:
            return [table.new_empty([em.size(0), em.size(2), last_layer_size])]

        _try_register_fake("deepmd::tabulate_fusion_se_atten", _fake_se_atten)
