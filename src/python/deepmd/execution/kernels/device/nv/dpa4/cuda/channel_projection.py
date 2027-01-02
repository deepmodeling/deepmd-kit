# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frozen FP32 channel maps with a row-independent accumulation order."""

import torch

from deepmd.execution.kernels.matching.registration import (
    bind_operator,
)

OPERATOR = "dpa4_channel_projection"


def _fake(a: torch.Tensor, b: torch.Tensor, left: bool) -> torch.Tensor:
    torch._check(a.shape[-1] == b.shape[-2])
    return a.new_empty((*a.shape[:-1], b.shape[-1]))


bind_operator(OPERATOR, _fake)

_aten = torch.ops.aten
_WEIGHT_OPS = (
    _aten.alias.default,
    _aten.view.default,
    _aten.permute.default,
    _aten.unsqueeze.default,
    _aten.expand.default,
    _aten.t.default,
    _aten.transpose.int,
    _aten.index_select.default,
)
# Array API take normalizes negative indices before selecting degree weights.
_INDEX_OPS = (_aten.where.self, _aten.lt.Scalar, _aten.add.Tensor)


def _channel_map(node: torch.fx.Node, weights: set[torch.fx.Node]) -> bool | None:
    """Return the weight side for a variable number of independent dots."""
    if node.target not in (_aten.mm.default, _aten.bmm.default):
        return None
    a, b = node.args
    # A column-major input to mm can give W @ G.T in the physical pullback.
    left = a in weights and b.target == _aten.t.default
    x, w = (b, a) if left else (a, b)
    if w not in weights:
        return None
    values, matrix = x.meta["val"], w.meta["val"]
    if values.dtype != torch.float32 or matrix.dtype != torch.float32:
        return None
    if not all(isinstance(d, int) for d in matrix.shape):
        return None
    if matrix.ndim == 3 and (
        matrix.shape[0] != 1
        or not isinstance(values.shape[0], int)
        or values.shape[0] != 1
    ):
        return None
    # The input's channel dimension can remain symbolic even when the
    # frozen weight determines it through the matrix product constraint.
    axis = -1 if left else -2
    rows, inner = values.shape[axis], matrix.shape[axis]
    # A single product has no addition order. Static rows cannot change
    # between ranks and include frame conditions and reference states.
    if isinstance(rows, int) or inner <= 1:
        return None
    return left


def lower(graph: torch.fx.GraphModule) -> None:
    """Select channel projections after expanding the physical pullback."""
    # A native dependency changes the required exchange interface. Keep a
    # portable domain portable even when unused kernels were bound.
    live = set()
    for node in reversed(graph.graph.nodes):
        if node.op == "output" or node in live:
            live.update(node.all_input_nodes)
    if not any(
        isinstance(node.target, torch._ops.OpOverload)
        and node.target.namespace == "deepmd"
        for node in live
    ):
        return
    constants = set()
    weights = set()
    changed = False
    for node in graph.graph.nodes:
        if node not in live:
            continue
        if node.op == "get_attr":
            value = getattr(graph, node.target)
            if isinstance(value, torch.Tensor) and not value.requires_grad:
                constants.add(node)
                if isinstance(value, torch.nn.Parameter):
                    weights.add(node)
        elif node.target in _WEIGHT_OPS or node.target in _INDEX_OPS:
            if constants.issuperset(node.all_input_nodes):
                constants.add(node)
                if node.target in _WEIGHT_OPS and node.args[0] in weights:
                    weights.add(node)
        elif (left := _channel_map(node, weights)) is not None:
            node.target = torch.ops.deepmd.dpa4_channel_projection.default
            node.args = (*node.args, left)
            changed = True
    if changed:
        graph.recompile()
