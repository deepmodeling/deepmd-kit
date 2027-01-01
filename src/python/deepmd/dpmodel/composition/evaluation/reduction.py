# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reduce fitting outputs on a flat, optionally padded graph node axis."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import array_api_compat

from deepmd.dpmodel.definition.precision import (
    GLOBAL_ENER_FLOAT_PRECISION,
    RESERVED_PRECISION_DICT,
    get_xp_precision,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    ModelOutputDef,
    check_deriv,
    get_reduce_name,
)
from deepmd.dpmodel.neighbor.local.graph import (
    frame_id_from_n_node,
    node_ownership_mask,
    node_validity_mask,
)
from deepmd.tensors.segments import (
    segment_sum,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.fitting.projection.site_outputs import (
        FittingOutputDef,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


def reduce_atomic_outputs(
    fit_ret: dict[str, Array],
    fit_output_def: FittingOutputDef,
    n_node: Array,
    *,
    node_capacity: int,
    mask: Array | None = None,
    n_local: Array | None = None,
    graph_n_local: Array | None = None,
    scalar_sum: Callable[[Array, Array], Array] | None = None,
    moment_rows: dict[str, Array] | None = None,
) -> tuple[dict[str, Array], Array | None]:
    """Reduce only the participating owned nodes of each frame.

    The per-node outputs retain their input layout. A halo node contributes
    no local energy but may receive a force from an owned center. Intensive
    means count the same sites as the numerator. An empty frame contributes
    zero, with a zero pullback to every input row.

    Parameters
    ----------
    fit_ret
        Node predictions with shape (N, *shape) on a shared node axis.
        An atomic model has already zeroed every row excluded by its
        ``mask`` output. The mask supplies the denominator of a mean.
    fit_output_def
        Fitting fields, component shapes and reductions.
    n_node
        Counts with shape (nf,), including halo nodes and excluding padding.
    node_capacity
        Input node-axis extent N, including padding.
    mask
        Optional selection with shape (N,) to apply to raw fitting rows.
    n_local
        Explicit override for the owned prefix lengths with shape (nf,).
    graph_n_local
        Owned prefixes in the input graph. Only raw fitting rows need
        this filter. An explicit mask selects raw rows even if fit_ret
        also contains a mask.
    scalar_sum
        Optional segmented reduction of scalar rows with shape (N, 1).
        It consumes the frame counts directly and ignores trailing padding.
    moment_rows
        If supplied, collect each site's contribution to a strain-dependent
        total for its first moment. Means include the inverse frame count.

    Returns
    -------
    dict
        Node outputs and their frame reductions.
    Array or None
        Contributor counts with shape (nf,) for intensive fields, or None
        when no mean is requested. A zero count marks an undefined mean.
    """
    result = dict(fit_ret)
    fields = [field for field in fit_output_def.values() if field.reducible]
    if not fields:
        return result, None

    raw_rows = mask is not None or "mask" not in fit_ret
    if n_local is None and raw_rows:
        n_local = graph_n_local
    xp = array_api_compat.array_namespace(n_node)
    dtype = get_xp_precision(xp, RESERVED_PRECISION_DICT[GLOBAL_ENER_FLOAT_PRECISION])
    nf = n_node.shape[0]
    # Counts and scalar predictions share the same frame reduction. Explicit
    # node indices are needed only for halo ownership or an indexed scatter.
    if any(field.shape != [1] for field in fields):
        scalar_sum = None
    frame = None
    valid = None
    if (
        n_local is not None
        or scalar_sum is None
        or (moment_rows is not None and raw_rows)
    ):
        frame = frame_id_from_n_node(n_node, n_total=node_capacity)
        valid = (
            node_validity_mask(n_node, node_capacity)
            if n_local is None
            else node_ownership_mask(n_node, n_local, node_capacity, frame_id=frame)
        )
    # A raw selection filters both values and counts. Finalized atomic
    # predictions need their participation mask only to count a mean.
    needs_count = any(field.intensive for field in fields)
    participants = mask
    if participants is None and needs_count:
        participants = fit_ret.get("mask")
    if participants is not None:
        live = xp.reshape(
            xp.astype(participants, xp.bool, copy=False), (node_capacity,)
        )
        participants = live if valid is None else valid & live
        if mask is not None:
            valid = participants

    def sum_rows(data: Array) -> Array:
        if scalar_sum is not None:
            total = scalar_sum(xp.reshape(data, (node_capacity, 1)), n_node)
            return xp.reshape(total, (nf, *data.shape[1:]))
        # For a single physical frame the validity mask already excludes
        # capacity padding. A scatter would address the same slot in every lane.
        if isinstance(nf, int) and nf == 1:
            return xp.sum(data, axis=0, keepdims=True, dtype=data.dtype)
        return segment_sum(data, frame, nf)

    count = None
    if needs_count:
        if participants is None:
            sizes = n_node if n_local is None else n_local
            count = xp.astype(sizes, dtype)
        else:
            count = sum_rows(xp.astype(participants, dtype))
        divisor = xp.clip(count, min=1.0)

    for field in fields:
        values = xp.astype(fit_ret[field.name], dtype, copy=False)
        trailing = (1,) * (values.ndim - 1)
        if valid is not None:
            keep = xp.reshape(valid, (node_capacity, *trailing))
            values = xp.where(keep, values, 0.0)
        total = sum_rows(values)
        if field.intensive:
            total = total / xp.reshape(divisor, (nf, *trailing))
        result[get_reduce_name(field.name)] = total
        if moment_rows is not None and field.c_differentiable:
            if field.intensive:
                if frame is None:
                    frame = frame_id_from_n_node(n_node, n_total=node_capacity)
                weights = xp.take(divisor, frame, axis=0)
                values = values / xp.reshape(weights, (node_capacity, *trailing))
            moment_rows[field.name] = values
    return result, count


def fit_output_to_model_output_graph(
    fit_ret: dict[str, Array],
    fit_output_def: FittingOutputDef,
    graph: NeighborGraph,
    mask: Array | None = None,
    n_local: Array | None = None,
) -> dict[str, Array | None]:
    """Return reference predictions with unavailable derivatives set to None."""
    result, _ = reduce_atomic_outputs(
        fit_ret,
        fit_output_def,
        graph.n_node,
        node_capacity=next(iter(fit_ret.values())).shape[0],
        mask=mask,
        n_local=n_local,
        graph_n_local=graph.n_local,
    )
    for field in ModelOutputDef(fit_output_def).values():
        if check_deriv(field):
            result[field.name] = None
    return result
