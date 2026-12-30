# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reduce fitting outputs on a flat, optionally padded graph node axis."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import array_api_compat

from deepmd.dpmodel.common import (
    GLOBAL_ENER_FLOAT_PRECISION,
    RESERVED_PRECISION_DICT,
    get_xp_precision,
)
from deepmd.dpmodel.output_def import (
    get_deriv_name,
    get_hessian_name,
    get_reduce_name,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.output_def import (
        FittingOutputDef,
    )


def fit_output_to_model_output_graph(
    fit_ret: dict[str, Array],
    fit_output_def: FittingOutputDef,
    graph: NeighborGraph,
    mask: Array | None = None,
    n_local: Array | None = None,
) -> dict[str, Array]:
    """Reduce fitting outputs over the valid owned nodes in each frame.

    Parameters
    ----------
    fit_ret
        Per-node fitting outputs with shape ``(N, *shape)``, including padding.
    fit_output_def
        Reduction and derivative definitions for each output.
    graph
        Graph whose ``n_node`` counts define the frame boundaries.
    mask
        Optional real-node mask with shape ``(N,)``.
    n_local
        Owned node counts with shape ``(nf,)``. Each frame owns its first
        ``n_local[f]`` nodes. Defaults to ``graph.n_local``, or all non-padding
        nodes if the graph has no halo.

    Returns
    -------
    model_ret
        Unchanged per-node outputs and frame sums or intensive means with
        shape ``(nf, *shape)``. Frames without valid owned nodes contribute
        zero. Derivative placeholders are ``None``.
    """
    from deepmd.dpmodel.neighbor.graph import (
        frame_id_from_n_node,
        node_ownership_mask,
        node_validity_mask,
        segment_sum,
    )

    model_ret = dict(fit_ret)
    fields = fit_output_def.get_data()
    if not any(field.reducible for field in fields.values()):
        return model_ret

    n_node = graph.n_node
    if n_local is None:
        n_local = graph.n_local
    xp = array_api_compat.get_namespace(n_node)
    # The configured energy precision is represented by a NumPy dtype class,
    # which is not accepted as a dtype by every array namespace (notably Torch).
    energy_dtype = get_xp_precision(
        xp, RESERVED_PRECISION_DICT[GLOBAL_ENER_FLOAT_PRECISION]
    )
    nf = n_node.shape[0]
    n_total = next(iter(fit_ret.values())).shape[0]
    frame_id = frame_id_from_n_node(n_node, n_total=n_total)
    valid = (
        node_validity_mask(n_node, n_total)
        if n_local is None
        else node_ownership_mask(n_node, n_local, n_total, frame_id=frame_id)
    )
    if mask is not None:
        valid = valid & xp.astype(mask, xp.bool)
    # Route excluded nodes to a discarded segment so the mask is applied
    # once to node indices, independent of the number and shape of outputs.
    segment_id = xp.where(valid, frame_id, nf)
    count = None
    for kk, vdef in fields.items():
        if not vdef.reducible:
            continue
        kk_redu = get_reduce_name(kk)
        vv_e = xp.astype(fit_ret[kk], energy_dtype, copy=False)
        redu = segment_sum(vv_e, segment_id, nf + 1)[:nf, ...]
        if vdef.intensive:
            if count is None:
                count = (
                    xp.astype(n_node if n_local is None else n_local, energy_dtype)
                    if mask is None
                    else segment_sum(xp.astype(valid, energy_dtype), frame_id, nf)
                )
                count = xp.maximum(count, xp.ones_like(count))
            redu = redu / xp.reshape(count, (nf,) + (1,) * (redu.ndim - 1))
        model_ret[kk_redu] = redu
        if vdef.r_differentiable:
            force, virial = get_deriv_name(kk)
            model_ret[force] = None
            if vdef.c_differentiable:
                model_ret[virial] = None
                model_ret[get_reduce_name(virial)] = None
            if vdef.r_hessian:
                model_ret[get_hessian_name(kk)] = None
    return model_ret
