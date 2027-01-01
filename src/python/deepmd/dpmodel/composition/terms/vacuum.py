# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolated-atom energies, reference indexing and numerical checks."""

from itertools import (
    chain,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import ml_dtypes
import numpy as np

from deepmd.dpmodel.definition.precision import (
    PRECISION_DICT,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
)
from deepmd.dpmodel.fitting.projection.readout import (
    BaseFitting,
)
from deepmd.dpmodel.nn.state.parameters import (
    parameter_placement,
)
from deepmd.tensors.array_api import (
    Array,
    xp_add_at,
    xp_asarray_nodetach,
    xp_hint_dynamic_size,
    xp_take_rows,
)

if TYPE_CHECKING:
    import torch

    from deepmd.dpmodel.composition.terms.learned import (
        DPAtomicModel,
    )

_LOW_PRECISIONS = frozenset((np.float16, ml_dtypes.bfloat16, np.float32))


def _is_low_precision(module: Any) -> bool:
    """Whether a component declares a floating precision narrower than FP64."""
    precision = getattr(module, "precision", None)
    return (
        isinstance(precision, str)
        and PRECISION_DICT.get(precision.lower()) in _LOW_PRECISIONS
    )


def requires_fp64_reference(atomic: "DPAtomicModel") -> bool:
    """Check whether a fixed reference needs a high-precision working copy."""
    fitting = atomic.fitting_net
    return (
        fitting.uniform_conditioning()
        and any(
            _is_low_precision(module)
            for module in chain(fitting.modules(), atomic.descriptor.modules())
        )
        and atomic.has_builtin_components()
    )


def _vacuum_precision(value: Any) -> Any:
    """Promote lower-precision floating arrays and component precisions to FP64."""
    if isinstance(value, dict):
        # The isolated-site reference uses the original embedding functions.
        return {
            key: "float64" if key == "precision" else _vacuum_precision(item)
            for key, item in value.items()
            if key != "compress" or not isinstance(item, dict)
        }
    if isinstance(value, list):
        return [_vacuum_precision(item) for item in value]
    if (
        isinstance(value, (np.ndarray, np.generic))
        and value.dtype.type in _LOW_PRECISIONS
    ):
        return value.astype(np.float64)
    return value


def static_vacuum_bias(atomic: "DPAtomicModel") -> "torch.Tensor":
    """Return the folded fitting bias on its original device, with shape (ntypes, dim_out).

    A rounding error in the isolated-site energy repeats at every site of
    the same type. Use the model's own descriptor and readout on an isolated
    CPU snapshot without accelerator bindings or tabulation.
    """
    import torch

    with parameter_placement(torch.device("cpu")):
        reference = type(atomic)(
            descriptor=BaseDescriptor.deserialize(
                _vacuum_precision(atomic.descriptor.serialize())
            ),
            fitting=BaseFitting.deserialize(
                _vacuum_precision(atomic.fitting_net.serialize())
            ),
            type_map=atomic.type_map,
            preset_out_bias=atomic.preset_out_bias,
            recorded_vacuum_ref=atomic.fitting_net.vacuum_ref,
            atom_exclude_types=atomic.atom_exclude_types,
        ).eval()
        if not atomic.uses_full_neighbors() and reference.uses_full_neighbors():
            reference.descriptor.select_ranked_neighbors()
        reference._fold_reference_at_model_precision()
        return reference.fitting_net.bias_atom_e.to(atomic.fitting_net.bias_atom_e)


def reference_rows(
    table: Array, atype: Array, reference_index: Array | None = None
) -> Array:
    """Gather a per-type or frame-specific reference for each physical node.

    A final zero row represents invalid types. It also keeps row zero
    addressable when the graph has no counted atoms and the expert
    reference table has no rows.
    """
    xp = array_api_compat.array_namespace(atype)
    device = array_api_compat.device(atype)
    table = xp_asarray_nodetach(xp, table, device=device)
    if reference_index is None:
        valid = (atype >= 0) & (atype < table.shape[0])
        reference_index = xp.where(valid, atype, xp.full_like(atype, table.shape[0]))
    zero = xp.zeros((1, table.shape[1]), dtype=table.dtype, device=device)
    return xp_take_rows(
        xp.concat((table, zero), axis=0),
        xp.astype(reference_index, xp.int64, copy=False),
    )


def frame_reference_indices(
    atype: Array,
    node_frame: Array,
    node_mask: Array | None,
    nframes: int,
    ntypes: int,
) -> tuple[Array, Array]:
    """Return the occupied frame-type keys and the compact row for each node."""
    xp = array_api_compat.array_namespace(atype)
    node_type = xp.maximum(atype, xp.zeros_like(atype))
    # Enumerate occupied (frame, type) pairs in ascending order. The
    # prefix sum gives each node its row in the compact reference table.
    node_key = node_frame * ntypes + node_type
    counted = xp.ones_like(node_type) if node_mask is None else node_mask
    counts = xp_add_at(
        xp.zeros(
            (nframes * ntypes,),
            dtype=xp.int64,
            device=array_api_compat.device(atype),
        ),
        node_key,
        xp.astype(counted, xp.int64),
    )
    present = counts > 0
    keys = xp.nonzero(present)[0]
    xp_hint_dynamic_size(keys)
    rank = xp.cumulative_sum(xp.astype(present, xp.int64)) - 1
    index = xp.take(rank, node_key, axis=0)
    reference_index = xp.maximum(index, xp.zeros_like(index))
    return keys, reference_index


def check_folded_reference(
    expected: np.ndarray,
    total: np.ndarray,
    bias: np.ndarray,
    itemsize: int,
) -> None:
    """Bound the residual at the narrowest precision used by either model stage."""
    residual = float(np.max(np.abs(total - expected)))
    scale = max(
        1.0,
        float(np.max(np.abs(expected))),
        float(np.max(np.abs(bias))),
        float(np.max(np.abs(total))),
    )
    if itemsize < 4:
        tol = 1e-2 * scale
    elif itemsize == 4:
        tol = max(1e-4, 1e-5 * scale)
    else:
        tol = 1e-9 * scale
    if not np.isfinite(residual) or not np.isfinite(tol) or residual > tol:
        raise ValueError(
            "Vacuum reference fold left a non-zero additive energy residual "
            f"at isolated reference atoms: max|res|={residual:.3e} > tol={tol:.1e}"
        )
