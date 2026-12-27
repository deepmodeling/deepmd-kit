# SPDX-License-Identifier: LGPL-3.0-or-later
"""Label availability and reductions for frame, atom and pair objectives.

Optional labels carry a scalar availability flag for a homogeneous batch or
a boolean vector for a mixed batch. A term requiring several labels uses
their intersection, restricted to real frames. Each objective keeps its own
count. Missing data is masked before nonlinear operations so placeholders
cannot affect values or gradients.

* Frame labels (energy, virial, generalized force) have a fixed component
  count. Each valid frame contributes one component mean.
* Atomic labels (force, atomic energy, local spectra and tensors) are pooled
  across frames. For ``d`` components per site and frame sums ``S_f``, the
  denominator is ``d * sum_f(N_f)``. Averaging individual frame means would
  instead overweight atoms in smaller frames. The conventions coincide when
  all frame sizes agree.
* A Cartesian Hessian labels pairs of atoms. Each matrix is normalized by
  its own number of entries before averaging over frames, avoiding a
  quadratic dependence of the frame weight on its size.

The Array API implementation preserves device placement and differentiation.
"""

from collections.abc import (
    Mapping,
)
from typing import (
    Any,
    cast,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.neighbor.graph.graph import (
    frame_id_from_n_node,
)
from deepmd.dpmodel.neighbor.graph.segment import (
    segment_sum,
)


def _as_mask(value: Array | float) -> Array | bool:
    if isinstance(value, (int, float)) or (
        array_api_compat.is_numpy_array(value) and value.ndim == 0
    ):
        return bool(value)
    xp = array_api_compat.array_namespace(value)
    return xp.astype(value, xp.bool, copy=False)


def label_frames(labels: Mapping[str, Any], *keys: str) -> Array | bool:
    """Intersect available labels and real frames for one loss term.

    Homogeneous batches keep a scalar flag. A mixed field or a frame mask
    produces a boolean array with shape (nf,). The intersection is taken
    before reducing over frames, since dependent labels must occur together.
    """
    mask = labels.get("frame_mask")
    if mask is not None:
        mask = _as_mask(mask)
    for key in keys:
        found = _as_mask(labels.get("find_" + key, False))
        mask = found if mask is None else mask & found
    return True if mask is None else mask


def has_labels(frames: Array | bool) -> Array | bool:
    """Return a scalar availability flag on the original device."""
    if getattr(frames, "ndim", 0) == 0:
        return frames
    return array_api_compat.array_namespace(frames).any(frames)


def frame_atom_counts(
    model: Mapping[str, Array], dtype: Any, frame_id: Array | None = None
) -> Array | None:
    """Count included sites per frame, or return None for a uniform dense batch."""
    mask = model.get("mask")
    n_node = model.get("n_node")
    if mask is None:
        if n_node is None:
            return None
        xp = array_api_compat.array_namespace(n_node)
        return xp.astype(n_node, dtype, copy=False)
    xp = array_api_compat.array_namespace(mask)
    included = xp.astype(mask, dtype, copy=False)
    if n_node is None:
        return xp.sum(included, axis=-1)
    if frame_id is None:
        frame_id = frame_id_from_n_node(n_node, n_total=mask.shape[0])
    return segment_sum(xp.reshape(included, (-1,)), frame_id, n_node.shape[0])


def label_atoms(
    frames: Array | bool,
    mask: Array | None,
    natoms: int,
    frame_id: Array | None = None,
) -> Array | bool:
    """Map frame availability to the flat node axis and intersect site validity.

    A rectangular frame occupies ``natoms`` consecutive rows. In a ragged
    batch each row carries the index of its source frame in ``frame_id``.
    Homogeneous labels require neither a gather nor an expanded frame mask.
    """
    nodes = frames
    if getattr(frames, "ndim", 0):
        xp = array_api_compat.array_namespace(frames)
        if frame_id is None:
            if mask is not None:
                active = xp.reshape(_as_mask(mask), (frames.shape[0], -1))
                return xp.reshape(active & frames[:, None], (-1,))
            nodes = xp.reshape(
                xp.broadcast_to(frames[:, None], (frames.shape[0], natoms)), (-1,)
            )
        else:
            nodes = xp.take(frames, frame_id, axis=0)
    if mask is None:
        return nodes
    xp = array_api_compat.array_namespace(mask)
    active = xp.reshape(_as_mask(mask), (-1,))
    return active if nodes is True else active & nodes


def mask_rows(values: Array, mask: Array | bool | None, *, fill: float = 0.0) -> Array:
    """Fill unobserved rows before nonlinear operations and differentiation.

    A scalar mask applies to every row. Selecting the residual before squaring
    prevents a nonfinite placeholder from entering the derivative of a square.
    """
    if mask is None or mask is True:
        return values
    xp = array_api_compat.array_namespace(values)
    if mask is False:
        mask = xp.zeros((), dtype=xp.bool, device=array_api_compat.device(values))
    if mask.ndim:
        mask = xp.reshape(mask, (-1,) + (1,) * (values.ndim - 1))
    return xp.where(mask, values, fill)


def observed_mean(elem: Array, rows: Array | bool | None) -> Array:
    """Average errors whose missing rows are already zero.

    ``elem`` has shape (N,) or (N, d). Nonlinear errors are evaluated on
    selected residuals, so the mask is needed only for the denominator.
    """
    xp = array_api_compat.array_namespace(elem)
    if not getattr(rows, "ndim", 0):
        return xp.mean(elem)
    # A single force batch can exceed the finite FP16 range in its
    # component count alone. Accumulate the numerator at the same precision.
    dtype = xp.float32 if xp.finfo(elem.dtype).bits < 32 else elem.dtype
    # A single scalar has denominator one even for an empty selection.
    if elem.shape == (1,):
        return xp.reshape(xp.astype(elem, dtype, copy=False), ())
    count = xp.sum(xp.astype(rows, dtype, copy=False))
    if elem.ndim > 2:
        elem = xp.reshape(elem, (elem.shape[0], -1))
    if elem.ndim == 2:
        count = count * elem.shape[1]
    # Empty selections have a zero numerator. The denominator stays positive
    # even in reverse-mode differentiation of an empty selection.
    return xp.sum(elem, dtype=dtype) / xp.clip(count, 1.0, None)


def masked_frame_mean(elem: Array, frame_mask: Array | bool | None = None) -> Array:
    """Average over labeled frames, omitting graph-capacity padding."""
    if frame_mask is None:
        return array_api_compat.array_namespace(elem).mean(elem)
    per_frame = per_frame_component_mean(elem) if elem.ndim > 1 else elem
    return observed_mean(mask_rows(per_frame, frame_mask), frame_mask)


def safe_vector_norm(value: Array, axis: int = -1) -> Array:
    """Return the Euclidean norm with the zero subgradient at the origin.

    The square root sees a strictly positive argument even for a zero vector,
    keeping masked padding differentiable under nested reverse-mode transforms.
    Nonzero vectors retain the exact Euclidean norm without an epsilon offset.
    """
    xp = array_api_compat.array_namespace(value)
    squared = xp.sum(value * value, axis=axis)
    zero = squared == 0
    safe_squared = xp.where(zero, xp.ones_like(squared), squared)
    return xp.where(zero, xp.zeros_like(squared), xp.sqrt(safe_squared))


def absolute_error(value: Array) -> Array:
    """Return absolute real residuals with the zero subgradient at exact fits.

    Strict signs make the derivative convention independent of the backend's
    ``abs`` implementation. An exactly fitted label contributes no gradient.
    """
    xp = array_api_compat.array_namespace(value)
    return xp.where(
        value == 0, xp.zeros_like(value), xp.where(value > 0, value, -value)
    )


def smooth_l1_error(residual: Array, beta: float) -> Array:
    """Evaluate smooth L1 elementwise with a nonnegative transition point.

    At beta zero, the loss is the absolute error with zero subgradient at
    an exact fit. Branching on the scalar beta keeps division by zero out
    of the gradient graph even for an unselected quadratic branch.
    """
    if beta == 0:
        return absolute_error(residual)
    xp = array_api_compat.array_namespace(residual)
    magnitude = xp.abs(residual)
    return xp.where(magnitude < beta, 0.5 * residual**2 / beta, magnitude - 0.5 * beta)


def masked_atom_mean(elem: Array, maskf: Array, ncomp: int) -> Array:
    """Pool contributions over all real atomic components in the batch.

    The unmasked ``elem`` has shape (*node_shape, ncomp), with one inclusion
    flag per node. Both rectangular and flat ragged node axes are accepted.
    """
    xp = array_api_compat.array_namespace(elem)
    values = xp.reshape(elem, (-1, ncomp))
    rows = xp.reshape(_as_mask(maskf), (-1,))
    return observed_mean(mask_rows(values, rows), rows)


def mask_pairs(elem: Array, mask: Array, ncomp: int) -> Array:
    """Exclude rows and columns belonging to absent sites of a pair matrix."""
    xp = array_api_compat.array_namespace(elem)
    nf, natoms = mask.shape
    active = _as_mask(mask)
    pairs = active[:, :, None, None, None] & active[:, None, None, :, None]
    matrix = xp.reshape(elem, (nf, natoms, ncomp, natoms, ncomp))
    return xp.reshape(xp.where(pairs, matrix, 0.0), elem.shape)


def masked_pair_mean(
    elem: Array, maskf: Array, ncomp: int, frame_mask: Array | None = None
) -> Array:
    """Return a per-frame mean over valid atom-pair components.

    Parameters
    ----------
    elem : Array
        Non-negative pair contribution of shape
        ``[nf, nloc * ncomp, nloc * ncomp]``. The contribution has already
        been squared or converted to an absolute value, but is not masked.
    maskf : Array
        Per-atom real/placeholder mask of shape ``[nf, nloc]``.
    ncomp : int
        Number of components per atom on each pair axis. A Cartesian Hessian
        uses three components on both axes.
    frame_mask : Array, optional
        Frames included in the average, with shape (nf,).

    Returns
    -------
    Array
        ``mean_over_frames(sum(valid_pair_elem) / (real_natoms*ncomp)**2)``.
        A pair is valid only when both atom indices are real. An all-padding
        frame contributes a neutral zero.
    """
    xp = array_api_compat.array_namespace(elem, maskf)
    masked = mask_pairs(elem, maskf, ncomp)
    per_frame_sum = xp.sum(masked, axis=(-1, -2))
    per_frame_dof = xp.square(xp.sum(maskf, axis=-1) * ncomp)
    has_dof = per_frame_dof > 0
    safe_dof = xp.where(has_dof, per_frame_dof, xp.ones_like(per_frame_dof))
    per_frame = xp.where(
        has_dof, per_frame_sum / safe_dof, xp.zeros_like(per_frame_sum)
    )
    return masked_frame_mean(per_frame, frame_mask)


def per_frame_component_mean(err: Array) -> Array:
    """Compute the mean over the flattened component axis of each frame.

    Parameters
    ----------
    err : Array
        Per-frame error term of shape ``[nf, k]`` (already squared or abs'd).

    Returns
    -------
    Array
        Shape ``[nf]``: the mean over components for each frame. Callers apply
        the extensive ``inv**exp`` weighting for both the loss term and the
        RMSE display (which use different exponents), so ``err`` is reduced
        once here and reused.
    """
    xp = array_api_compat.array_namespace(err)
    nf = err.shape[0]
    return xp.mean(xp.reshape(err, (nf, -1)), axis=-1)


def masked_global_rmse(
    diff: Array,
    mask: Array | None,
    natoms: Any,
    frame_mask: Array | bool | None = None,
) -> Array:
    """Display-only per-atom RMSE for extensive global labels.

    When ``mask`` is provided, each frame's mean squared error over components
    is divided by its own real atom count squared before averaging across
    frames and taking the square root:

    ``sqrt(mean_over_frames(mean_over_components(diff**2) / real_natoms**2))``.

    Frames with zero real atoms are excluded. A batch with no real atoms
    returns ``0``. When ``mask`` is ``None`` (or every frame has ``natoms`` real
    atoms), this coincides with ``sqrt(mean(diff**2)) / natoms``.

    Parameters
    ----------
    diff : Array
        Per-frame residual tensor of shape ``[nf, k]``.
    mask : Array or None
        Per-atom mask of shape ``[nf, nloc]``, or ``None`` when not mixed_type.
    natoms
        Fallback atom count used when ``mask`` is ``None``.
    frame_mask : Array or bool, optional
        Availability of global labels after removing padding frames.

    Returns
    -------
    Array
        Scalar per-atom RMSE display metric.
    """
    xp = (
        array_api_compat.array_namespace(diff)
        if mask is None
        else array_api_compat.array_namespace(diff, mask)
    )
    if xp.finfo(diff.dtype).bits < 32:
        diff = xp.astype(diff, xp.float32)
    if mask is None:
        return xp.sqrt(masked_frame_mean(xp.square(diff), frame_mask)) / natoms
    real_natoms = xp.sum(
        xp.astype(mask, diff.dtype, copy=False), axis=-1, keepdims=True
    )
    has_atoms = real_natoms > 0
    safe_natoms = xp.where(has_atoms, real_natoms, xp.ones_like(real_natoms))
    valid = xp.reshape(has_atoms, (-1,))
    if frame_mask is not None:
        valid = valid & frame_mask
    scaled = mask_rows(diff, valid) / safe_natoms
    return xp.sqrt(observed_mean(xp.square(scaled), valid))


def tensor_mse(
    prediction: Array,
    target: Array,
    ncomp: int,
    natoms: int,
    mask: Array | None,
    frames: Array | bool,
    *,
    atomic: bool,
    weights: Array | None = None,
    cumulative: bool = False,
) -> tuple[Array, Array]:
    """Return the MSE objective and RMSE diagnostic for a tensor or spectrum.

    Each atomic component carries one label. A global label contributes one
    frame of components to the objective and is normalized per atom only for
    the display metric. Cumulative spectra integrate along the bin axis.
    """
    xp = array_api_compat.array_namespace(prediction)
    prediction = xp.reshape(prediction, (-1, ncomp))
    target = xp.reshape(target, (-1, ncomp))
    if cumulative:
        prediction = xp.cumulative_sum(prediction, axis=-1)
        target = xp.cumulative_sum(target, axis=-1)
    if atomic:
        nodes = label_atoms(frames, mask, natoms)
        diff = mask_rows(prediction - target, nodes)
        if weights is not None:
            diff = diff * mask_rows(xp.reshape(weights, (-1, 1)), nodes)
        mse = observed_mean(xp.square(diff), nodes)
        return mse, xp.sqrt(mse)
    diff = mask_rows(prediction - target, frames)
    mse = observed_mean(xp.square(diff), frames)
    return mse, masked_global_rmse(diff, mask, natoms, frames)


def resolve_huber_deltas(
    huber_delta: float | list[float],
) -> tuple[float, float, float]:
    """Resolve Huber delta config into energy, force, and virial deltas.

    Parameters
    ----------
    huber_delta : float | list[float]
        Shared delta or three deltas ordered as [energy, force, virial].

    Returns
    -------
    tuple[float, float, float]
        Deltas for energy, force, and virial.

    Raises
    ------
    ValueError
        If `huber_delta` is a list with a length other than 3.
    """
    if isinstance(huber_delta, list):
        if len(huber_delta) != 3:
            raise ValueError(
                "huber_delta must be a float or a list of three values for energy, force and virial."
            )
        return cast(
            "tuple[float, float, float]",
            (huber_delta[0], huber_delta[1], huber_delta[2]),
        )
    return huber_delta, huber_delta, huber_delta
