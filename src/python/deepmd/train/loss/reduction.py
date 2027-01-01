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

import math
from collections.abc import (
    Mapping,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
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
from deepmd.metrics.reduction import (
    MetricTotal,
    Reduction,
    _check_reduction,
)

if TYPE_CHECKING:
    from deepmd.data.batch import (
        FrameSelection,
    )


@dataclass(frozen=True)
class Diagnostic:
    """Sampling unit, optional labels and pooling rule for one loss diagnostic.

    A frame contributes once to a frame mean. Normalization by the number
    of sites requires a populated frame. Atomic and magnetic means use
    independent site selections. A composite objective counts physical
    atoms in frames with at least one observed term. A step diagnostic
    reports a batch objective with no per-observation decomposition.
    The convention distinguishes quantities sharing a display name, such
    as ordinary and relative force errors. The reduction states whether
    pooled validation averages values linearly (``"mean"``) or pools mean
    squares before taking one square root at display (``"rms"``). A missing
    physical unit means the diagnostic has no specified unit.
    """

    sample: Literal[
        "frame",
        "populated",
        "atom",
        "magnetic",
        "step",
        "objective",
        "token",
        "coordinate",
        "distance",
        "molecule",
    ]
    labels: tuple[str, ...] = ()
    convention: float | bool | tuple | None = None
    reduction: Reduction = "mean"
    unit: str | tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        _check_reduction(self.reduction)


def as_mask(value: Array | float) -> Array | bool:
    """Preserve scalar flags and cast array masks on their original device."""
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
        mask = as_mask(mask)
    for key in keys:
        found = as_mask(labels.get("find_" + key, False))
        if mask is False or found is False:
            return False
        mask = found if mask is None else mask & found
    return True if mask is None else mask


def has_labels(frames: Array | bool) -> Array | bool:
    """Return a scalar availability flag on the original device."""
    if getattr(frames, "ndim", 0) == 0:
        return frames
    return array_api_compat.array_namespace(frames).any(frames)


class NonFiniteLoss(RuntimeError):
    """The unscaled training objective is not finite."""


class BatchMetrics:
    """Accumulate one objective's diagnostics on the evaluation device.

    Each term supplies its selected rows and zero-filled component errors
    before a mean or root. For a mixed objective, the frame union counts
    physical atoms once even when several terms supervise the same frame.
    """

    def __init__(
        self,
        atom_types: Array,
        n_node: Array | None = None,
        *,
        per_step: bool = False,
        selection: "FrameSelection | None" = None,
    ) -> None:
        self.per_step = per_step
        self.selection = selection
        self.peaks: dict[str, tuple[Array, Array]] | None = (
            {} if selection is not None else None
        )
        self.available: dict[str, Array | bool] = {}
        self.totals: dict[str, MetricTotal] = {}
        self._atom_types = atom_types
        self._n_node = n_node
        self._frame_id = None
        self._frames: Array | bool = False

    def _atomic_frames(self, rows: Array | bool) -> Array | bool:
        if not getattr(rows, "ndim", 0):
            return rows
        xp = array_api_compat.array_namespace(rows)
        if self._n_node is None:
            return xp.any(xp.reshape(rows, self._atom_types.shape), axis=1)
        if self._frame_id is None:
            self._frame_id = frame_id_from_n_node(self._n_node, n_total=rows.shape[0])
        return (
            segment_sum(xp.astype(rows, xp.int64), self._frame_id, len(self._n_node))
            > 0
        )

    def add(
        self,
        name: str,
        elements: Array,
        rows: Array | bool = True,
        reduction: Reduction = "mean",
        *,
        domain: Literal["atom", "frame"] | None = None,
        frame_ids: Array | None = None,
    ) -> None:
        """Record additive component errors and any mixed-objective coverage."""
        if self.per_step:
            # Training pools successful steps, each with unit weight.
            self.available[name] = False if 0 in elements.shape else has_labels(rows)
            return
        xp = array_api_compat.array_namespace(elements)
        if array_api_compat.is_torch_array(elements):
            elements = elements.detach()
        if isinstance(rows, bool):
            count = math.prod(elements.shape) if rows else 0
        elif rows.ndim == 0:
            count = xp.astype(rows, xp.int64) * math.prod(elements.shape)
        else:
            count = xp.sum(rows, dtype=xp.int64) * math.prod(
                elements.shape[rows.ndim :]
            )
        total = xp.sum(elements, dtype=xp.float64)
        self.totals[name] = MetricTotal(total, count, reduction)
        if self.peaks is not None:
            self.check_observations(name, elements, frame_ids=frame_ids, domain=domain)
        if domain is not None:
            frames = self._atomic_frames(rows) if domain == "atom" else rows
            if getattr(frames, "ndim", 0) == 2:
                frames = xp.any(frames, axis=1)
            self._frames = self._frames | frames

    def check_observations(
        self,
        name: str,
        elements: Array,
        *,
        frame_ids: Array | None = None,
        domain: Literal["atom", "frame"] | None = None,
    ) -> None:
        """Track the largest selected residual independently of displayed columns."""
        if self.peaks is None or not elements.ndim or 0 in elements.shape:
            return
        # The validation stream releases this window before reading any
        # scalar. Keep only a magnitude and frame per metric on device.
        # A maximum propagates NaN and selects either sign of infinity.
        peak, index = elements.detach().abs().reshape(-1).max(dim=0)
        if frame_ids is not None:
            row = frame_ids.take(index // math.prod(elements.shape[1:]))
        elif self._n_node is None:
            row = index // (elements.numel() // self._atom_types.shape[0])
        else:
            row = index // math.prod(elements.shape[1:])
            if domain == "atom":
                row = (self._n_node.cumsum(0) <= row).sum()
        self.peaks[name] = (peak, row)

    def observed(self) -> Array | bool:
        """Return whether any term had an observation in this training step."""
        active = False
        for flag in self.available.values():
            active = active | flag
        return active

    def objective(self, loss: Array) -> None:
        """Weight a batch objective by atoms in the union of supervised frames."""
        if self.per_step:
            self.available["rmse"] = self.observed()
            return
        xp = array_api_compat.array_namespace(self._atom_types)
        atoms = self._n_node
        if atoms is None:
            atoms = xp.sum(self._atom_types >= 0, axis=1, dtype=xp.int64)
        count = xp.sum(atoms * self._frames, dtype=xp.int64)
        if array_api_compat.is_torch_array(loss):
            loss = loss.detach()
        total = xp.astype(loss, xp.float64, copy=False) * count
        self.totals["rmse"] = MetricTotal(total, count, "rms")


def work_precision(value: Array) -> Array:
    """Promote half precision before taking differences, sums and squares."""
    xp = array_api_compat.array_namespace(value)
    if xp.isdtype(value.dtype, "real floating") and xp.finfo(value.dtype).bits < 32:
        return xp.astype(value, xp.float32)
    return value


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
    if frames is False:
        return False
    nodes = frames
    if getattr(frames, "ndim", 0):
        xp = array_api_compat.array_namespace(frames)
        if frame_id is None:
            if mask is not None:
                active = xp.reshape(as_mask(mask), (frames.shape[0], -1))
                return xp.reshape(active & frames[:, None], (-1,))
            nodes = xp.reshape(
                xp.broadcast_to(frames[:, None], (frames.shape[0], natoms)), (-1,)
            )
        else:
            nodes = xp.take(frames, frame_id, axis=0)
    if mask is None:
        return nodes
    xp = array_api_compat.array_namespace(mask)
    active = xp.reshape(as_mask(mask), (-1,))
    return active if nodes is True else active & nodes


def record_atoms(
    positions: dict[str, Array | bool] | None,
    name: str,
    nodes: Array | bool,
    natoms: int,
    *,
    packed: bool,
) -> None:
    """Keep the union of supervised sites in the evaluation's original layout."""
    if positions is None or nodes is False:
        return
    if not packed and getattr(nodes, "ndim", 0):
        nodes = nodes.reshape(-1, natoms)
    if name in positions:
        nodes = positions[name] | nodes
    positions[name] = nodes


def supervised_sum(
    terms: list[tuple[str, Array]],
    positions: Mapping[str, Array | bool] | None,
) -> Array:
    """Sum weighted terms without connecting unobserved outputs to autograd.

    A masked residual can have a materialized zero gradient even when none
    of its rows participate. Only observed outputs should trigger momentum
    and decay. Preserve the evaluation order and dtype of the scalar sum.
    Read the unscaled training loss with the per-output mask decisions.
    A nonfinite observation can yield a finite absolute-error subgradient,
    so checking gradients alone cannot protect the optimizer.
    """
    total = sum(value for _, value in terms)
    if positions is None or not array_api_compat.is_torch_array(total):
        return total

    active = {name for name, mask in positions.items() if mask is True}
    masks = {
        name: mask.any()
        for name, mask in positions.items()
        if not isinstance(mask, bool)
    }
    if masks:
        xp = array_api_compat.array_namespace(total)
        scalar, *selected = xp.stack([total.detach(), *masks.values()]).tolist()
        active.update(name for name, keep in zip(masks, selected, strict=True) if keep)
    else:
        scalar = total.detach().item()
    if not math.isfinite(scalar):
        invalid = [
            name for name, value in terms if not math.isfinite(value.detach().item())
        ]
        raise NonFiniteLoss(
            f"Non-finite training loss for {', '.join(invalid) or 'combined objective'}: {scalar}"
        )
    if all(name in active or not value.requires_grad for name, value in terms):
        return total
    return sum(value if name in active else value.detach() for name, value in terms)


def mask_rows(values: Array, mask: Array | bool | None, *, fill: float = 0.0) -> Array:
    """Fill unobserved rows before nonlinear operations and differentiation.

    A scalar mask applies to every row. Selecting the residual before squaring
    prevents a nonfinite placeholder from entering the derivative of a square.
    """
    if mask is None or mask is True:
        return values
    xp = array_api_compat.array_namespace(values)
    if mask is False:
        # A wholly missing label cannot connect an unused output to the loss.
        return xp.full_like(values, fill)
    if mask.ndim:
        mask = xp.reshape(mask, (-1,) + (1,) * (values.ndim - 1))
    return xp.where(mask, values, fill)


def observed_mean(elem: Array, rows: Array | bool | None) -> Array:
    """Average errors whose missing rows are already zero.

    The mask covers the leading axes of ``elem``. Each selected row contributes
    all trailing components. Nonlinear errors use preselected residuals.
    """
    xp = array_api_compat.array_namespace(elem)
    if 0 in elem.shape:
        return xp.sum(elem)
    if not getattr(rows, "ndim", 0):
        return xp.mean(elem)
    # A single force batch can exceed the finite FP16 range in its
    # component count alone. Accumulate the numerator at the same precision.
    dtype = xp.float32 if xp.finfo(elem.dtype).bits < 32 else elem.dtype
    # A single scalar has denominator one even for an empty selection.
    if elem.shape == (1,):
        return xp.reshape(xp.astype(elem, dtype, copy=False), ())
    count = xp.sum(xp.astype(rows, dtype, copy=False))
    if elem.ndim > rows.ndim:
        count = count * math.prod(elem.shape[rows.ndim :])
    # Empty selections have a zero numerator. The denominator stays positive
    # even in reverse-mode differentiation of an empty selection.
    return xp.sum(elem, dtype=dtype) / xp.clip(count, 1.0, None)


def safe_vector_norm(value: Array, axis: int = -1) -> Array:
    """Return the Euclidean norm with the zero subgradient at the origin.

    The square root sees a strictly positive argument even for a zero vector,
    keeping masked padding differentiable under nested reverse-mode transforms.
    Nonzero vectors retain the exact Euclidean norm without an epsilon offset.
    """
    xp = array_api_compat.array_namespace(value)
    value = work_precision(value)
    return safe_sqrt(xp.sum(value * value, axis=axis))


def safe_sqrt(squared: Array) -> Array:
    """Take the square root with a finite zero derivative at the origin."""
    xp = array_api_compat.array_namespace(squared)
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


def mask_pairs(elem: Array, mask: Array, ncomp: int) -> Array:
    """Exclude rows and columns belonging to absent sites of a pair matrix."""
    xp = array_api_compat.array_namespace(elem)
    nf, natoms = mask.shape
    active = as_mask(mask)
    pairs = active[:, :, None, None, None] & active[:, None, None, :, None]
    matrix = xp.reshape(elem, (nf, natoms, ncomp, natoms, ncomp))
    return xp.reshape(xp.where(pairs, matrix, 0.0), elem.shape)
