# SPDX-License-Identifier: LGPL-3.0-or-later
"""Utilities for the array API."""

import math
from abc import (
    ABC,
    abstractmethod,
)
from typing import (
    Any,
)

import array_api_compat
import ml_dtypes
import numpy as np
from packaging.version import (
    Version,
)

# Array API tensors need no runtime dependency on PyTorch.
Array = np.ndarray | Any


class NativeOP(ABC):
    """The unit operation of a native model."""

    @abstractmethod
    def call(self, *args: Any, **kwargs: Any) -> Array:
        """Forward pass in NumPy implementation."""

    def __call__(self, *args: Any, **kwargs: Any) -> Array:
        """Forward pass in NumPy implementation."""
        return self.call(*args, **kwargs)


def to_numpy_array(x: Array | None) -> np.ndarray | None:
    """Materialize a detached NumPy array on the host, preserving its dtype."""
    if x is None:
        return None
    if array_api_compat.is_torch_array(x):
        x = x.detach()
        # NumPy has no native bfloat16 DLPack dtype. Float32 represents
        # every finite bfloat16 value exactly during the host transfer.
        if x.dtype == array_api_compat.array_namespace(x).bfloat16:
            return x.float().cpu().numpy().astype(ml_dtypes.bfloat16)
    try:
        return np.asarray(x)
    except (ValueError, AttributeError, TypeError, RuntimeError):
        xp = array_api_compat.array_namespace(x)
        # DLPack requires a writable host buffer for NumPy.
        x = xp.asarray(x, device="cpu", copy=True)
        return np.from_dlpack(x)


def xp_nonempty_count(size: int, count: int) -> int:
    """Return ``count`` for a nonempty axis and zero for an empty axis.

    Comparing a symbolic extent with zero can specialize the shape in
    ``torch.export``. For nonnegative sizes, integer division of one by
    ``size + 1`` gives one exactly when the extent is zero.
    """
    return count * (1 - 1 // (size + 1))


def xp_index_iota(value: Array) -> Array:
    """Return ``[0, ..., value.shape[0] - 1]`` without an avoidable scan.

    For concrete lengths, ``arange`` avoids a full-length temporary and scan.
    A symbolic length during ``torch.export`` may be data-dependent, so the
    scan uses the input shape directly.
    """
    xp = array_api_compat.array_namespace(value)
    length = value.shape[0]
    if isinstance(length, int):
        return xp.arange(
            length,
            dtype=xp.int64,
            device=array_api_compat.device(value),
        )
    return xp.cumulative_sum(xp.ones_like(value)) - 1


def xp_asarray_nodetach(
    xp: Any,
    obj: Any,
    *,
    dtype: Any = None,
    device: Any = None,
) -> Array:
    """Convert an array without detaching a tensor in the target namespace.

    ``torch.asarray`` detaches its input, including ``torch.nn.Parameter``
    weights. Arrays already in ``xp`` retain their gradient history through
    the optional dtype cast and device transfer.

    An array from another namespace cannot retain its autograd graph. It is
    converted through NumPy before entering ``xp``; this also performs the
    required device-to-host copy when a CUDA-backed model constant is consumed
    by a NumPy statistics path.

    An array already in ``xp`` normally needs no move, since model buffers and
    inputs travel together. Tracing breaks that: a CPU export of a
    CUDA-resident model runs CPU inputs through a module whose buffers stayed
    on the device, and the mismatch surfaces far downstream as a fake-tensor
    device error. A requested ``device`` that differs is therefore honoured
    here, which costs a comparison on the hot path and a copy only in the
    tracing case.
    """
    if array_api_compat.is_array_api_obj(obj):
        if array_api_compat.array_namespace(obj) is xp:
            if dtype is not None and obj.dtype != dtype:
                obj = xp.astype(obj, dtype)
            if device is not None and array_api_compat.device(obj) != device:
                # ``xp.asarray`` would detach, which is what this helper exists
                # to avoid; ``to_device`` is the array-API move that does not.
                obj = array_api_compat.to_device(obj, device)
            return obj
        obj = to_numpy_array(obj)
    if dtype is None:
        return xp.asarray(obj, device=device)
    return xp.asarray(obj, dtype=dtype, device=device)


# array api adds take_along_axis in https://github.com/data-apis/array-api/pull/816
# but it hasn't been released yet
# below is a pure Python implementation of take_along_axis
# https://github.com/data-apis/array-api/issues/177#issuecomment-2093630595
def xp_swapaxes(a: Array, axis1: int, axis2: int) -> Array:
    xp = array_api_compat.array_namespace(a)
    axes = list(range(a.ndim))
    axes[axis1], axes[axis2] = axes[axis2], axes[axis1]
    a = xp.permute_dims(a, axes)
    return a


def xp_take_rows(values: Array, indices: Array) -> Array:
    """Gather rows with a one-dimensional array of nonnegative indices.

    PyTorch can index the leading axis directly without remapping negative
    indices or expanding the index across the feature dimensions.
    """
    if array_api_compat.is_torch_array(values):
        return values.index_select(0, indices)
    xp = array_api_compat.array_namespace(values)
    return xp.take(values, indices, axis=0)


def xp_take_along_axis(arr: Array, indices: Array, axis: int) -> Array:
    xp = array_api_compat.array_namespace(arr)
    # Keep broadcast indices as views when they already have the gather dtype.
    if array_api_compat.is_torch_array(indices):
        indices = xp.astype(indices, xp.int64, copy=False)
    if array_api_compat.is_torch_array(arr):
        # Use torch.gather directly for torch.export dynamic shape compatibility.
        # array_api_compat's take_along_axis / torch.take_along_dim specializes
        # the source dimension size to a constant during torch.export tracing,
        # breaking dynamic shape export.  torch.gather is the underlying
        # primitive and handles symbolic shapes correctly.
        import torch

        return torch.gather(arr, axis, indices)
    if Version(xp.__array_api_version__) >= Version("2024.12"):
        # see: https://github.com/data-apis/array-api-strict/blob/d086c619a58f35c38240592ef994aa19ca7beebc/array_api_strict/_indexing_functions.py#L30-L39
        return xp.take_along_axis(arr, indices, axis=axis)
    arr = xp_swapaxes(arr, axis, -1)
    indices = xp_swapaxes(indices, axis, -1)

    m = arr.shape[-1]
    n = indices.shape[-1]

    shape = list(arr.shape)
    shape.pop(-1)
    shape = (*shape, n)

    arr = xp.reshape(arr, (-1,))
    if n != 0:
        indices = xp.reshape(indices, (-1, n))
    else:
        indices = xp.reshape(indices, (0, 0))

    dev = array_api_compat.device(indices)
    offset = (xp.arange(indices.shape[0], dtype=indices.dtype, device=dev) * m)[
        :, xp.newaxis
    ]
    indices = xp.reshape(offset + indices, (-1,))

    out = xp.take(arr, indices)
    out = xp.reshape(out, shape)
    return xp_swapaxes(out, axis, -1)


def xp_complex_from_parts(real: Array, imag: Array) -> Array:
    """Construct a complex array while keeping both real inputs differentiable."""
    xp = array_api_compat.array_namespace(real, imag)
    if array_api_compat.is_torch_array(real):
        # A complex Python scalar in a traced product breaks double backward
        # in Inductor. The native constructor keeps both operands real.
        return xp.complex(real, imag)
    return real + 1j * imag


def xp_matmul(left: Array, right: Array) -> Array:
    """Multiply two arrays in their common namespace."""
    xp = array_api_compat.array_namespace(left, right)
    return xp.matmul(left, right)


def xp_einsum(subscripts: str, *operands: Array) -> Array:
    """Contract *operands* according to the Einstein summation *subscripts*.

    The array API standard has no ``einsum``, so an array-API-only module has
    to express a contraction as a chain of ``permute_dims`` / ``reshape`` /
    ``matmul``. That chain fixes one particular execution order, which is
    rarely the best one and is opaque to a compiler: a batched contraction
    written this way reaches PyTorch as ``bmm`` plus transposing copies, where
    the same expression given to ``torch.einsum`` is free to become a single
    ``mm`` on a reshaped operand or to fuse into a neighbouring kernel. On the
    production DPA4 shapes the difference is measurable -- the array-API chain
    put roughly 150 more contractions per training step on ``bmm`` instead of
    ``mm``, for about 5% of the step and an extra gigabyte of peak memory.

    Writing the chain by hand is also a correctness-adjacent hazard, because
    the orders differ by more than a constant. The broadcast spelling
    ``matmul(x[..., None, :], weight[None, ...])`` makes the node count the
    matmul batch, so the weight is expanded across it and autograd reduces
    that whole expansion back to the parameter shape: at production sizes a
    165 K-element weight became 191 M elements, and its reduce was the single
    costliest kernel of a training step (a 15x penalty on the affected
    contraction). Stating the contraction leaves that choice to the backend.

    NumPy and PyTorch provide native ``einsum`` implementations. The Array API
    implementation covers the contractions needed by ``array_api_strict``.

    Parameters
    ----------
    subscripts : str
        Subscript specification in explicit form, e.g. ``"bfi,ifo->bfo"``.
        The implicit form (no ``->``) is rejected: it is ambiguous to the
        fallback and unused here.
    *operands : Array
        Arrays to contract, all from one namespace.

    Returns
    -------
    Array
        The contraction result.

    Raises
    ------
    ValueError
        If *subscripts* is in implicit form, or if the fallback is reached
        with a specification it does not implement.
    """
    if "->" not in subscripts:
        raise ValueError(f"xp_einsum requires an explicit output: {subscripts!r}")
    if array_api_compat.is_torch_array(operands[0]):
        import torch

        return torch.einsum(subscripts, *operands)
    if array_api_compat.is_numpy_array(operands[0]):
        return np.einsum(subscripts, *operands)
    return _xp_einsum_fallback(subscripts, *operands)


def _xp_einsum_fallback(subscripts: str, *operands: Array) -> Array:
    """Array-API-only ``einsum`` for a two-operand contraction.

    Serves the namespaces without a native ``einsum``. The contraction is
    reduced to the canonical batched matmul: labels shared by both operands
    and the output are the batch, labels shared by the operands but absent
    from the output are contracted, and the rest are free on one side each.
    Each operand is permuted into ``(batch, free, contracted)`` order,
    flattened to three axes, multiplied, and restored to the requested output
    order.

    Correctness rather than throughput is the aim here: the flattening
    materializes a copy of each operand whenever the permutation is not a
    view, which a native ``einsum`` would avoid. That trade is deliberate --
    every backend used for production has an ``einsum``, and this path exists
    for the conformance namespaces.

    Only a diagonal (a label repeated within one operand) and an implicit
    output are rejected; both are absent from this codebase.
    """
    xp = array_api_compat.array_namespace(*operands)
    inputs, output = subscripts.split("->")
    terms = inputs.split(",")
    if len(terms) != 2:
        raise ValueError(f"the array-API einsum fallback is binary: {subscripts!r}")
    left, right = terms
    lhs, rhs = operands
    for term, operand in ((left, lhs), (right, rhs)):
        if len(set(term)) != len(term):
            raise ValueError(f"a repeated label needs a diagonal: {subscripts!r}")
        if len(term) != operand.ndim:
            raise ValueError(f"{subscripts!r} does not match the operand ranks")
    if set(output) - (set(left) | set(right)):
        raise ValueError(f"the output carries an unknown label: {subscripts!r}")

    # Classify every label by where it appears. Order follows the output for
    # the batch and free groups, so the final permutation is a short one.
    batch = [label for label in output if label in left and label in right]
    contracted = [label for label in left if label in right and label not in output]
    left_free = [label for label in output if label in left and label not in right]
    right_free = [label for label in output if label in right and label not in left]
    if set(left) - set(batch) - set(contracted) - set(left_free):
        raise ValueError(f"a label of the left operand vanishes: {subscripts!r}")
    if set(right) - set(batch) - set(contracted) - set(right_free):
        raise ValueError(f"a label of the right operand vanishes: {subscripts!r}")

    def prepare(term: str, operand: Array, free: list[str], last: list[str]) -> Array:
        """Permute to ``(batch, free, last)`` and flatten to three axes."""
        order = batch + free + last
        operand = xp.permute_dims(operand, tuple(term.index(l) for l in order))
        shape = operand.shape
        split = (len(batch), len(batch) + len(free))
        return xp.reshape(
            operand,
            (
                math.prod(shape[: split[0]]),
                math.prod(shape[split[0] : split[1]]),
                math.prod(shape[split[1] :]),
            ),
        )

    sizes = dict(zip(left, lhs.shape, strict=True)) | dict(
        zip(right, rhs.shape, strict=True)
    )
    out = xp.matmul(
        prepare(left, lhs, left_free, contracted),
        prepare(right, rhs, contracted, right_free),
    )
    order = batch + left_free + right_free
    out = xp.reshape(out, tuple(sizes[label] for label in order))
    return xp.permute_dims(out, tuple(order.index(label) for label in output))


def xp_take_first_n(arr: Array, dim: int, n: int) -> Array:
    """Take the first *n* elements along *dim*.

    For torch tensors, uses ``torch.index_select`` so that
    ``torch.export`` does not emit a contiguity guard that would
    prevent the ``nall == nloc`` (no-PBC) case from working.
    Other namespaces use regular slicing.
    """
    if array_api_compat.is_torch_array(arr):
        import torch

        indices = torch.arange(n, dtype=torch.int64, device=arr.device)
        return torch.index_select(arr, dim, indices)
    slices = [slice(None)] * arr.ndim
    slices[dim] = slice(0, n)
    return arr[tuple(slices)]


def xp_scatter_sum(input: Array, dim: int, index: Array, src: Array) -> Array:
    """Add values from ``src`` to ``input`` at ``index`` along ``dim``."""
    if array_api_compat.is_torch_array(input):
        # PyTorch: use scatter_add (non-mutating version) for better performance
        import torch

        return torch.scatter_add(input, dim, index, src)

    xp = array_api_compat.array_namespace(input)
    # Create flat index array matching input shape
    idx = xp.arange(input.size, dtype=xp.int64, device=array_api_compat.device(input))
    idx = xp.reshape(idx, input.shape)

    # Get flat indices where we want to add values
    new_idx = xp_take_along_axis(idx, index, axis=dim)
    new_idx = xp.reshape(new_idx, (-1,))

    # Flatten arrays
    shape = input.shape
    input_flat = xp.reshape(input, (-1,))
    src_flat = xp.reshape(src, (-1,))

    # Add values at the specified indices
    result = xp_add_at(input_flat, new_idx, src_flat)

    # Reshape back to original shape
    return xp.reshape(result, shape)


def xp_add_at(x: Array, indices: Array, values: Array) -> Array:
    """Accumulate rows at repeated indices, returning a new tensor for PyTorch."""
    xp = array_api_compat.array_namespace(x, indices, values)
    if array_api_compat.is_numpy_array(x):
        xp.add.at(x, indices, values)
        return x
    if array_api_compat.is_torch_array(x):
        import torch

        return torch.index_add(x, 0, indices, values)
    # Basic indexing keeps repeated updates ordered in array_api_strict.
    for i in range(indices.shape[0]):
        idx = int(indices[i])
        x[idx, ...] = x[idx, ...] + values[i, ...]
    return x


def xp_hint_dynamic_size(x: Array) -> None:
    """Check that a data-dependent leading dimension is nonnegative for torch.export.

    Under symbolic tracing (``make_fx`` / ``torch.export``) the length of a
    data-dependent array (e.g. the output of ``nonzero`` or a tensor-``repeat``)
    is an unbacked SymInt. These operations already mark their output dimensions
    as sizes; ``torch._check`` expresses the nonnegative constraint without
    guarding on a concrete value.

    Concrete shapes need no hint. Only PyTorch inputs trigger a torch import.
    """
    if array_api_compat.is_torch_array(x):
        import torch

        torch._check(x.shape[0] >= 0)


def xp_maximum_at(x: Array, indices: Array, values: Array) -> Array:
    """Segment max-assign of values into x at the specified indices.

    Element-wise analogue of :func:`xp_add_at` that takes the maximum instead
    of the sum: for every ``k`` it assigns ``x[indices[k]] = maximum(
    x[indices[k]], values[k])``. Repeated indices reduce to the per-segment
    maximum, which is order-independent.

    Parameters
    ----------
    x : Array
        Destination array indexed along axis 0; typically pre-filled with
        ``-inf`` so empty segments stay neutral.
    indices : Array
        Integer destination indices with shape (K,).
    values : Array
        Source values with shape (K, *x.shape[1:]).

    Returns
    -------
    Array
        PyTorch returns a new tensor. NumPy updates the array in place.
    """
    xp = array_api_compat.array_namespace(x, indices, values)
    if array_api_compat.is_numpy_array(x):
        xp.maximum.at(x, indices, values)
        return x
    if array_api_compat.is_torch_array(x):
        import torch

        index = indices.reshape([-1] + [1] * (values.ndim - 1)).expand_as(values)
        return torch.scatter_reduce(
            x, 0, index, values, reduce="amax", include_self=True
        )
    for i in range(indices.shape[0]):
        idx = int(indices[i])
        x[idx, ...] = xp.maximum(x[idx, ...], values[i, ...])
    return x


def xp_sigmoid(x: Array) -> Array:
    """Compute the sigmoid function."""
    if array_api_compat.is_torch_array(x):
        import torch

        return torch.sigmoid(x)
    xp = array_api_compat.array_namespace(x)
    return 1 / (1 + xp.exp(-x))


def xp_softmax(logits: Array) -> Array:
    """Compute the softmax over the last axis.

    The logits are shifted by their maximum, so large logits do not overflow.

    Parameters
    ----------
    logits : Array
        Input array with shape (..., K).

    Returns
    -------
    Array
        Weights with shape (..., K), summing to one over the last axis.
    """
    xp = array_api_compat.array_namespace(logits)
    shifted = xp.exp(logits - xp.max(logits, axis=-1, keepdims=True))
    return shifted / xp.sum(shifted, axis=-1, keepdims=True)


def xp_erf(x: Array) -> Array:
    """Compute the error function.

    The exact GELU requires the derivative of ``erf``. PyTorch provides a
    differentiable implementation. NumPy and Array API inputs use SciPy.
    """
    if array_api_compat.is_torch_array(x):
        import torch

        return torch.special.erf(x)

    from scipy.special import (
        erf,
    )

    if array_api_compat.is_numpy_array(x):
        return erf(x)
    xp = array_api_compat.array_namespace(x)
    return xp.asarray(erf(np.asarray(x)), dtype=x.dtype)


def xp_setitem_at(x: Array, mask: Array, values: Array) -> Array:
    """Set items at boolean mask indices.

    Parameters
    ----------
    x : Array
        The array to modify
    mask : Array
        Boolean mask indicating positions to set
    values : Array
        Values to set at masked positions

    Returns
    -------
    Array
        PyTorch returns a new tensor. NumPy updates the array in place.
    """
    if array_api_compat.is_torch_array(x):
        x = x.clone()
    x[mask] = values
    return x


def xp_uniform(like: Array, size: int, low: float = 0.0, high: float = 1.0) -> Array:
    """Draw ``size`` uniform samples in ``[low, high)`` on ``like``'s device.

    PyTorch uses its device generator so ``setup_seed`` replays draws
    without a host copy. The reference path uses :mod:`deepmd.data.random`.
    The two streams are independent.

    Parameters
    ----------
    like : Array
        Reference array supplying the namespace, dtype and device.
    size : int
        Number of samples to draw.
    low : float
        Lower bound of the interval.
    high : float
        Upper bound of the interval, exclusive.

    Returns
    -------
    Array
        Samples of shape ``(size,)`` matching ``like``.
    """
    if array_api_compat.is_torch_array(like):
        import torch

        return (
            torch.rand(size, dtype=like.dtype, device=like.device) * (high - low) + low
        )
    from deepmd.data import random as dp_random

    xp = array_api_compat.array_namespace(like)
    drawn = np.asarray(dp_random.random(size)) * (high - low) + low
    return xp.astype(
        xp_asarray_nodetach(xp, drawn, device=array_api_compat.device(like)),
        like.dtype,
    )


def xp_bincount(x: Array, weights: Array | None = None, minlength: int = 0) -> Array:
    """Counts the number of occurrences of each value in x."""
    xp = array_api_compat.array_namespace(x)
    if array_api_compat.is_numpy_array(x) or array_api_compat.is_torch_array(x):
        result = xp.bincount(x, weights=weights, minlength=minlength)
    else:
        if weights is None:
            weights = xp.ones_like(x)
        result = xp.zeros(
            (max(minlength, int(xp.max(x)) + 1),),
            dtype=weights.dtype,
            device=array_api_compat.device(weights),
        )
        result = xp_add_at(result, x, weights)
    return result
