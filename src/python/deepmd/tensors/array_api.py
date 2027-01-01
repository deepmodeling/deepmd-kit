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


def torch_host_array(value: np.ndarray) -> np.ndarray:
    """Prepare a NumPy view for borrowing by PyTorch.

    Torch strides count elements. A C-contiguous NumPy view can still have
    a negative or unaligned byte stride on a singleton or empty axis.
    Flattening and restoring the shape normalizes these strides without
    copying a contiguous buffer.
    """
    array = np.asarray(value)
    if not array.dtype.isnative or not array.flags.writeable:
        return array.astype(array.dtype.newbyteorder("="), order="C")
    if any(stride < 0 or stride % array.itemsize for stride in array.strides):
        return array.ravel().reshape(array.shape)
    return array


STOP_GRADIENT_ANNOTATION = "deepmd_stop_gradient"


def xp_contiguous(x: Array) -> Array:
    """Make PyTorch tensors contiguous and preserve other arrays as supplied."""
    return x.contiguous() if array_api_compat.is_torch_array(x) else x


def xp_stop_gradient(x: Array) -> Array:
    """Detach a PyTorch tensor and preserve the stop-gradient through FX tracing."""
    if not array_api_compat.is_torch_array(x):
        return x
    import torch
    from torch.fx.experimental.proxy_tensor import (
        get_proxy_mode,
    )

    if get_proxy_mode() is None:
        return x.detach()
    # A traced backward contains both explicit stops and incidental detaches
    # of saved activations. Tag the former at their point of definition.
    with (
        torch.fx.traceback.preserve_node_meta(),
        torch.fx.traceback.annotate({STOP_GRADIENT_ANNOTATION: True}),
    ):
        return x.detach()


def statically_compatible_shape(actual: tuple, expected: tuple) -> bool:
    """Check rank and concrete extents without guarding symbolic dimensions."""
    if len(actual) != len(expected):
        return False
    static_int = (int, np.integer)
    return all(
        not isinstance(actual_dim, static_int)
        or not isinstance(expected_dim, static_int)
        or actual_dim == expected_dim
        for actual_dim, expected_dim in zip(actual, expected, strict=True)
    )


def xp_nonempty_count(size: int, count: int) -> int:
    """Return ``count`` for a nonempty axis and zero for an empty axis.

    Comparing a symbolic extent with zero can specialize the shape in
    ``torch.export``. For nonnegative sizes, integer division of one by
    ``size + 1`` gives one exactly when the extent is zero.
    """
    return count * (1 - 1 // (size + 1))


def xp_type_indices(atype: Array) -> Array:
    """Use signed indices for type tables, ordered pairs and virtual sites."""
    xp = array_api_compat.array_namespace(atype)
    if atype.dtype in (xp.int32, xp.int64):
        return atype
    if not xp.isdtype(atype.dtype, "integral"):
        raise TypeError(f"Expected integer atom types, got {atype.dtype}.")
    return xp.astype(atype, xp.int64)


def xp_has_static_size(value: Array, size: int) -> bool:
    """Check a size derived from an array shape without specializing it.

    Dynamo treats symbolic integers as instances of ``int``, even for
    data-dependent lengths that cannot be evaluated during tracing.
    """
    if array_api_compat.is_torch_array(value):
        import torch

        if torch.compiler.is_compiling():
            from torch.fx.experimental.symbolic_shapes import (
                has_static_value,
            )

            return has_static_value(size)
    return isinstance(size, int)


def xp_index_iota(value: Array) -> Array:
    """Return ``[0, ..., value.shape[0] - 1]`` without an avoidable scan.

    For concrete lengths, ``arange`` avoids a full-length temporary and scan.
    A symbolic length during ``torch.export`` may be data-dependent, so the
    scan uses the input shape directly.
    """
    xp = array_api_compat.array_namespace(value)
    length = value.shape[0]
    if xp_has_static_size(value, length):
        return xp.arange(
            length,
            dtype=xp.int64,
            device=value.device,
        )
    return xp.cumulative_sum(xp.ones_like(value)) - 1


def xp_prefix_sum(value: Array, axis: int = 0) -> Array:
    """Return cumulative sums with a leading zero along the selected axis.

    The zero uses the accumulation dtype and device, including for an empty
    axis. Explicit allocation keeps device discovery out of the traced sum.
    """
    xp = array_api_compat.array_namespace(value)
    sums = xp.cumulative_sum(value, axis=axis)
    shape = list(sums.shape)
    shape[axis] = 1
    zero = xp.zeros(tuple(shape), dtype=sums.dtype, device=sums.device)
    return xp.concat((zero, sums), axis=axis)


def xp_asarray_nodetach(
    xp: Any,
    obj: Any,
    *,
    dtype: Any = None,
    device: Any = None,
) -> Array:
    """Convert an array without detaching a tensor in the target namespace.

    Arrays already in ``xp`` retain their gradient history through differentiable
    dtype casts and device transfers. Rewrapping a PyTorch parameter with
    ``torch.asarray`` would detach it.

    Arrays from another namespace pass through NumPy and lose their
    original computation graph.
    """
    if array_api_compat.is_array_api_obj(obj):
        if array_api_compat.array_namespace(obj) is xp:
            if dtype is not None and obj.dtype != dtype:
                obj = xp.astype(obj, dtype)
            if device is not None and obj.device != device:
                obj = array_api_compat.to_device(obj, device)
            return obj
        obj = to_numpy_array(obj)
        if array_api_compat.is_torch_namespace(xp):
            if obj.dtype == ml_dtypes.bfloat16:
                # PyTorch does not import ml_dtypes arrays. Float32 represents
                # every bfloat16 value exactly during the host transfer.
                obj = obj.astype(np.float32)
                if dtype is None:
                    dtype = xp.bfloat16
            obj = torch_host_array(obj)
    if dtype is None:
        return xp.asarray(obj, device=device)
    return xp.asarray(obj, dtype=dtype, device=device)


def xp_swapaxes(a: Array, axis1: int, axis2: int) -> Array:
    xp = array_api_compat.array_namespace(a)
    axes = list(range(a.ndim))
    axes[axis1], axes[axis2] = axes[axis2], axes[axis1]
    return xp.permute_dims(a, axes)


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
        # torch.gather preserves dynamic source dimensions during export.
        import torch

        return torch.gather(arr, axis, indices)
    if Version(xp.__array_api_version__) >= Version("2024.12"):
        return xp.take_along_axis(arr, indices, axis=axis)
    # For namespaces predating 2024.12, gather flattened rows with per-row offsets.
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

    dev = indices.device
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


def xp_ldexp(x: Array, exponent: Array) -> Array:
    """Scale by integer powers of two on the input device."""
    xp = array_api_compat.array_namespace(x)
    if array_api_compat.is_torch_array(x) and x.is_cuda:
        import torch
        from torch._subclasses.fake_tensor import (
            is_fake,
        )

        # PyTorch's CUDA ldexp kernel launches on the current device. A fake
        # tensor describes a trace and need not have a visible physical GPU.
        if not is_fake(x) and torch.cuda.current_device() != x.device.index:
            with torch.cuda.device(x.device):
                return xp.ldexp(x, exponent)
    return xp.ldexp(x, exponent)


def xp_matmul(left: Array, right: Array) -> Array:
    """Multiply two arrays in their common namespace."""
    xp = array_api_compat.array_namespace(left, right)
    result = xp.matmul(left, right)
    # NumPy promotes two bfloat16 operands to float32. Keep the projection
    # in the declared feature precision without overriding device autocast.
    if (
        result.dtype != left.dtype
        and left.dtype == right.dtype
        and array_api_compat.is_numpy_array(result)
    ):
        return xp.astype(result, left.dtype)
    return result


def xp_einsum(subscripts: str, *operands: Array) -> Array:
    """Contract *operands* according to the Einstein summation *subscripts*.

    Native NumPy and PyTorch implementations choose a contraction order
    without explicitly expanding the weights across nodes. Other namespaces
    use the binary Array API implementation.

    Parameters
    ----------
    subscripts : str
        Subscript specification in explicit form, e.g. ``"bfi,ifo->bfo"``.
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
        # NumPy has no bfloat16 einsum loop. Accumulate the products in
        # float32 and round once to the operand precision.
        if all(value.dtype == ml_dtypes.bfloat16 for value in operands):
            return np.einsum(subscripts, *operands, dtype=np.float32).astype(
                ml_dtypes.bfloat16
            )
        return np.einsum(subscripts, *operands)
    return _xp_einsum_fallback(subscripts, *operands)


def _xp_einsum_fallback(subscripts: str, *operands: Array) -> Array:
    """Array-API-only ``einsum`` for a two-operand contraction.

    Use two operands with explicit output labels. Only labels shared by
    both inputs may be reduced. Diagonals are unsupported.

    Shared labels retained in the output are batch axes. The remaining
    shared labels are contracted and the single-input labels are free.
    Broadcast each contracted axis before flattening. The matrix product
    broadcasts the batch axes independently.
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

    sizes = dict(zip(left, lhs.shape, strict=True))
    for label, size in zip(right, rhs.shape, strict=True):
        left_size = sizes.get(label, 1)
        if left_size != size and 1 not in (left_size, size):
            raise ValueError(
                f"Incompatible lengths for {label!r} in {subscripts!r}: "
                f"{left_size} and {size}."
            )
        sizes[label] = size if left_size == 1 else left_size

    def prepare(term: str, operand: Array, free: list[str], last: list[str]) -> Array:
        """Preserve the batch axes and combine the row and column axes."""
        shape = tuple(
            sizes[label] if label in contracted else length
            for label, length in zip(term, operand.shape, strict=True)
        )
        if shape != operand.shape:
            operand = xp.broadcast_to(operand, shape)
        order = batch + free + last
        operand = xp.permute_dims(operand, tuple(term.index(l) for l in order))
        shape = operand.shape
        split = len(batch) + len(free)
        return xp.reshape(
            operand,
            (
                *shape[: len(batch)],
                math.prod(shape[len(batch) : split]),
                math.prod(shape[split:]),
            ),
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
    """Accumulate ``src`` at ``index`` along ``dim``, summing repeated indices.

    Use the returned array. NumPy may update the input through a flattened
    view. PyTorch returns a new tensor.
    """
    if array_api_compat.is_torch_array(input):
        import torch

        return torch.scatter_add(input, dim, index, src)

    xp = array_api_compat.array_namespace(input)
    idx = xp.arange(input.size, dtype=xp.int64, device=input.device)
    indices = xp_take_along_axis(xp.reshape(idx, input.shape), index, axis=dim)
    result = xp_add_at(
        xp.reshape(input, (-1,)), xp.reshape(indices, (-1,)), xp.reshape(src, (-1,))
    )
    return xp.reshape(result, input.shape)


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


def xp_check_all(condition: Array, message: str) -> None:
    """Validate an input constraint without a data-dependent tracing branch.

    PyTorch records the reduction as a runtime assertion. Eager execution
    reads the result on the host, so this check belongs at input boundaries.
    """
    if array_api_compat.is_torch_array(condition):
        import torch

        torch._check_tensor_all_with(ValueError, condition, lambda: message)
    elif not array_api_compat.array_namespace(condition).all(condition):
        raise ValueError(message)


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
    tail = xp.exp(-xp.abs(x))
    return xp.where(x >= 0, xp.ones_like(tail), tail) / (1 + tail)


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
        return erf(x).astype(x.dtype, copy=False)
    xp = array_api_compat.array_namespace(x)
    return xp.asarray(erf(np.asarray(x)), dtype=x.dtype)


def xp_uniform(like: Array, size: int, low: float = 0.0, high: float = 1.0) -> Array:
    """Draw ``size`` uniform samples in ``[low, high)`` on ``like``'s device.

    PyTorch uses its device generator so ``setup_seed`` replays draws
    without a host copy. The reference path uses :mod:`deepmd.train.sampling.plan.rng`.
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
    from deepmd.dpmodel.definition.precision import (
        numpy_dtype,
    )

    torch_input = array_api_compat.is_torch_array(like)
    if torch_input:
        import torch

        if low == 0.0 and high == 1.0:
            return torch.rand(size, dtype=like.dtype, device=like.device)

    # Compute the first and last representable values inside the interval
    # from dtype metadata. Casting after an affine transform can round even
    # a strictly interior sample onto the excluded upper endpoint.
    scalar = numpy_dtype(like).type
    lower, upper = scalar(low), scalar(high)
    if float(lower) < low:
        lower = np.nextafter(lower, scalar(math.inf))
    if float(upper) >= high:
        upper = np.nextafter(upper, scalar(-math.inf))
    if not float(lower) <= float(upper):
        raise ValueError(f"No {like.dtype} values in [{low}, {high}).")

    if torch_input:
        draws = torch.rand(size, dtype=like.dtype, device=like.device)
        return torch.clamp(draws * (high - low) + low, float(lower), float(upper))

    from deepmd.train.sampling.plan import rng as sampling_rng

    xp = array_api_compat.array_namespace(like)
    drawn = np.asarray(sampling_rng.random(size)) * (high - low) + low
    np.clip(drawn, float(lower), float(upper), out=drawn)
    return xp.astype(
        xp_asarray_nodetach(xp, drawn, device=like.device),
        like.dtype,
    )
