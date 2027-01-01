# SPDX-License-Identifier: LGPL-3.0-or-later
"""Borrow tensor views and a host transport for one native submission."""

from __future__ import (
    annotations,
)

import ctypes as ct
import math
from contextlib import (
    contextmanager,
)
from dataclasses import (
    dataclass,
)
from types import (
    SimpleNamespace,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.execution.runtime.torch_version import (
    torch,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.execution.exchange.rows import (
        NativePartition,
    )


_DTYPES = (None, torch.bool, torch.int32, torch.int64, torch.float32, torch.float64)
_CUDA_TYPES = (None, "|b1", "<i4", "<i8", "<f4", "<f8")
_RUNTIME_ERROR = 6


class _Device(ct.Structure):
    _fields_ = [("kind", ct.c_int32), ("index", ct.c_int32)]


class _Stream(ct.Structure):
    _fields_ = [("device", _Device), ("handle", ct.c_void_p)]


class _Layout(ct.Structure):
    _fields_ = [
        ("device", _Device),
        ("dtype", ct.c_int32),
        ("rank", ct.c_uint32),
        ("shape", ct.POINTER(ct.c_int64)),
        ("strides", ct.POINTER(ct.c_int64)),
        ("accessible_bytes", ct.c_uint64),
    ]


class _View(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("layout", _Layout)]


def _device(device: torch.device) -> _Device:
    return _Device(int(device.type == "cuda"), device.index or 0)


def _view(tensor: torch.Tensor) -> _View:
    """Borrow from the logical first element, preserving broadcast strides."""
    rank = tensor.ndim
    dimensions = ct.c_int64 * rank
    layout = _Layout(
        _device(tensor.device),
        _DTYPES.index(tensor.dtype),
        rank,
        dimensions(*tensor.shape),
        None if tensor.is_contiguous() else dimensions(*tensor.stride()),
        tensor.untyped_storage().nbytes()
        - tensor.storage_offset() * tensor.element_size(),
    )
    return _View(tensor.data_ptr(), layout)


def _host_tensor(view: _View, owner: object) -> torch.Tensor:
    """Keep the result alive on the storage shared by all derived views."""
    layout = view.layout
    if layout.device.kind != 0:
        raise ValueError("Expected a CPU output from the host session")
    size = layout.shape[: layout.rank]
    dtype = _DTYPES[layout.dtype]
    if 0 in size:
        return torch.empty(size, dtype=dtype, device="cpu")
    storage = (ct.c_byte * layout.accessible_bytes).from_address(view.data)
    storage.owner = owner
    if layout.strides:
        flat = torch.frombuffer(storage, dtype=dtype)
        return flat.as_strided(size, layout.strides[: layout.rank])
    return torch.frombuffer(storage, dtype=dtype, count=math.prod(size)).view(size)


def _device_tensor(view: _View, device: torch.device) -> torch.Tensor:
    """Borrow contiguous device storage on the active producer stream."""
    layout = view.layout
    shape = tuple(layout.shape[: layout.rank])
    if layout.device.kind != 1 or layout.device.index != device.index or layout.strides:
        raise ValueError(f"Expected a contiguous packet on {device}")
    if 0 in shape:
        return torch.empty(shape, dtype=_DTYPES[layout.dtype], device=device)
    array = SimpleNamespace(
        __cuda_array_interface__={
            "version": 2,
            "typestr": _CUDA_TYPES[layout.dtype],
            "shape": shape,
            "data": (view.data, False),
        }
    )
    return torch.as_tensor(array, device=device)


@contextmanager
def preparing(partition: NativePartition | None) -> Iterator[None]:
    """Join the peers' first C vote if Python fails before dp_submit."""
    if partition is not None and not callable(getattr(partition, "agree", None)):
        raise ValueError("A native partition requires an agreement callback")
    ready = False
    try:
        yield
        ready = True
    finally:
        if partition is not None and not ready:
            partition.agree(_RUNTIME_ERROR)


@dataclass(slots=True)
class _Context:
    route: NativePartition
    device: torch.device
    error: BaseException | None = None

    def tensor(self, view: _View) -> torch.Tensor:
        if self.device.type == "cuda":
            return _device_tensor(view, self.device)
        return _host_tensor(view, self)


_Transfer = ct.CFUNCTYPE(
    ct.c_int32, ct.py_object, ct.POINTER(_View), ct.POINTER(_View), ct.POINTER(_Stream)
)
_Agree = ct.CFUNCTYPE(ct.c_int32, ct.py_object, ct.c_int32, ct.POINTER(ct.c_int32))


def _transfer(operation: str) -> _Transfer:
    @_Transfer
    def send(
        context: _Context,
        source: ct.POINTER(_View),
        destination: ct.POINTER(_View),
        stream: ct.POINTER(_Stream),
    ) -> int:
        try:
            # The SDK guards the production stream on the submitting thread.
            if context.device.type == "cuda":
                current = torch.cuda.current_stream(context.device)
                if (
                    not stream
                    or stream.contents.device.kind != 1
                    or stream.contents.device.index != context.device.index
                    or (stream.contents.handle or 0) != current.cuda_stream
                ):
                    raise ValueError("Unexpected native transfer stream")
            elif stream:
                raise ValueError("A CPU transfer requires a null stream")
            src = context.tensor(source.contents)
            dst = context.tensor(destination.contents)
            values = getattr(context.route, operation)(src)
            if (
                values.shape != dst.shape
                or values.dtype != dst.dtype
                or values.device != dst.device
            ):
                raise ValueError(
                    f"{operation} requires {tuple(dst.shape)} of {dst.dtype} on {dst.device}"
                )
            if operation == "add_to_owners":
                dst.add_(values)
            else:
                dst.copy_(values)
            return 0
        except BaseException as error:
            # Even a Python interrupt cannot unwind through a C function pointer.
            # The traceback must not retain borrowed tensor views after return.
            context.error = error.with_traceback(None)
            return _RUNTIME_ERROR

    return send


@_Agree
def _agree(context: _Context, local: int, group: ct.POINTER(ct.c_int32)) -> int:
    try:
        group[0] = context.route.agree(local)
        return 0
    except BaseException as error:
        context.error = error
        return _RUNTIME_ERROR


_read = _transfer("read_rows")
_add = _transfer("add_to_owners")
_sum = _transfer("frame_sum")


class _Partition(ct.Structure):
    """Keep this call's Python context alive until its last callback returns."""

    _fields_ = [
        ("rank", ct.c_int32),
        ("size", ct.c_int32),
        ("owned_count", ct.c_int64),
        ("generation", ct.c_uint64),
        ("context", ct.py_object),
        ("read_rows", _Transfer),
        ("add_to_owners", _Transfer),
        ("frame_sum", _Transfer),
        ("agree", _Agree),
    ]

    def __init__(
        self, route: NativePartition, owned: int, device: torch.device
    ) -> None:
        rank, size, generation = route.rank, route.size, route.generation
        if not 0 <= rank < size < 2**31 or not 0 <= generation < 2**64:
            raise ValueError("Invalid native partition rank, size or generation")
        for name in ("read_rows", "add_to_owners", "frame_sum"):
            if not callable(getattr(route, name, None)):
                raise ValueError(f"A native partition requires {name}")
        super().__init__(
            rank,
            size,
            owned,
            generation,
            _Context(route, device),
            _read,
            _add,
            _sum,
            _agree,
        )
