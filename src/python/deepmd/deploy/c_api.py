# SPDX-License-Identifier: LGPL-3.0-or-later
"""Borrow PyTorch tensors across the installed DeePMD C ABI."""

from __future__ import (
    annotations,
)

import ctypes as ct
import math
import os
import shutil
import tempfile
from contextlib import (
    contextmanager,
)
from pathlib import (
    Path,
)
from threading import (
    Lock,
)
from types import (
    SimpleNamespace,
)
from typing import (
    TYPE_CHECKING,
)
from weakref import (
    finalize,
)

from deepmd.execution.runtime import native as _library
from deepmd.execution.runtime.torch_version import (
    torch,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from typing import (
        BinaryIO,
    )

    from deepmd.deploy.manifest import (
        Entry,
        Manifest,
        TensorSpec,
    )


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


class _Input(ct.Structure):
    _fields_ = [
        ("name", ct.c_char_p),
        ("values", _View),
        ("frame_present", ct.POINTER(_View)),
        ("row_present", ct.POINTER(_View)),
    ]


class _Frames(ct.Structure):
    _fields_ = [
        ("positions", ct.POINTER(_View)),
        ("atom_types", _View),
        ("pbc", _View),
        ("cell", ct.POINTER(_View)),
        ("slot_offsets", ct.POINTER(_View)),
        ("point_offsets", ct.POINTER(_View)),
        ("inputs", ct.POINTER(_Input)),
        ("input_count", ct.c_uint64),
    ]


class _Neighbors(ct.Structure):
    _fields_ = [
        ("offsets", _View),
        ("source", _View),
        ("image_shifts", _View),
        ("stable_ids", ct.POINTER(_View)),
    ]


class _Request(ct.Structure):
    _fields_ = [
        ("name", ct.c_char_p),
        ("values_buffer", ct.POINTER(_View)),
        ("valid_buffer", ct.POINTER(_View)),
    ]


class _Call(ct.Structure):
    _fields_ = [
        ("frames", _Frames),
        ("neighbors", ct.POINTER(_Neighbors)),
        ("partition", ct.c_void_p),
        ("outputs", ct.POINTER(_Request)),
        ("output_count", ct.c_uint64),
        ("stream", ct.POINTER(_Stream)),
    ]


class _EntryInfo(ct.Structure):
    _fields_ = [
        ("entry_id", ct.c_char_p),
        ("device_kind", ct.c_int32),
        ("boundary", ct.c_int32),
        ("layout", ct.c_int32),
        ("frame_count", ct.c_int64),
        ("slot_count", ct.c_int64),
        ("edge_count", ct.c_int64),
        ("frame_min", ct.c_int64),
        ("slot_min", ct.c_int64),
        ("inputs", ct.c_void_p),
        ("input_count", ct.c_uint64),
        ("outputs", ct.c_void_p),
        ("output_count", ct.c_uint64),
        ("exchange", ct.c_void_p),
        ("neighbor_slot_count", ct.c_uint64),
        ("neighbor_slots", ct.POINTER(ct.c_int64)),
    ]


class _ProgramInfo(ct.Structure):
    _fields_ = [
        ("identity", ct.c_char_p),
        ("task", ct.c_char_p),
        ("type_map", ct.c_void_p),
        ("type_count", ct.c_uint64),
        ("cutoff", ct.c_double),
        ("entries", ct.POINTER(_EntryInfo)),
        ("entry_count", ct.c_uint64),
        ("spin_scheme", ct.c_char_p),
        ("virtual_scale", ct.c_void_p),
        ("citations", ct.c_void_p),
        ("citation_count", ct.c_uint64),
    ]


class _Quantity(ct.Structure):
    _fields_ = [
        ("name", ct.c_char_p),
        ("unit", ct.c_char_p),
        ("dtype", ct.c_int32),
        ("rank", ct.c_uint32),
        ("axes", ct.c_void_p),
        ("validity", ct.c_char_p),
        ("reference", ct.c_char_p),
        ("contributors", ct.c_char_p),
        ("default_values", ct.c_void_p),
        ("fixed_values", ct.c_void_p),
        ("index_ranges", ct.c_void_p),
        ("distribution", ct.c_int32),
        ("channel_labels", ct.c_void_p),
    ]


class _Output(ct.Structure):
    _fields_ = [
        ("definition", _Quantity),
        ("values", _View),
        ("valid", ct.POINTER(_View)),
        ("row_map", ct.POINTER(_View)),
        ("contributors", ct.POINTER(_View)),
        ("distribution", ct.c_int32),
        ("slot_offsets", ct.POINTER(_View)),
        ("point_offsets", ct.POINTER(_View)),
    ]


_DTYPES = (None, torch.bool, torch.int32, torch.int64, torch.float32, torch.float64)


def _check(operation: Callable[..., int], *args: object, context: str = "") -> None:
    message = ct.create_string_buffer(2048)
    error = _library.Error(message, len(message))
    status = operation(*args, ct.byref(error))
    if status:
        detail = message.value.decode(errors="replace")
        reason = f"{operation.__name__} failed ({status}){context}. {detail}"
        if status == 5:
            raise torch.OutOfMemoryError(reason)
        if status in (1, 2, 9):
            raise ValueError(reason)
        raise RuntimeError(reason)


@contextmanager
def _pinned_path(file: BinaryIO) -> Iterator[Path]:
    """Reopen the exact archive with an independent read position."""
    descriptor = Path("/proc/self/fd") / str(file.fileno())
    if descriptor.exists():
        yield descriptor
        return
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "program.pt2"
        position = file.tell()
        try:
            file.seek(0)
            with path.open("wb") as copy:
                shutil.copyfileobj(file, copy, length=1 << 20)
        finally:
            file.seek(position)
        yield path


class Program:
    """Share the pinned SDK program between all entries of one archive."""

    def __init__(self, file: BinaryIO, manifest: Manifest) -> None:
        library = _library.load()
        if library is None:
            raise RuntimeError("This deployment requires the native DeePMD library")
        self.library = library
        self.identity = manifest.identity
        self.handle = ct.c_void_p()
        with _pinned_path(file) as path:
            _check(
                library.dp_open,
                ct.c_uint32(_library.ABI_VERSION),
                os.fsencode(path),
                ct.byref(self.handle),
                context=f" for deployment {self.identity}",
            )
        finalize(self, _check, library.dp_close, self.handle)
        info = _ProgramInfo()
        _check(library.dp_describe, self.handle, ct.byref(info))
        entries = info.entries[: info.entry_count]
        if info.identity != manifest.identity.encode() or [
            entry.entry_id for entry in entries
        ] != [entry.entry_id.encode() for entry in manifest.entries]:
            raise ValueError(f"Native program differs from {manifest.identity}")

    def bind(self, entry: Entry, target: torch.device) -> Session:
        return Session(self, entry, target)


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


def _host_tensor(view: _View, owner: ct.c_void_p) -> torch.Tensor:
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


class Session:
    """Serialize submissions to one entry on one concrete device."""

    def __init__(self, program: Program, entry: Entry, target: torch.device) -> None:
        self.library = program.library
        self.handle = ct.c_void_p()
        self.entry = entry
        self.lock = Lock()
        self.pbc = torch.full(
            (3,), entry.boundary == "periodic", dtype=torch.bool, device="cpu"
        )
        self.target = target
        _check(
            self.library.dp_create_session,
            program.handle,
            entry.entry_id.encode(),
            _device(target),
            ct.byref(self.handle),
            context=f" for deployment {program.identity} entry {entry.entry_id} on {target}",
        )
        finalize(self, _check, self.library.dp_destroy_session, self.handle)

    def _call(self, tensors: dict[str, torch.Tensor], slots: list[TensorSpec]) -> _Call:
        """Borrow one equal-width batch from the deployment loader."""
        frames = tensors["atom_types"].shape[0]
        conditions = [
            _Input(slot.name.encode(), _view(tensors[slot.name]))
            for slot in self.entry.conditions
            if slot.fixed_values is None
        ]
        batch = _Frames(
            ct.pointer(_view(tensors["positions"])),
            _view(tensors["atom_types"]),
            _view(self.pbc.expand(frames, 3)),
            ct.pointer(_view(tensors["cell"])) if "cell" in tensors else None,
            inputs=(_Input * len(conditions))(*conditions),
            input_count=len(conditions),
        )
        neighbors = None
        if self.entry.neighbor_inputs:
            neighbors = ct.pointer(
                _Neighbors(
                    _view(tensors["offsets"]),
                    _view(tensors["source"]),
                    _view(tensors["image_shifts"]),
                    ct.pointer(_view(tensors["stable_ids"]))
                    if "stable_ids" in tensors
                    else None,
                )
            )

        requests = (_Request * len(slots))(*(_Request(s.name.encode()) for s in slots))
        return _Call(batch, neighbors, None, requests, len(slots))

    def _device_buffers(
        self, call: _Call, slots: list[TensorSpec], tensors: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Keep allocator tracking across slicing and independent CUDA readers."""
        stream = torch.cuda.current_stream(self.target)
        call.stream = ct.pointer(_Stream(_device(self.target), stream.cuda_stream))
        for tensor in tensors.values():
            tensor.record_stream(stream)
        frames, atoms = tensors["atom_types"].shape
        points = tensors["grid"].shape[-2] if "grid" in tensors else None
        values = {}
        for index, slot in enumerate(slots):
            value = torch.empty(
                slot.shape(frames, atoms, points),
                device=self.target,
                dtype=getattr(torch, slot.dtype),
            )
            values[slot.name] = value
            call.outputs[index].values_buffer = ct.pointer(_view(value))
            if slot.validity:
                axis = slot.quantity.row_axis
                shape = (frames,) if axis is None else (frames, value.shape[1 + axis])
                valid = torch.empty(shape, dtype=torch.bool, device=self.target)
                values[slot.validity] = valid
                call.outputs[index].valid_buffer = ct.pointer(_view(valid))
        return values

    def __call__(
        self, args: list[torch.Tensor], outputs: tuple[str, ...]
    ) -> dict[str, torch.Tensor]:
        slots = [slot for slot in self.entry.outputs if slot.name in outputs]
        tensors = dict(zip((s.name for s in self.entry.arguments), args, strict=True))
        call = self._call(tensors, slots)
        cuda = self.target.type == "cuda"
        values = self._device_buffers(call, slots, tensors) if cuda else {}
        result = ct.c_void_p()
        with self.lock:
            _check(
                self.library.dp_submit, self.handle, ct.byref(call), ct.byref(result)
            )
        if not cuda:
            # Every borrowed CPU storage holds the same owner. Finalization is
            # independent of the session and never infers a CUDA reader stream.
            finalize(
                result, _check, self.library.dp_release, ct.c_void_p(result.value), None
            )
        try:
            _check(self.library.dp_wait, result, call.stream)
            for slot in slots:
                if cuda and not slot.contributors:
                    continue
                output = _Output()
                _check(
                    self.library.dp_get_output,
                    result,
                    slot.name.encode(),
                    ct.byref(output),
                )
                if not cuda:
                    values[slot.name] = _host_tensor(output.values, result)
                    if slot.validity:
                        values[slot.validity] = _host_tensor(
                            output.valid.contents, result
                        )
                if slot.contributors:
                    mask = output.contributors.contents
                    values[slot.contributors] = (
                        _device_mask(mask, self.target)
                        if cuda
                        else _host_tensor(mask, result)
                    )
        finally:
            if cuda:
                _check(self.library.dp_release, result, call.stream)
        return values


def _device_mask(view: _View, device: torch.device) -> torch.Tensor:
    """Consume a result-owned contributor mask before releasing its stream."""
    mask = SimpleNamespace(
        __cuda_array_interface__={
            "version": 2,
            "typestr": "|b1",
            "shape": tuple(view.layout.shape[: view.layout.rank]),
            "data": (view.data, False),
        }
    )
    # The ABI has no caller buffer for the contributors of a frame reduction.
    return torch.as_tensor(mask, device=device).clone()
