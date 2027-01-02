# SPDX-License-Identifier: LGPL-3.0-or-later
"""Borrow PyTorch tensors across the installed DeePMD C ABI."""

from __future__ import (
    annotations,
)

import ctypes as ct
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
from typing import (
    TYPE_CHECKING,
)
from weakref import (
    finalize,
)

from deepmd.deploy._c_transport import (
    _device,
    _device_tensor,
    _host_tensor,
    _Partition,
    _Stream,
    _View,
    _view,
    preparing,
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
    from deepmd.execution.exchange.rows import (
        NativePartition,
    )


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
        ("partition", ct.POINTER(_Partition)),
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

    def _call(
        self,
        tensors: dict[str, torch.Tensor],
        slots: list[TensorSpec],
        partition: NativePartition | None,
    ) -> _Call:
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
        domain = None
        if partition is not None:
            owned = len(tensors["offsets"]) - 1
            domain = ct.pointer(_Partition(partition, owned, self.target))
        return _Call(batch, neighbors, domain, requests, len(slots))

    def _device_buffers(
        self, call: _Call, slots: list[TensorSpec], tensors: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Keep allocator tracking across slicing and independent CUDA readers."""
        stream = torch.cuda.current_stream(self.target)
        call.stream = ct.pointer(_Stream(_device(self.target), stream.cuda_stream))
        for tensor in tensors.values():
            tensor.record_stream(stream)
        frames, atoms = tensors["atom_types"].shape
        if call.partition:
            atoms = call.partition.contents.owned_count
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
        self,
        args: list[torch.Tensor],
        outputs: tuple[str, ...],
        partition: NativePartition | None = None,
    ) -> dict[str, torch.Tensor]:
        with preparing(partition):
            slots = [slot for slot in self.entry.outputs if slot.name in outputs]
            tensors = dict(
                zip((s.name for s in self.entry.arguments), args, strict=True)
            )
            call = self._call(tensors, slots, partition)
            cuda = self.target.type == "cuda"
            values = self._device_buffers(call, slots, tensors) if cuda else {}
            result = ct.c_void_p()
        with self.lock:
            try:
                _check(
                    self.library.dp_submit,
                    self.handle,
                    ct.byref(call),
                    ct.byref(result),
                )
            finally:
                if call.partition:
                    context = call.partition.contents.context
                    if context.error is not None:
                        error, context.error = context.error, None
                        raise error
        if not cuda:
            # Every borrowed CPU storage holds the same owner. Finalization is
            # independent of the session and never infers a CUDA reader stream.
            finalize(
                result, _check, self.library.dp_release, ct.c_void_p(result.value), None
            )
        try:
            _check(self.library.dp_wait, result, call.stream)
            for slot in slots:
                if cuda and partition is None and not slot.contributors:
                    continue
                output = _Output()
                _check(
                    self.library.dp_get_output,
                    result,
                    slot.name.encode(),
                    ct.byref(output),
                )
                if partition is not None:
                    # DP_OWNED_ROWS, DP_WHOLE_FRAME or DP_FRAME_SHARE.
                    if slot.quantity.row_axis is not None:
                        expected = 1
                    else:
                        expected = 0 if slot.name in self.entry.exchange else 2
                    if output.distribution != expected:
                        raise ValueError(f"Invalid distribution for {slot.name}")
                if not cuda:
                    values[slot.name] = _host_tensor(output.values, result)
                    if slot.validity:
                        values[slot.validity] = _host_tensor(
                            output.valid.contents, result
                        )
                if slot.contributors:
                    mask = output.contributors.contents
                    values[slot.contributors] = (
                        _device_tensor(mask, self.target).clone()
                        if cuda
                        else _host_tensor(mask, result)
                    )
        finally:
            if cuda:
                _check(self.library.dp_release, result, call.stream)
        return values
