# SPDX-License-Identifier: LGPL-3.0-or-later
"""Locate and initialize the native library of this distribution."""

import csv
import ctypes
import io
import json
import os
import sys
from functools import (
    cache,
)
from importlib import (
    metadata,
)
from pathlib import (
    Path,
)

# Layouts consumed by Python must match before any diagnostic is written.
ABI_VERSION = 10


class Error(ctypes.Structure):
    _fields_ = [
        ("message", ctypes.POINTER(ctypes.c_char)),
        ("capacity", ctypes.c_uint64),
        ("required", ctypes.c_uint64),
        ("required_bytes", ctypes.c_uint64),
    ]


def _open_library(path: Path) -> ctypes.CDLL:
    if hasattr(os, "RTLD_NOLOAD"):
        # A client linked against the SDK may already own the registration.
        # Reuse that image only after checking it against the wheel's build ID.
        try:
            return ctypes.CDLL(path.name, mode=os.RTLD_NOLOAD)
        except OSError:
            pass
    return ctypes.CDLL(path)


@cache
def installed() -> tuple[Path, dict] | None:
    """Read the distribution's native build record without registering operators."""
    dist = metadata.distribution("deepmd-kit")
    # Distribution.files omits missing files on some Python versions. Read
    # the installation record before deciding whether native code is optional.
    record = dist.read_text("RECORD")
    if record is None:
        raise RuntimeError("The DeePMD-kit installation has no RECORD.")
    files = {
        row[0]
        for row in csv.reader(io.StringIO(record))
        if row and row[0].startswith("deepmd/lib/")
    }
    manifest = "deepmd/lib/native.json"
    if not files:
        wheel = dist.read_text("WHEEL")
        if wheel is not None and "Root-Is-Purelib: true" in wheel.splitlines():
            return None
    directory = Path(dist.locate_file("deepmd/lib"))
    if manifest not in files or not (directory / "native.json").is_file():
        raise RuntimeError(f"Missing native build record in {directory}.")
    build = json.loads((directory / "native.json").read_text(encoding="utf-8"))
    if build["abi"] != ABI_VERSION:
        raise RuntimeError(
            f"Expected DeePMD ABI {ABI_VERSION}, got {build['abi']} in {directory}."
        )
    name = build["library"]
    path = directory / name
    if path.name != name or f"deepmd/lib/{name}" not in files or not path.is_file():
        raise RuntimeError(f"Missing installed DeePMD library {name!r} in {directory}.")

    return path, build


@cache
def load() -> ctypes.CDLL | None:
    """Initialize the installed operators or return None for a portable wheel."""
    installation = installed()
    if installation is None:
        return None
    path, build = installation

    import torch

    if (
        build["torch_version"] != torch.__version__
        or build["torch_cuda"] != torch.version.cuda
    ):
        raise RuntimeError(
            f"{path} requires PyTorch {build['torch_version']} (CUDA {build['torch_cuda']}), "
            f"found {torch.__version__} (CUDA {torch.version.cuda})."
        )
    if (
        sys.platform == "linux"
        and build["cxx11_abi"] != torch.compiled_with_cxx11_abi()
    ):
        raise RuntimeError(f"PyTorch and {path} have different C++ ABIs.")

    library = _open_library(path)
    initialize = library.dp_initialize
    initialize.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.POINTER(Error)]
    initialize.restype = ctypes.c_int32
    message = ctypes.create_string_buffer(2048)
    error = Error(message, len(message))
    status = initialize(
        build["abi"], build["build_id"].encode("ascii"), ctypes.byref(error)
    )
    if status:
        detail = message.value.decode("utf-8", errors="replace")
        raise RuntimeError(f"Cannot initialize {path} (status {status}). {detail}")
    return library
