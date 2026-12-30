# SPDX-License-Identifier: LGPL-3.0-or-later
"""Load DeePMD-kit PyTorch operators and query device registrations."""

import os
import platform
from ctypes import (
    CDLL,
    RTLD_GLOBAL,
    c_char_p,
)
from importlib import (
    metadata,
)
from pathlib import (
    Path,
)

import torch

from deepmd.build_info import (
    GLOBAL_CONFIG,
    SHARED_LIB_DIR,
)
from deepmd.execution.runtime import (
    TORCH_VERSION,
)


def _verify_loaded_library(module_file: Path) -> None:
    """Check the loaded operator build without executing a second copy."""
    message = (
        f"Cannot verify that the loaded PyTorch operators match {module_file}. "
        "Use the SDK and Python package from the same build."
    )
    try:
        loaded = CDLL(module_file.name, mode=os.RTLD_NOLOAD)
        same_build = loaded.deepmd_pt_same_build
    except (OSError, AttributeError) as e:
        raise RuntimeError(message) from e
    same_build.argtypes = [c_char_p]
    if not same_build(os.fsencode(module_file)):
        raise RuntimeError(message)


def _check_operator_build(module_file: Path, system: str) -> None:
    """Verify the linked LibTorch ABI before registering operator schemas."""
    built_version = GLOBAL_CONFIG["pt_version"].partition("+")[0]
    if TORCH_VERSION.base_version != built_version:
        raise RuntimeError(
            f"{module_file} was built with PyTorch {built_version}, "
            f"running PyTorch {TORCH_VERSION}. Install PyTorch {built_version} "
            "or rebuild DeePMD-kit against the installed PyTorch."
        )
    if system == "Linux":
        built_abi = int(GLOBAL_CONFIG["pt_cxx11_abi_flag"])
        running_abi = int(torch.compiled_with_cxx11_abi())
        if built_abi != running_abi:
            raise RuntimeError(
                f"{module_file} was built with CXX11_ABI_FLAG={built_abi}, "
                f"running with CXX11_ABI_FLAG={running_abi}. "
                "Rebuild DeePMD-kit against the installed PyTorch."
            )

    # Standalone SDK kernels can target CUDA with a CPU-only LibTorch.
    # Only device-specific tensor operators constrain the PyTorch build.
    device = GLOBAL_CONFIG.get("pt_device")
    if device == "cuda":
        major = GLOBAL_CONFIG["cuda_version"].partition(".")[0]
        cuda = torch.version.cuda
        if cuda is None or cuda.partition(".")[0] != major:
            raise RuntimeError(
                f"{module_file} requires PyTorch built for CUDA {major}.x, "
                f"found PyTorch {TORCH_VERSION} with torch.version.cuda={cuda!r}."
            )
    if device == "rocm" and torch.version.hip is None:
        raise RuntimeError(
            f"{module_file} requires PyTorch built for ROCm, "
            f"found PyTorch {TORCH_VERSION} without HIP support."
        )


def _load_operator_library() -> bool:
    """Load the installed PyTorch operator library at most once."""
    system = platform.system()
    filename = "deepmd_op_pt.dll" if system == "Windows" else "libdeepmd_op_pt.so"
    module_file = (SHARED_LIB_DIR / filename).resolve()
    if not module_file.is_file():
        return False
    _check_operator_build(module_file, system)
    if str(module_file) in torch.ops.loaded_libraries:
        return True
    # C++ and LAMMPS can load operators outside torch.ops.load_library.
    # Loading an additional copy aborts inside the schema constructors.
    if hasattr(torch.ops.deepmd, "enable_mpi"):
        if system == "Linux":
            _verify_loaded_library(module_file)
        return True

    if GLOBAL_CONFIG.get("cibuildwheel") == "1" and system in ("Linux", "Darwin"):
        _load_mpi_library(system)
    try:
        torch.ops.load_library(module_file)
    except OSError as error:
        raise RuntimeError(
            f"Could not load {module_file} ({error}). "
            "Check that the dynamic loader can find the required libraries."
        ) from error
    return True


def _load_mpi_library(system: str) -> None:
    """Preload the MPI dependency of a repaired wheel before loading operators."""
    pattern = "libmpi.so.*" if system == "Linux" else "libmpi.*.dylib"
    files = metadata.files("mpich") or ()
    library = next((entry for entry in files if entry.match(pattern)), None)
    if library is None:
        raise RuntimeError(
            f"Could not find {pattern} in the installed mpich package. "
            f"Install an MPICH build for {system}."
        )
    CDLL(library.locate(), mode=RTLD_GLOBAL)


ENABLE_CUSTOMIZED_OP = _load_operator_library()


_DISPATCH_KEYS: dict[str, str] = {"cpu": "CPU", "cuda": "CUDA"}


def has_op(
    op_name: str,
    device: str | torch.device = "cpu",
    *,
    namespace: str = "deepmd",
    allow_composite: bool = True,
) -> bool:
    """Check for a device kernel or an allowed device-independent decomposition.

    A schema alone can describe an operator built for another device. A
    composite implementation can serve ordinary calls, while a fused engine
    requires registration under the target device's own dispatch key.
    Registration alone does not imply that a GPU is visible or that the
    PyTorch build supports a vendor-specific implementation.
    """
    kind = device.type if isinstance(device, torch.device) else device
    if kind not in _DISPATCH_KEYS:
        kind = torch.device(kind).type
    dispatch_key = _DISPATCH_KEYS.get(kind)
    if dispatch_key is None:
        return False
    qualified = f"{namespace}::{op_name}"
    if not torch._C._dispatch_has_kernel(qualified):
        return False
    if torch._C._dispatch_has_kernel_for_dispatch_key(qualified, dispatch_key):
        return True
    return allow_composite and torch._C._dispatch_has_kernel_for_dispatch_key(
        qualified, "CompositeImplicitAutograd"
    )


__all__ = [
    "ENABLE_CUSTOMIZED_OP",
    "has_op",
]
