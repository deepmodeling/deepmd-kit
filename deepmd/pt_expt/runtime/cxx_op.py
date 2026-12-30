# SPDX-License-Identifier: LGPL-3.0-or-later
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
from packaging.version import (
    Version,
)

from deepmd.env import (
    GLOBAL_CONFIG,
    SHARED_LIB_DIR,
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


def load_library(module_name: str) -> bool:
    """Load OP library.

    Parameters
    ----------
    module_name : str
        Name of the module

    Returns
    -------
    bool
        Whether the library is loaded successfully
    """
    if platform.system() == "Windows":
        ext = ".dll"
        prefix = ""
    else:
        ext = ".so"
        prefix = "lib"

    module_file = (SHARED_LIB_DIR / (prefix + module_name)).with_suffix(ext).resolve()

    if module_file.is_file():
        # Skip if this library was already loaded by torch.ops.load_library.
        if str(module_file) in torch.ops.loaded_libraries:
            return True
        # C++ and LAMMPS can load operators outside torch.ops.load_library.
        # Loading an additional copy aborts inside the schema constructors.
        if hasattr(torch.ops.deepmd, "enable_mpi"):
            if platform.system() == "Linux":
                _verify_loaded_library(module_file)
            return True
        try:
            torch.ops.load_library(module_file)
        except OSError as e:
            # check: CXX11_ABI_FLAG; version
            # from our op
            PT_VERSION = GLOBAL_CONFIG["pt_version"]
            PT_CXX11_ABI_FLAG = int(GLOBAL_CONFIG["pt_cxx11_abi_flag"])
            # from torch
            # strip the local version
            pt_py_version = Version(torch.__version__).public
            pt_cxx11_abi_flag = int(torch.compiled_with_cxx11_abi())

            if PT_CXX11_ABI_FLAG != pt_cxx11_abi_flag:
                raise RuntimeError(
                    "This deepmd-kit package was compiled with "
                    f"CXX11_ABI_FLAG={PT_CXX11_ABI_FLAG}, but PyTorch runtime was compiled "
                    f"with CXX11_ABI_FLAG={pt_cxx11_abi_flag}. These two library ABIs are "
                    f"incompatible and thus an error is raised when loading {module_name}. "
                    "You need to rebuild deepmd-kit against this PyTorch "
                    "runtime."
                ) from e

            # different versions may cause incompatibility, see TF
            if PT_VERSION != pt_py_version:
                raise RuntimeError(
                    "The version of PyTorch used to compile this "
                    f"deepmd-kit package is {PT_VERSION}, but the version of PyTorch "
                    f"runtime you are using is {pt_py_version}. These two versions are "
                    f"incompatible and thus an error is raised when loading {module_name}. "
                    f"You need to install PyTorch {PT_VERSION}, or rebuild deepmd-kit "
                    f"against PyTorch {pt_py_version}.\nIf you are using a wheel from "
                    "PyPI, you may consider rebuilding deepmd-kit with "
                    "`pip install deepmd-kit --no-binary deepmd-kit` "
                    "instead."
                ) from e
            error_message = (
                "This deepmd-kit package is inconsistent with PyTorch "
                f"Runtime, thus an error is raised when loading {module_name}. "
                "You need to rebuild deepmd-kit against this PyTorch "
                "runtime."
            )
            if PT_CXX11_ABI_FLAG == 1:
                # #1791
                error_message += (
                    "\nWARNING: devtoolset on RHEL6 and RHEL7 does not support _GLIBCXX_USE_CXX11_ABI=1. "
                    "See https://bugzilla.redhat.com/show_bug.cgi?id=1546704"
                )
            raise RuntimeError(error_message) from e
        return True
    return False


def load_mpi_library() -> None:
    """Load MPI library.

    When building with cibuildwheel, the link to the MPI library is lost
    after the wheel is repaired.
    """
    if platform.system() == "Linux":
        libname = "libmpi.so.*"
    elif platform.system() == "Darwin":
        libname = "libmpi.*.dylib"
    else:
        raise RuntimeError("Unsupported platform")
    MPI_LIB = next(p for p in metadata.files("mpich") if p.match(libname)).locate()
    # use CDLL to load the library
    CDLL(MPI_LIB, mode=RTLD_GLOBAL)


if GLOBAL_CONFIG.get("cibuildwheel", "0") == "1" and platform.system() in (
    "Linux",
    "Darwin",
):
    load_mpi_library()

ENABLE_CUSTOMIZED_OP = load_library("deepmd_op_pt")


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
    """
    kind = device.type if isinstance(device, torch.device) else device
    if kind not in _DISPATCH_KEYS:
        kind = torch.device(kind).type
    dispatch_key = _DISPATCH_KEYS.get(kind)
    if dispatch_key is None:
        return False
    packet = getattr(getattr(torch.ops, namespace), op_name, None)
    if not isinstance(packet, torch._ops.OpOverloadPacket):
        return False
    qualified = f"{namespace}::{op_name}"
    if torch._C._dispatch_has_kernel_for_dispatch_key(qualified, dispatch_key):
        return True
    return allow_composite and torch._C._dispatch_has_kernel_for_dispatch_key(
        qualified, "CompositeImplicitAutograd"
    )


__all__ = [
    "ENABLE_CUSTOMIZED_OP",
    "has_op",
]
