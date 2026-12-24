# SPDX-License-Identifier: LGPL-3.0-or-later
import platform
from ctypes import (
    CDLL,
    RTLD_GLOBAL,
)
from importlib import (
    metadata,
)

import torch
from packaging.version import (
    Version,
)

from deepmd.env import (
    GLOBAL_CONFIG,
    SHARED_LIB_DIR,
)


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
        # Skip if ops were already registered via C++ shared-library linkage
        # (e.g. LAMMPS plugin links libdeepmd_op_pt.so at the C++ level).
        # TORCH_LIBRARY(deepmd, m) in print_summary.cc registers "enable_mpi"
        # as the first op; if it's accessible, the library is already loaded.
        # Calling torch.ops.load_library again would abort() the process.
        if hasattr(torch.ops, "deepmd") and hasattr(torch.ops.deepmd, "enable_mpi"):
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


def has_op(op_name: str, device: str | torch.device = "cpu") -> bool:
    """Return whether ``deepmd::<op_name>`` has a registered kernel for ``device``."""
    dispatch_key = _DISPATCH_KEYS.get(torch.device(device).type)
    if dispatch_key is None:
        return False
    ops = getattr(torch.ops, "deepmd", None)
    packet = getattr(ops, op_name, None) if ops is not None else None
    if not isinstance(packet, torch._ops.OpOverloadPacket):
        return False
    qualified = f"deepmd::{op_name}"
    return bool(
        torch._C._dispatch_has_kernel_for_dispatch_key(qualified, dispatch_key)
        or torch._C._dispatch_has_kernel_for_dispatch_key(
            qualified, "CompositeImplicitAutograd"
        )
    )


__all__ = [
    "ENABLE_CUSTOMIZED_OP",
    "has_op",
]
