# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read environment variables to configure the build."""

import os
import warnings
from functools import (
    lru_cache,
)

from packaging.version import (
    Version,
)

from .find_pytorch import (
    find_pytorch,
    get_pt_version,
)
from .find_tensorflow import (
    find_tensorflow,
    get_tf_version,
)


@lru_cache
def get_argument_from_env() -> tuple[str, list, list, dict, str, str]:
    """Get the arguments from environment variables.

    The environment variables are assumed to be not changed during the build.

    Returns
    -------
    str
        The minimum required CMake version.
    list of str
        The CMake arguments.
    list of str
        The requirements for the build.
    dict
        The extra scripts to be installed.
    str
        The TensorFlow version.
    str
        The PyTorch version.
    """
    cmake_args = []
    extra_scripts = {}
    # get variant option from the environment variables, available: cpu, cuda, rocm
    dp_variant = os.environ.get("DP_VARIANT", "cpu").lower()
    if dp_variant == "cpu" or dp_variant == "":
        cmake_minimum_required_version = "3.25.2"
    elif dp_variant == "cuda":
        cmake_minimum_required_version = "3.25.2"
        cmake_args.append("-DUSE_CUDA_TOOLKIT:BOOL=TRUE")
        cuda_root = os.environ.get("CUDAToolkit_ROOT")
        if cuda_root:
            cmake_args.append(f"-DCUDAToolkit_ROOT:STRING={cuda_root}")
    elif dp_variant == "rocm":
        cmake_minimum_required_version = "3.25.2"
        cmake_args.append("-DUSE_ROCM_TOOLKIT:BOOL=TRUE")
        rocm_root = os.environ.get("ROCM_ROOT")
        if not rocm_root:
            rocm_root = os.environ.get("ROCM_PATH")
        if rocm_root:
            cmake_args.append(f"-DCMAKE_HIP_COMPILER_ROCM_ROOT:STRING={rocm_root}")
        hipcc_flags = os.environ.get("HIP_HIPCC_FLAGS")
        if hipcc_flags is not None:
            os.environ["HIPFLAGS"] = os.environ.get("HIPFLAGS", "") + " " + hipcc_flags
    else:
        raise RuntimeError(f"Unsupported DP_VARIANT option: {dp_variant}")

    if os.environ.get("DP_BUILD_TESTING", "0") == "1":
        cmake_args.append("-DBUILD_TESTING:BOOL=TRUE")
    if os.environ.get("DP_ENABLE_NATIVE_OPTIMIZATION", "0") == "1":
        cmake_args.append("-DENABLE_NATIVE_OPTIMIZATION:BOOL=TRUE")
    dp_lammps_version = os.environ.get("DP_LAMMPS_VERSION", "")
    dp_lammps_kokkos = os.environ.get("DP_ENABLE_LAMMPS_KOKKOS", "0")
    dp_ipi = os.environ.get("DP_ENABLE_IPI", "0")
    enable_tensorflow = os.environ.get("DP_ENABLE_TENSORFLOW", "1") == "1"
    if dp_lammps_version != "" or dp_ipi == "1":
        cmake_args.append("-DBUILD_CPP_IF:BOOL=TRUE")
        use_tf_python_libs = "TRUE" if enable_tensorflow else "FALSE"
        cmake_args.append(f"-DUSE_TF_PYTHON_LIBS:BOOL={use_tf_python_libs}")
    else:
        cmake_args.append("-DBUILD_CPP_IF:BOOL=FALSE")

    if dp_lammps_version != "":
        cmake_args.append(f"-DLAMMPS_VERSION={dp_lammps_version}")
    if dp_lammps_kokkos == "1":
        if dp_lammps_version == "":
            raise RuntimeError(
                "DP_ENABLE_LAMMPS_KOKKOS=1 requires DP_LAMMPS_VERSION to build "
                "the LAMMPS plugin"
            )
        cmake_args.append("-DDEEPMD_LAMMPS_KOKKOS:BOOL=TRUE")
    else:
        # Wheel builds reuse their CMake directory, so explicitly clear an
        # option enabled by a previous invocation in that same cache.
        cmake_args.append("-DDEEPMD_LAMMPS_KOKKOS:BOOL=FALSE")
    if dp_ipi == "1":
        cmake_args.append("-DENABLE_IPI:BOOL=TRUE")
        extra_scripts["dp_ipi"] = "deepmd.entrypoints.ipi:dp_ipi"

    if enable_tensorflow:
        tf_install_dir, _ = find_tensorflow()
        tf_version = get_tf_version(tf_install_dir)
        if tf_version == "" or Version(tf_version) >= Version("2.12"):
            find_libpython_requires = []
        else:
            find_libpython_requires = ["find_libpython"]
        cmake_args.extend(
            [
                "-DENABLE_TENSORFLOW=ON",
                f"-DTENSORFLOW_VERSION={tf_version}",
                f"-DTENSORFLOW_ROOT:PATH={tf_install_dir}",
            ]
        )
    else:
        find_libpython_requires = []
        cmake_args.append("-DENABLE_TENSORFLOW=OFF")
        tf_version = None

    if os.environ.get("DP_ENABLE_PYTORCH", "1") == "1":
        if dp_variant == "cuda" and not os.environ.get("CUDA_HOME"):
            warnings.warn(
                "CUDA_HOME is unset. For jobs that compile CUDA code with PyTorch, "
                "set CUDA_HOME to the CUDA toolkit directory before starting Python.",
                UserWarning,
                stacklevel=2,
            )
        pt_install_dir, _ = find_pytorch()
        pt_version = get_pt_version(pt_install_dir)
        cmake_args.extend(
            [
                "-DENABLE_PYTORCH=ON",
                f"-DCMAKE_PREFIX_PATH={pt_install_dir}",
            ]
        )
    else:
        cmake_args.append("-DENABLE_PYTORCH=OFF")
        pt_version = None

    cmake_args = [
        "-DBUILD_PY_IF:BOOL=TRUE",
        f"-DCIBUILDWHEEL={os.environ.get('CIBUILDWHEEL', '0')}",
        *cmake_args,
    ]
    return (
        cmake_minimum_required_version,
        cmake_args,
        find_libpython_requires,
        extra_scripts,
        tf_version,
        pt_version,
    )


def set_scikit_build_env() -> None:
    """Set scikit-build environment variables before executing scikit-build."""
    cmake_minimum_required_version, cmake_args, _, _, _, _ = get_argument_from_env()
    # scikit-build-core v1 expects cmake.version to be a version specifier.
    os.environ["SKBUILD_CMAKE_VERSION"] = f">={cmake_minimum_required_version}"
    os.environ["SKBUILD_CMAKE_ARGS"] = ";".join(cmake_args)
