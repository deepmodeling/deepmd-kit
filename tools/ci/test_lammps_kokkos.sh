#!/bin/bash
set -euxo pipefail

# Reuse the SDK and fixtures from test_cc_local.sh. The Kokkos plugin must
# use the host executable's Kokkos configuration and MPI installation.
SCRIPT_PATH=$(dirname "$(realpath -s "$0")")
REPO_ROOT=$(realpath "${SCRIPT_PATH}/../..")
DEEPMD_C_ROOT=${DEEPMD_C_ROOT:-${REPO_ROOT}/build/install}
LAMMPS_SOURCE_ROOT=${LAMMPS_SOURCE_ROOT:-${REPO_ROOT}/build/native/_deps/lammps_download-src}
BUILD_ROOT=${REPO_ROOT}/build/kokkos
LAMMPS_BUILD_DIR=${BUILD_ROOT}/lammps
PLUGIN_BUILD_DIR=${BUILD_ROOT}/plugin
PLUGIN_DIR=${BUILD_ROOT}/autoload
NVCC_WRAPPER=${LAMMPS_SOURCE_ROOT}/lib/kokkos/bin/nvcc_wrapper
# CUDA compilation can use substantial memory per process.
CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
. "${REPO_ROOT}/tools/build/build_parallel.sh"

if [[ ${DP_VARIANT:-} != cuda ]]; then
	echo "This regression requires DP_VARIANT=cuda." >&2
	exit 1
fi
test -f "${DEEPMD_C_ROOT}/lib/libdeepmd_c.so"
test -f "${LAMMPS_SOURCE_ROOT}/cmake/CMakeLists.txt"
test -x "${NVCC_WRAPPER}"
command -v nvcc
python - <<'PYTHON'
import torch
from deepmd.execution.runtime.device import is_nvidia

assert is_nvidia("cuda") and torch.cuda.is_available(), "An NVIDIA GPU is required"
PYTHON

# Use one MPI prefix for headers, libraries, Python bindings and launcher.
# The CUDA job installs the MPICH wheel before building mpi4py and DeePMD.
MPI_ROOT=${MPI_HOME:-$(python -c 'import sys; print(sys.prefix)')}
MPI_C_COMPILER=$(command -v "${MPI_ROOT}/bin/mpicc")
MPI_CXX_COMPILER=$(command -v "${MPI_ROOT}/bin/mpicxx")
export MPI4PY_MPIABI=mpich
export LD_LIBRARY_PATH=${MPI_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export PATH=${MPI_ROOT}/bin:${PATH}
MPI_ARGS=(
	"-DMPI_C_COMPILER=${MPI_C_COMPILER}"
	"-DMPI_CXX_COMPILER=${MPI_CXX_COMPILER}"
)

# Kokkos detects the GPU architecture on the runner. Both builds use its
# nvcc_wrapper and the plugin imports the exact Kokkos build configuration.
cmake -S "${LAMMPS_SOURCE_ROOT}/cmake" -B "${LAMMPS_BUILD_DIR}" \
	-D CMAKE_BUILD_TYPE=Release \
	-D CMAKE_CXX_COMPILER="${NVCC_WRAPPER}" \
	-D CMAKE_CXX_STANDARD=20 \
	-D BUILD_SHARED_LIBS=ON \
	-D BUILD_MPI=ON \
	-D BUILD_OMP=OFF \
	-D PKG_KOKKOS=ON \
	-D Kokkos_ENABLE_CUDA=ON \
	-D Kokkos_ENABLE_SERIAL=ON \
	-D PKG_SPIN=ON \
	-D PKG_PLUGIN=ON \
	-D PKG_EXTRA-FIX=ON \
	"${MPI_ARGS[@]}"
cmake --build "${LAMMPS_BUILD_DIR}" --target lmp

cmake -S "${REPO_ROOT}" -B "${PLUGIN_BUILD_DIR}" \
	-D CMAKE_BUILD_TYPE=Release \
	-D CMAKE_CXX_COMPILER="${NVCC_WRAPPER}" \
	-D CMAKE_CXX_STANDARD=20 \
	-D CMAKE_DISABLE_PRECOMPILE_HEADERS=ON \
	-D BUILD_TESTING=OFF \
	-D DEEPMD_C_ROOT="${DEEPMD_C_ROOT}" \
	-D DP_USING_C_API=ON \
	-D LAMMPS_SOURCE_ROOT="${LAMMPS_SOURCE_ROOT}" \
	-D DEEPMD_LAMMPS_KOKKOS=ON \
	-D Kokkos_DIR="${LAMMPS_BUILD_DIR}/lib/kokkos" \
	"${MPI_ARGS[@]}"
cmake --build "${PLUGIN_BUILD_DIR}" --target deepmd_lmp
mkdir -p "${PLUGIN_DIR}"
ln -sfn "${PLUGIN_BUILD_DIR}/integrations/lammps/plugin/libdeepmd_lmp.so" "${PLUGIN_DIR}/dpplugin.so"

export DEEPMD_TEST_MODEL_DIR=${DEEPMD_TEST_MODEL_DIR:-${REPO_ROOT}/build/native/tests/models}
cmake --build "${BUILD_TMP_DIR:-${REPO_ROOT}/build/native}" --target deepmd_test_models_kokkos

# The wheel's Python package loads its own liblammps by absolute path. Merely
# setting LD_LIBRARY_PATH would therefore still test the non-Kokkos wheel.
export LD_LIBRARY_PATH=${LAMMPS_BUILD_DIR}:${DEEPMD_C_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export PYTHONPATH=${LAMMPS_SOURCE_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}
export LAMMPS_PLUGIN_PATH=${PLUGIN_DIR}
python - "${LAMMPS_SOURCE_ROOT}" "${LAMMPS_BUILD_DIR}" <<'PY'
import sys
from pathlib import Path

import lammps

source, build = map(Path, sys.argv[1:])
assert Path(lammps.__file__).resolve() == (
    source / "python/lammps/__init__.py"
).resolve(), lammps.__file__
with lammps.lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
    mapped_libraries = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/liblammps" in line
    }
    assert mapped_libraries == {(build / "liblammps.so").resolve()}, mapped_libraries
    assert lmp.has_style("pair", "dpa4spin/kk"), "Kokkos plugin was not loaded"
    print(f"Verified matching LAMMPS Python and shared library: {mapped_libraries}")
PY

# For the dedicated two-GPU run, launch this script with
# CUDA_VISIBLE_DEVICES=0,1 DEEPMD_KOKKOS_TWO_GPUS_REQUIRED=1.
export DEEPMD_KOKKOS_LMP="${LAMMPS_BUILD_DIR}/lmp"
cd "$(mktemp -d)"
"${SCRIPT_PATH}/pytest_with_junit.sh" kokkos python -m pytest -rs -m kokkos \
	"${REPO_ROOT}/tests/integration/lammps"
