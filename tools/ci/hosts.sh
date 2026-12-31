#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Build one LAMMPS host per device and test the installed clients outside the checkout.
set -euo pipefail

ci=$(realpath "$(dirname "$0")")
root=$(realpath "$ci/../..")
sdk=$(realpath -e -- "${INSTALL_PREFIX:-$root/build/install}")
native=$(realpath -m -- "${BUILD_TMP_DIR:-$root/build/native}")
source_dir=$(realpath -e -- "${LAMMPS_SOURCE_ROOT:-$root/build/lammps}")
build="$native/hosts/$DEVICE"
host="$build/lammps"
plugin="$build/plugin"
python=$(command -v python)
mpi=${MPI_HOME:-$("$python" -c 'import sys; print(sys.prefix)')}
export PATH="$mpi/bin:$PATH"
export LD_LIBRARY_PATH="$mpi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

. "$ci/model_dir.sh"
common=(-DCMAKE_BUILD_TYPE=Release "-DPython_EXECUTABLE=$python" "-DMPI_CXX_COMPILER=$mpi/bin/mpicxx")
host_args=()
plugin_args=()
if [[ $DEVICE == cuda ]]; then
	# Both targets must use the same Kokkos configuration and CUDA compiler.
	CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
	common+=("-DCMAKE_CXX_COMPILER=$source_dir/lib/kokkos/bin/nvcc_wrapper" -DCMAKE_CXX_STANDARD=20)
	host_args+=(-DPKG_KOKKOS=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_SERIAL=ON)
	plugin_args+=(-DDEEPMD_LAMMPS_KOKKOS=ON "-DKokkos_DIR=$host/lib/kokkos")
	export DEEPMD_KOKKOS_LMP="$host/lmp"
else
	plugin_args+=(-DDEEPMD_ENABLE_COVERAGE=ON)
fi
. "$root/tools/build/build_parallel.sh"

cmake -S "$source_dir/cmake" -B "$host" "${common[@]}" "${host_args[@]}" \
	-DBUILD_SHARED_LIBS=ON -DBUILD_MPI=ON -DBUILD_OMP=OFF \
	-DPKG_PLUGIN=ON -DPKG_SPIN=ON -DPKG_EXTRA-FIX=ON
cmake --build "$host" --target lmp

cmake -S "$root" -B "$plugin" "${common[@]}" "${plugin_args[@]}" \
	-DDEEPMD_C_ROOT="$sdk" -DLAMMPS_SOURCE_ROOT="$source_dir" -DLAMMPS_DIR="$host" \
	-DCMAKE_INSTALL_PREFIX="$build/install"
cmake --build "$plugin" --target deepmd_lmp
cmake --install "$plugin/integrations/lammps/plugin" --component sdk

markers='not kokkos'
if [[ $DEVICE == cuda ]]; then
	cmake --build "$native" --target deepmd_test_models_kokkos
	DEEPMD_TEST_MODEL_DIR=$(test_model_directory "$native")
else
	DEEPMD_TEST_MODEL_DIR=$(test_model_directory "$native" "${DEEPMD_TEST_MODEL_DIR:-}")
	markers+=' and not cuda_ci'
fi
export DEEPMD_TEST_MODEL_DIR
export LAMMPS_PLUGIN_PATH="$build/install/lib/deepmd_lmp"
export PATH="$host:$sdk/bin:$PATH"
export LD_LIBRARY_PATH="$host:$sdk/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$source_dir/python${PYTHONPATH:+:$PYTHONPATH}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

# An installed LAMMPS wheel can load its own library by absolute path.
"$python" - "$source_dir" "$host" "$DEVICE" <<'PY'
import sys
from pathlib import Path

import lammps

source, build = map(Path, sys.argv[1:3])
assert Path(lammps.__file__).resolve() == (
    source / "python/lammps/__init__.py"
).resolve(), lammps.__file__
with lammps.lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
    libraries = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/liblammps" in line
    }
    assert libraries == {(build / "liblammps.so").resolve()}, libraries
    style = "dpa4spin/kk" if sys.argv[3] == "cuda" else "deepmd"
    assert lmp.has_style("pair", style), f"Missing LAMMPS pair style {style}"
    print(f"Verified matching LAMMPS Python and shared library: {libraries}")
PY

coverage=()
if [[ $DEVICE == cpu ]]; then
	export COVERAGE_FILE="$root/build/reports/.coverage.hosts"
	coverage=(--cov=deepmd --cov-append --cov-config="$root/pyproject.toml" --cov-report=)
fi
"$ci/retry_on_sigterm.sh" 3 "$ci/pytest_with_junit.sh" lammps \
	"$python" -m pytest -rs "${coverage[@]}" -m "$markers" "$root/tests/integration/lammps"
"$ci/pytest_with_junit.sh" ipi "$python" -m pytest -rs "${coverage[@]}" "$root/tests/integration/ipi"
if [[ $DEVICE == cuda ]]; then
	"$ci/pytest_with_junit.sh" kokkos "$python" -m pytest -rs -m kokkos "$root/tests/integration/lammps"
fi
