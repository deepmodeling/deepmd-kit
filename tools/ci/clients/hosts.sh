#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Each client builds against the relocated SDK and tests its installed binaries.
set -euo pipefail
root=$(pwd)
sdk="$root/sdk"
host="$root/build/host"
prefix="$root/build/client"
models="$root/models"
ci="$root/tools/ci"
export DEEPMD_TEST_MODEL_DIR="$models"
export LD_LIBRARY_PATH="$sdk/lib:$TORCH_ROOT/lib:$VIRTUAL_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
. tools/build/build_parallel.sh
common=(-DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$sdk" "-DCMAKE_INSTALL_PREFIX=$prefix")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

run_client() {
	LD_DEBUG=libs LD_DEBUG_OUTPUT="$work/loaded" "$@"
}

run_host_tests() {
	run_client python -m tools.ci.testing.shards test --plan plan.json --target "$TARGET" --artifact "$WHEEL" \
		--suite "$1" --output evidence
}

case $1 in
c | ipi | cpu-api | mpi-client | lammps)
	(cd "$models" && sha256sum -c -- *.sha256)
	;;
esac

case "${1:?Select a native client}" in
cpu-api | cuda-api)
	if [[ $1 == cpu-api ]]; then
		common+=("-DDEEPMD_TEST_PROGRAMS=$models")
		check=--programs
	else
		common+=(-DDEEPMD_NATIVE=nv)
		check=--cuda
	fi
	cmake -S tests/cpp -B build/native "${common[@]}"
	cmake --build build/native
	run_client "$ci/testing/check_ctest.sh" build/native "$check"
	;;
mpi-client)
	cmake -S tests/integration/packaging/mpi_consumer -B "$work/mpi" "${common[@]}"
	cmake --build "$work/mpi"
	client="$work/mpi/deepmd_mpi_consumer"
	run_client timeout --kill-after=30s 120s "$MPI_HOME/bin/mpiexec" -n 4 "$client" "$models/domain.pt2"
	;;
water)
	dp skills example water
	cp example/model.ckpt-2.pt water/
	client_dir="$PWD/water/deployment/native"
	if [[ $DEVICE == cuda ]]; then
		client_dir="$PWD/tests/integration/packaging/cuda_consumer"
	fi
	cd water
	cmake -S "$client_dir" -B native-build "${common[@]}"
	cmake --build native-build
	dp freeze -c model.ckpt-2.pt -o model.pt2
	if [[ $DEVICE == cpu ]]; then
		dp test -m model.ckpt-2.pt -s datasets/water/tiny -d details
		python quickstart/check_predictions.py --deployed model.pt2
		clients=(native-build/infer_water_c native-build/infer_water_hpp native-build/infer_water_nlist)
	else
		clients=(native-build/deepmd_cuda_consumer)
	fi
	run_client python deployment/native/check_water.py "${clients[@]}"
	;;
c)
	cmake -S tests/integration/packaging/c_consumer -B "$work/client" "${common[@]}"
	cmake --build "$work/client"
	client="$work/client/deepmd_c_consumer"
	run_client python tests/integration/packaging/c_consumer/check.py "$client" "$models/trained.pt2" \
		tests/cases/reference/pt_expt/trained.npz
	;;
ipi)
	cmake -S src/integrations/ipi -B "$work/ipi" "${common[@]}" -DBUILD_TESTING=ON
	cmake --build "$work/ipi"
	ctest --test-dir "$work/ipi" --no-tests=error --output-on-failure
	cmake --install "$work/ipi"
	export PATH="$prefix/bin:$PATH"
	run_host_tests ipi
	;;
lammps)
	source_dir="$root/build/lammps"
	host_args=()
	plugin_args=()
	if [[ $DEVICE == cuda ]]; then
		common+=("-DCMAKE_CXX_COMPILER=$source_dir/lib/kokkos/bin/nvcc_wrapper" -DCMAKE_CXX_STANDARD=20)
		host_args+=(-DPKG_KOKKOS=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_SERIAL=ON)
		plugin_args+=(-DDEEPMD_LAMMPS_KOKKOS=ON "-DKokkos_DIR=$host/lib/kokkos")
		export DEEPMD_KOKKOS_LMP="$host/lmp" DEEPMD_KOKKOS_TWO_GPUS_REQUIRED=1
	else
		cmake -S tests/integration/lammps/mpi -B "$work/submission" "${common[@]}" \
			-DMPI_CXX_COMPILER="$MPI_HOME/bin/mpicxx" -DMPIEXEC_EXECUTABLE="$MPI_HOME/bin/mpiexec" \
			-DDEEPMD_TEST_PROGRAMS="$models"
		cmake --build "$work/submission"
		run_client ctest --test-dir "$work/submission" --no-tests=error --output-on-failure
	fi
	cmake -S "$source_dir/cmake" -B "$host" "${common[@]}" "${host_args[@]}" \
		-DBUILD_SHARED_LIBS=ON -DBUILD_MPI=ON -DBUILD_OMP=OFF \
		-DPKG_PLUGIN=ON -DPKG_SPIN=ON -DPKG_EXTRA-FIX=ON
	cmake --build "$host" --target lmp
	cmake -S src/integrations/lammps -B "$work/plugin" "${common[@]}" "${plugin_args[@]}" -DLAMMPS_DIR="$host"
	cmake --build "$work/plugin"
	cmake --install "$work/plugin"
	export LAMMPS_PLUGIN_PATH="$prefix/lib/deepmd_lmp"
	export PATH="$host:$PATH" LD_LIBRARY_PATH="$host:$LD_LIBRARY_PATH"
	export PYTHONPATH="$source_dir/python"
	python - "$host" <<'PY'
import sys
from pathlib import Path
import lammps

with lammps.lammps(cmdargs=["-log", "none", "-screen", "none"]) as client:
    libraries = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/liblammps" in line
    }
    assert libraries == {(Path(sys.argv[1]) / "liblammps.so").resolve()}, libraries
    assert client.has_style("pair", "deepmd")
PY
	run_host_tests lammps
	;;
*)
	echo "Unknown client: $1" >&2
	exit 2
	;;
esac
cd "$root"
python -m tools.ci.clients.loader "$work" "$1"
