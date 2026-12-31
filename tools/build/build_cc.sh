#!/bin/bash
# Configure, build and install the SDK, its clients or the standalone C package.
set -euo pipefail

root=$(realpath "$(dirname "$0")/../..")
. "$root/tools/build/build_parallel.sh"
build=${BUILD_TMP_DIR:-"$root/build/sdk"}
prefix=${INSTALL_PREFIX:-"$root/build/install"}

# Each install component owns a distinct set of consumers. Reconfiguration
# must clear the other component's host and runtime selectors.
if [[ ${1:-} == --package-c ]]; then
	shift
	component=package_c
	target=(-DPACKAGE_C=ON -DDEEPMD_INSTALL_SDK=OFF -ULAMMPS_VERSION -ULAMMPS_SOURCE_ROOT)
else
	component=sdk
	target=(-UPACKAGE_C -DDEEPMD_INSTALL_SDK=ON "-DCMAKE_INSTALL_PREFIX=$prefix")
	if [[ -n ${LAMMPS_SOURCE_ROOT:-} ]]; then
		target+=(-ULAMMPS_VERSION "-DLAMMPS_SOURCE_ROOT=$LAMMPS_SOURCE_ROOT")
	else
		if [[ -z ${LAMMPS_VERSION:-} ]]; then
			. "$root/tools/build/versions.env"
		fi
		target+=(-ULAMMPS_SOURCE_ROOT "-DLAMMPS_VERSION=$LAMMPS_VERSION")
	fi
fi

if [[ $component == sdk && -n ${DEEPMD_C_ROOT:-} ]]; then
	runtime=(
		"-DDEEPMD_C_ROOT=$DEEPMD_C_ROOT" -DDP_USING_C_API=ON
		-UENABLE_PYTORCH -UUSE_PT_PYTHON_LIBS
	)
else
	runtime=(
		-UDEEPMD_C_ROOT "-DENABLE_PYTORCH=${DP_ENABLE_PYTORCH:-ON}"
		"-DUSE_PT_PYTHON_LIBS=${USE_PT_PYTHON_LIBS:-ON}"
	)
	case ${DP_VARIANT:-cpu} in
	cpu) ;;
	cuda) runtime+=(-DUSE_CUDA_TOOLKIT=ON) ;;
	rocm) runtime+=(-DUSE_ROCM_TOOLKIT=ON) ;;
	*)
		echo "Expected DP_VARIANT=cpu, cuda or rocm, got '$DP_VARIANT'." >&2
		exit 2
		;;
	esac
fi

# Pass arguments containing spaces directly on the command line.
if [[ ${CMAKE_ARGS:-} == *[![:space:]]* ]]; then
	read -r -a extra <<<"$CMAKE_ARGS"
	runtime+=("${extra[@]}")
fi
cmake -S "$root" -B "$build" \
	-DBUILD_CPP_IF=ON -DBUILD_PY_IF=OFF -DBUILD_TESTING="${DP_BUILD_TESTING:-OFF}" \
	-UUSE_CUDA_TOOLKIT -UUSE_ROCM_TOOLKIT \
	-UBUILD_NODEJS_IF -UDEEPMD_LAMMPS_KOKKOS -ULAMMPS_DIR -UKokkos_DIR \
	"${target[@]}" "${runtime[@]}" "$@"
cmake --build "$build"
cmake --install "$build" --component "$component"
