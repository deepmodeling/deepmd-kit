# Shared by the SDK installers and native test drivers.
. "${SCRIPT_PATH}/build_parallel.sh"

build_native_sdk() {
	if [ -n "${LAMMPS_SOURCE_ROOT:-}" ]; then
		set -- -ULAMMPS_VERSION "-DLAMMPS_SOURCE_ROOT=${LAMMPS_SOURCE_ROOT}" "$@"
	else
		set -- -ULAMMPS_SOURCE_ROOT -D "LAMMPS_VERSION=${LAMMPS_VERSION:-stable_22Jul2025_update2}" "$@"
	fi

	# The same build tree can switch between a source build and an imported
	# C library. Reset both accelerator selectors before applying the variant.
	case "${DP_VARIANT:-}" in
	cuda) set -- -DUSE_CUDA_TOOLKIT=TRUE "$@" ;;
	rocm) set -- -DUSE_ROCM_TOOLKIT=TRUE "$@" ;;
	esac
	cmake -UDEEPMD_C_ROOT -UUSE_CUDA_TOOLKIT -UUSE_ROCM_TOOLKIT -UPACKAGE_C \
		-DBUILD_CPP_IF=ON -DBUILD_PY_IF=OFF -DDEEPMD_INSTALL_SDK=ON \
		-DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
		"$@" ..
	cmake --build .
	cmake --install .
}
