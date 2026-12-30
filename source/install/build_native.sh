# Shared by the SDK installers and native test drivers.
. "${SCRIPT_PATH}/build_parallel.sh"

build_native_sdk() {
	# The same build tree can switch between a source build and an imported
	# C library. Reset both accelerator selectors before applying the variant.
	case "${DP_VARIANT:-}" in
	cuda) set -- -DUSE_CUDA_TOOLKIT=TRUE "$@" ;;
	rocm) set -- -DUSE_ROCM_TOOLKIT=TRUE "$@" ;;
	esac
	cmake -UDEEPMD_C_ROOT -UUSE_CUDA_TOOLKIT -UUSE_ROCM_TOOLKIT \
		-DBUILD_CPP_IF=ON -DBUILD_PY_IF=OFF -DDEEPMD_INSTALL_SDK=ON \
		-DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
		"$@" ..
	cmake --build .
	cmake --install .
}
