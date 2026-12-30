set -e

: "${DEEPMD_C_ROOT:?Set DEEPMD_C_ROOT to the precompiled DeePMD-kit C library prefix}"

SCRIPT_PATH=$(dirname "$(realpath -s "$0")")
. "${SCRIPT_PATH}/build_native.sh"
if [ -z "${INSTALL_PREFIX}" ]; then
	INSTALL_PREFIX=$(realpath -s "${SCRIPT_PATH}/../../dp")
fi
mkdir -p "${INSTALL_PREFIX}"
echo "Installing DeePMD-kit to ${INSTALL_PREFIX}"

#------------------

BUILD_TMP_DIR="${SCRIPT_PATH}/../build"
mkdir -p "${BUILD_TMP_DIR}"
cd "${BUILD_TMP_DIR}"
build_native_sdk -DDEEPMD_C_ROOT="${DEEPMD_C_ROOT}" \
	-DDP_USING_C_API=ON \
	-UENABLE_TENSORFLOW -UENABLE_PYTORCH \
	-UUSE_TF_PYTHON_LIBS -UUSE_PT_PYTHON_LIBS \
	-UUSE_CUDA_TOOLKIT -UUSE_ROCM_TOOLKIT \
	-ULAMMPS_SOURCE_ROOT -DLAMMPS_VERSION=stable_22Jul2025_update2

CONSUMER_TMP_DIR="${BUILD_TMP_DIR}/cmake-consumer"
mkdir -p "${CONSUMER_TMP_DIR}"
cat >"${CONSUMER_TMP_DIR}/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.25)
project(deepmd_c_consumer LANGUAGES CXX)
find_package(DeePMD REQUIRED CONFIG)
find_package(DeePMD REQUIRED CONFIG)
if(NOT TARGET DeePMD::deepmd_c)
  message(FATAL_ERROR "DeePMD::deepmd_c target is missing")
endif()
add_executable(deepmd_c_consumer main.cc)
target_link_libraries(deepmd_c_consumer PRIVATE DeePMD::deepmd_c)
EOF
cat >"${CONSUMER_TMP_DIR}/main.cc" <<'EOF'
#include <deepmd/c_api.h>

int main() {
  DP_Nlist* list = DP_NewNlist(0, nullptr, nullptr, nullptr);
  const char* error = DP_NlistCheckOK(list);
  const int failed = error[0] != '\0';
  DP_DeleteChar(error);
  DP_DeleteNlist(list);
  return failed;
}
EOF
cmake -S "${CONSUMER_TMP_DIR}" -B "${CONSUMER_TMP_DIR}/build" -DDeePMD_DIR="${INSTALL_PREFIX}/lib/cmake/DeePMD"
cmake --build "${CONSUMER_TMP_DIR}/build"
"${CONSUMER_TMP_DIR}/build/deepmd_c_consumer"

cmake --build . --target=lammps

#------------------
echo "Congratulations! DeePMD-kit has been installed at ${INSTALL_PREFIX}"
