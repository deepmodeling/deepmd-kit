#!/bin/bash
# Build the clients against a precompiled C package and verify its CMake export.
set -euo pipefail

: "${DEEPMD_C_ROOT:?Set DEEPMD_C_ROOT to the precompiled DeePMD-kit C library prefix}"
root=$(realpath "$(dirname "$0")/../..")
export BUILD_TMP_DIR=${BUILD_TMP_DIR:-"$root/build/clients"}
export INSTALL_PREFIX=${INSTALL_PREFIX:-"$root/build/install"}

"$root/tools/build/build_cc.sh"
cmake --build "$BUILD_TMP_DIR" --target lammps

consumer="${BUILD_TMP_DIR}/cmake-consumer"
mkdir -p "${consumer}"
cat >"${consumer}/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.25)
project(deepmd_c_consumer LANGUAGES C)
# Independent consumers in a project may request the imported target twice.
find_package(DeePMD REQUIRED CONFIG)
find_package(DeePMD REQUIRED CONFIG)
if(NOT TARGET DeePMD::deepmd_c)
  message(FATAL_ERROR "DeePMD::deepmd_c target is missing")
endif()
add_executable(deepmd_c_consumer main.c)
target_link_libraries(deepmd_c_consumer PRIVATE DeePMD::deepmd_c)
EOF
cat >"${consumer}/main.c" <<'EOF'
#include <stddef.h>

#include <deepmd/c_api.h>

int main(void) {
  DP_Nlist* list = DP_NewNlist(0, NULL, NULL, NULL);
  const char* error = DP_NlistCheckOK(list);
  const int failed = error[0] != '\0';
  DP_DeleteChar(error);
  DP_DeleteNlist(list);
  return failed;
}
EOF
cmake -S "${consumer}" -B "${consumer}/build" -DDeePMD_DIR="${INSTALL_PREFIX}/lib/cmake/DeePMD"
cmake --build "${consumer}/build"
"${consumer}/build/deepmd_c_consumer"
