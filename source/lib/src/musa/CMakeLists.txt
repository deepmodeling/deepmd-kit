# SPDX-License-Identifier: LGPL-3.0-or-later

# Keep mcc separate from the host compiler and from CUDA source properties.
find_program(MUSA_COMPILER mcc HINTS "${MUSA_ROOT}/bin" "$ENV{MUSA_HOME}/bin"
                                     REQUIRED)
cmake_path(GET MUSA_COMPILER PARENT_PATH musa_bin)
cmake_path(GET musa_bin PARENT_PATH musa_sdk)
find_library(
  MUSA_RUNTIME musart
  PATHS "${musa_sdk}/lib" "${musa_sdk}/lib64"
  NO_DEFAULT_PATH REQUIRED)

set(headers "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
function(musa_object name source)
  set(obj "${CMAKE_CURRENT_BINARY_DIR}/${name}.o")
  add_custom_command(
    OUTPUT "${obj}"
    COMMAND
      "${MUSA_COMPILER}" -x musa "--musa-path=${musa_sdk}" --offload-arch=mp_31
      -std=c++17 -O3 -fPIC -fno-fast-math -fdenormal-fp-math=ieee -Werror
      ${ARGN} -DDP_USE_MUSA=1 "-I${headers}" -MD -MF "${obj}.d" -MT "${obj}" -c
      "${source}" -o "${obj}"
    DEPENDS "${source}" "${MUSA_COMPILER}"
    DEPFILE "${obj}.d"
    VERBATIM)
endfunction()

set(objects)
foreach(
  op
  coord
  region
  gelu
  prod_force
  prod_force_grad
  prod_virial
  prod_virial_grad)
  musa_object(${op} "${CMAKE_CURRENT_SOURCE_DIR}/../gpu/${op}.cu")
  list(APPEND objects "${CMAKE_CURRENT_BINARY_DIR}/${op}.o")
endforeach()
add_library(deepmd_op_musa SHARED ../region.cc ${objects})
target_link_libraries(deepmd_op_musa PRIVATE "${MUSA_RUNTIME}")
target_include_directories(deepmd_op_musa PUBLIC "${headers}")
target_compile_definitions(deepmd_op_musa INTERFACE DP_USE_MUSA=1)

add_executable(test_musa_link EXCLUDE_FROM_ALL test_musa_link.cc)
target_link_libraries(test_musa_link PRIVATE deepmd_op_musa)

musa_object(test_musa "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_musa.mu"
            --cuda-device-only)
add_custom_target(
  check_musa
  COMMAND
    "${musa_bin}/clang-offload-bundler" -type=o -unbundle
    -targets=musa-mtgpu-mt-musa--mp_31 -inputs=test_musa.o
    -outputs=test_musa.elf
  COMMAND "${CMAKE_COMMAND}" "-DREADELF=${CMAKE_READELF}" -P
          "${CMAKE_CURRENT_SOURCE_DIR}/check_symbols.cmake"
  DEPENDS test_musa_link "${CMAKE_CURRENT_BINARY_DIR}/test_musa.o"
  BYPRODUCTS test_musa.elf
  VERBATIM)
