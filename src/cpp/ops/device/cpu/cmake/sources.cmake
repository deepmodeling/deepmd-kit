# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(deepmd PRIVATE device/cpu/deviation/compare.cc
                              device/cpu/tabulation/points.cc)
target_sources(
  deepmd_torch
  PRIVATE device/cpu/dpa4c/frames.cc
          device/cpu/dpa4c/graph_compress.cc
          device/cpu/dpa4c/scalar.cc
          device/cpu/fitting/graph_fitting.cc
          device/cpu/graph/edge_force_virial.cc
          device/cpu/graph/neighbor_search.cc
          device/cpu/graph/neighbor_matrix.cc)

# Each CPUID dispatch unit must parse its headers at its own ISA level. The
# target's native optimization flags and PCH may enable instructions that are
# unavailable on the host selected for the scalar fallback.
if(NOT MSVC
   AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$"
   AND ((CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"
         AND NOT CMAKE_OSX_ARCHITECTURES) OR CMAKE_OSX_ARCHITECTURES STREQUAL
                                             "x86_64"))
  target_sources(deepmd_torch PRIVATE device/cpu/dpa4c/avx2.cc
                                      device/cpu/dpa4c/avx512.cc)
  set_property(
    SOURCE device/cpu/dpa4c/graph_compress.cc TARGET_DIRECTORY deepmd_torch
    APPEND
    PROPERTY COMPILE_DEFINITIONS DEEPMD_DPA4C_AVX=1)
  set_source_files_properties(
    device/cpu/dpa4c/scalar.cc device/cpu/dpa4c/avx2.cc
    device/cpu/dpa4c/avx512.cc TARGET_DIRECTORY deepmd_torch
    PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
  set_property(
    SOURCE device/cpu/dpa4c/scalar.cc TARGET_DIRECTORY deepmd_torch
    APPEND
    PROPERTY COMPILE_OPTIONS "-march=x86-64")
  set_property(
    SOURCE device/cpu/dpa4c/avx2.cc TARGET_DIRECTORY deepmd_torch
    APPEND
    PROPERTY COMPILE_OPTIONS "-march=x86-64" "-mavx2" "-mfma")
  set_property(
    SOURCE device/cpu/dpa4c/avx512.cc TARGET_DIRECTORY deepmd_torch
    APPEND
    PROPERTY COMPILE_OPTIONS
             "-march=x86-64"
             "-mavx2"
             "-mfma"
             "-mavx512f"
             "-mavx512dq"
             "-mavx512bw"
             "-mavx512vl"
             "-mprefer-vector-width=512")
endif()
