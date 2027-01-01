# SPDX-License-Identifier: LGPL-3.0-or-later
cmake_minimum_required(VERSION 3.25)
project(submissions LANGUAGES CXX CUDA)
set(Kokkos_DIR "${LAMMPS_DIR}/lib/kokkos")
find_package(Kokkos CONFIG REQUIRED COMPONENTS separable_compilation)

# The probe resolves the Kokkos execution space from the running LAMMPS library.
# Linking another copy of Kokkos would create a separate instance.
add_library(submissions MODULE submissions.cpp space.cu)
target_compile_features(submissions PRIVATE cuda_std_20)
target_compile_options(
  submissions PRIVATE -UNDEBUG "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
target_include_directories(
  submissions
  PRIVATE "${SDK}/include"
          "$<TARGET_PROPERTY:Kokkos::kokkos,INTERFACE_INCLUDE_DIRECTORIES>")
target_link_libraries(submissions PRIVATE "${LAMMPS_DIR}/liblammps.so"
                                          CUDA::cudart ${CMAKE_DL_LIBS})
set_target_properties(submissions PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
