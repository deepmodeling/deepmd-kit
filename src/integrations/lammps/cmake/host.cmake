# SPDX-License-Identifier: LGPL-3.0-or-later

find_package(DeePMD CONFIG REQUIRED)
find_package(Python 3.13 REQUIRED COMPONENTS Interpreter)
set(LAMMPS_DIR
    ""
    CACHE PATH "Configured LAMMPS build directory")
option(DEEPMD_LAMMPS_KOKKOS "Build CUDA Kokkos pair styles" OFF)
if(NOT EXISTS "${LAMMPS_DIR}/CMakeCache.txt")
  message(FATAL_ERROR "Set LAMMPS_DIR to the matching LAMMPS build directory.")
endif()
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS "${LAMMPS_DIR}/CMakeCache.txt")
load_cache(
  "${LAMMPS_DIR}"
  READ_WITH_PREFIX
    host_
    CMAKE_HOME_DIRECTORY
    CMAKE_CXX_FLAGS
    BUILD_MPI
    MPI_CXX_HEADER_DIR
    MPI_CXX_COMPILE_DEFINITIONS
    LAMMPS_SIZES
    LAMMPS_LONGLONG_TO_LONG
    PKG_PLUGIN
    PKG_SPIN
    PKG_EXTRA-FIX
    PKG_KOKKOS
    KOKKOS_PREC
    KOKKOS_LAYOUT
    Kokkos_ENABLE_CUDA
    Kokkos_COMPILE_LAUNCHER
    Kokkos_NVCC_WRAPPER)
if(NOT host_PKG_PLUGIN OR NOT host_LAMMPS_SIZES)
  message(FATAL_ERROR "LAMMPS must enable PKG_PLUGIN and declare LAMMPS_SIZES.")
endif()
file(REAL_PATH "${host_CMAKE_HOME_DIRECTORY}/../src" lmp_src)
file(STRINGS "${lmp_src}/version.h" version
     REGEX "^#define LAMMPS_(VERSION|UPDATE) ")
message(
  STATUS
    "LAMMPS ${version}, ${host_LAMMPS_SIZES}, MPI=${host_BUILD_MPI}, SPIN=${host_PKG_SPIN}, EXTRA-FIX=${host_PKG_EXTRA-FIX}"
)
