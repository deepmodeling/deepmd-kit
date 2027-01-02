cmake_minimum_required(VERSION 3.25.2)
project(DeePMD_LAMMPS LANGUAGES CXX)

include(cmake/host.cmake)
include(cmake/citations.cmake)

add_library(deepmd_lmp MODULE)
include(cmake/plugin.cmake)
if(DEEPMD_LAMMPS_KOKKOS)
  include(kokkos/build.cmake)
endif()
include(cmake/install.cmake)
